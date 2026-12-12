"""Run a question-generation model on TreeVQG-Bench and score what it writes.

``m2w-build-bench`` writes rows with two different views::

    condition   task + UI-tree outline (the anchor is marked ``*``)  -> what the model sees
    question    the gold question                                     -> what we score

This module feeds ``condition`` (and, with ``--with-image``, the screenshot) to any
backend from :mod:`mind2web_vqg.models`, appends every prediction to
``predictions.jsonl`` as it is produced, then scores the run per question type.

The scores are intentionally simple and explainable — a benchmark you cannot read is
not a benchmark. Note what a *good* question must **not** contain: the answer. So
"mentions the answer" is a **leak**, not a hit.

``asks``
    fraction of predictions that are actually questions (contain ``?``).
``shape``
    fraction with the expected form for the type (yes/no opener, "which section",
    "what happens", "what text"…), checked by :func:`question_shape_ok`.
``referent coverage``
    the quoted on-page referents the gold question names (``"Continue"``, ``"Hi,"``…)
    also appear in the generated question — i.e. it asks about the same thing.
``answer leak``
    fraction that literally give the answer away; lower is better.
``token F1`` / ``ROUGE-L``
    lexical overlap with the gold wording; a template match, not a correctness score.

Usage::

    # 1) weights -> $MIND2WEB_HF_CACHE/<namespace>_<repo>/
    uv run m2w-download-model Qwen/Qwen2.5-VL-7B-Instruct

    # 2) generate + score (start with --per-type 5 before a full run)
    uv run m2w-eval-bench --split test_task --per-type 5 \\
        --model vlm/Qwen/Qwen2.5-VL-7B-Instruct

    # 3) same command again: finished ids are skipped, scoring is redone
    #    -> outputs/bench_eval/<split>/<model>/{predictions.jsonl,metrics.json,report.md}

A bare Hub id (``--model Qwen/Qwen2.5-VL-7B-Instruct``) is read as ``vlm/...``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from mind2web_vqg.cli import ensure_utf8
from mind2web_vqg.paths import OUTPUT_DIR, PROCESSED_DIR
from mind2web_vqg.treevqg import io as tree_io
from mind2web_vqg.treevqg.bench import TYPES

#: Small enough for a 24 GB card in bf16; swap for ``vlm/Qwen/Qwen3.5-9B`` (needs
#: ``--load-in-4bit`` there) or any other ``*ForConditionalGeneration`` checkpoint.
DEFAULT_MODEL = "vlm/Qwen/Qwen2.5-VL-7B-Instruct"

#: What the model is asked to produce, per question type. The answer is never shown:
#: only the *kind* of question is described, exactly like a task instruction.
TYPE_PROMPTS: dict[str, str] = {
    "container_membership": (
        "Ask WHICH SECTION, card, form, panel, menu, or area of the page contains the "
        "target control (marked * in the tree), so the answer names that section."
    ),
    "sibling_disambiguation": (
        "Several controls on the page share the same label. Ask WHICH ONE is needed for "
        "the user's task, so the answer distinguishes them by section or region."
    ),
    "absence": (
        "Ask a YES/NO question about whether the target section (marked * in the tree) "
        "contains the control named in the condition that helps with the user's task."
    ),
    "consequence": (
        "Ask WHAT HAPPENS after the user interacts with the target control (marked * in "
        "the tree) — which page, panel, dialog, or state appears next."
    ),
    "target_label": (
        "Ask WHAT TEXT or label is shown on the target control (marked * in the tree), "
        "so the answer is its visible text."
    ),
    "target_region": (
        "Ask WHERE on the page the target element (marked * in the tree) is located, so "
        "the answer is a coarse 3x3 region (top-left, top-center, ..., bottom-right)."
    ),
}

GENERIC_PROMPT = (
    "Ask ONE natural, specific question about the target element (marked * in the tree), "
    "so a person looking at the page can answer it."
)

#: What the answer should look like for each type.  This is *not* the gold answer; it
#: only tells the generator which kind of question is scorable, which is what keeps the
#: six types comparable when the wording is free.
ANSWER_CONTRACTS: dict[str, str] = {
    "container_membership": (
        "Answer contract: the expected answer is the *name* of the section/card/form/panel "
        "that contains the target control. Ask which section/container holds it and name "
        "the control by its visible label."
    ),
    "sibling_disambiguation": (
        "Answer contract: the expected answer distinguishes the correct copy by its "
        "section or region. Say that several controls share the same label, then ask which "
        "one the task needs."
    ),
    "absence": (
        "Answer contract: the expected answer is Yes or No. Start with Does/Is/Can/Will and "
        "name both the section and the control that may or may not be inside it."
    ),
    "consequence": (
        "Answer contract: the expected answer is what opens, changes, or is confirmed after "
        "the click (a page, dialog, confirmation, deletion, ...). Start with what happens."
    ),
    "target_label": (
        "Answer contract: the expected answer is the exact visible text on the target "
        "control. Ask what text/label is shown on it."
    ),
    "target_region": (
        "Answer contract: the expected answer is a coarse 3x3 region (top-left, ...). Ask "
        "where / in which part of the page the target is located."
    ),
}

#: Explanations that help a text-only model read the indented outline as a *tree*.
TREE_LEGEND = (
    "How to read the UI tree:\n"
    "- One line = one element. Indentation is nesting: a more-indented line is a child "
    "of the nearest line above it with less indentation.\n"
    "- The line format is: <tag> role \"visible label\".  A missing label means the "
    "element is structural and its children carry the text.\n"
    "- `*` marks the target node the question must be about. Other focus lines may name "
    "the containing section, a same-label sibling, or a reference control explicitly.\n"
    "- A section/container is named by its heading or aria-label, never by indentation "
    "or by a node number."
)

SILENT_PLAN = (
    "Before writing, silently identify: (1) the user's goal, (2) the target node and the "
    "branch it sits in, (3) any section or same-label control that distinguishes it, and "
    "(4) the exact visible words that make the question answerable. Do not print this plan."
)

GROUNDING_RULES = (
    "Grounding rules:\n"
    "- Quote at least one exact visible label from the tree so the question is anchored to "
    "the real page.\n"
    "- Refer to a section/container by its heading or aria-label, not by a node id or by "
    "its indentation.\n"
    "- Name the role (button, link, text field, section, ...) only when the tree shows it.\n"
    "- Use the answer contract only to choose the question type; do not copy its wording, "
    "and do not copy any example question. Paraphrase in your own words.\n"
    "- Vary the opening and phrasing across rows instead of reusing one rigid template.\n"
    "- Never write '*', 'the target', 'the marked node', a node id, or the word 'tree' in "
    "the question.\n"
    "- Do not answer the question and do not include the expected answer.\n"
    "- Output exactly one natural question ending with '?'."
)

PROMPT_VERSIONS: tuple[str, ...] = ("v1", "v2")

_RULES = (
    "Rules:\n"
    "- Never write '*' or 'marked *' in your question; replace '*' with the element's "
    "actual visible label and role from the tree.\n"
    "- Bad (forbidden): Which section contains the control marked *?\n"
    "- Good: Which section of the page contains the \"Checkout\" button?\n"
    "- Vary your phrasing naturally across questions instead of repeating one rigid "
    "template, while keeping the required question type clear.\n"
    "- Do not answer the question, do not explain, and do not wrap the output in quotes.\n"
    "- Output exactly one question, ending with '?'."
)

#: ``bench.py`` prefixes every ``condition`` with this generic instruction; the runner
#: replaces it with the type-specific one above.
_PREAMBLE = "You are building ONE question"

_WORD_RE = re.compile(r"[a-z0-9]+")

#: Unicode dashes/minus are not folded by NFKD; map them so ``top–left`` == ``top-left``.
_DASHES = str.maketrans({**{chr(code): "-" for code in range(0x2010, 0x2016)}, "\u2212": "-"})


# --------------------------------------------------------------------------- #
# Prompt building (pure)
# --------------------------------------------------------------------------- #
def condition_body(condition: Any) -> str:
    """``condition`` without the generic generator preamble (task + outline remain)."""
    text = str(condition or "").strip()
    if text.startswith(_PREAMBLE):
        _, _, rest = text.partition("\n\n")
        return rest.strip()
    return text


_FOCUS_NAMES = {
    "anchor": "target",
    "container": "container",
    "candidate": "same-label candidate",
    "reference": "reference control",
}


def focus_lines(row: dict[str, Any]) -> list[str]:
    """A compact, tree-derived evidence block for prompt v2.

    Older bench files only carry ``tag``/``role``/``label`` per referent; newer files also
    carry the rendered ``line`` and the ancestor ``path``.  Both are handled, so v2 can
    be used without rebuilding the dataset.
    """
    refs = [ref for ref in (row.get("referents") or []) if isinstance(ref, dict)]
    if not refs:
        return []
    lines: list[str] = []
    for ref in refs:
        kind = str(ref.get("kind") or "")
        role = str(ref.get("role") or ref.get("tag") or "element")
        label = str(ref.get("label") or "").strip()
        shown = f' "{label}"' if label else ""
        line = str(ref.get("line") or f"<{ref.get('tag') or '?'}> {role}{shown}")
        name = _FOCUS_NAMES.get(kind, kind or "element")
        lines.append(f"- {name}: {line}")
        path = [str(part) for part in (ref.get("path") or [])]
        if len(path) > 1:
            lines.append(f"  path: {' > '.join(path)}")
    if not lines:
        return []
    return ["Structural evidence from the tree:", *lines]


def build_prompt(
    row: dict[str, Any],
    *,
    with_image: bool = False,
    prompt_version: str = "v2",
) -> str:
    """The full instruction for one bench row (uses ``condition``, never ``answer``).

    ``v2`` adds an explicit tree legend, silent reasoning plan, answer contract,
    grounding rules, and a focus block rendered from ``row["referents"]``.  It still ends
    with the original condition (task + outline), so the ``*`` marker is the last thing
    the model reads.
    """
    if prompt_version == "v1":
        return _build_prompt_v1(row, with_image=with_image)
    if prompt_version != "v2":
        raise ValueError(
            f"unknown prompt version {prompt_version!r}; choose from {PROMPT_VERSIONS}"
        )

    kind = str(row.get("type") or "")
    head = [
        "You write one evaluation question for a web-page question-answering benchmark.",
        "",
        TYPE_PROMPTS.get(kind, GENERIC_PROMPT),
        ANSWER_CONTRACTS.get(kind, ""),
        "",
        TREE_LEGEND,
        "",
        SILENT_PLAN,
        "",
        GROUNDING_RULES,
    ]
    if with_image:
        head.append(
            "A screenshot of the same page is attached. Use it to check what is visible, "
            "but take names and roles from the UI tree."
        )
    body = condition_body(row.get("condition") or row.get("input") or "")
    # New bench files already embed the focus block in ``condition``; older ones do not.
    focus = [] if "Structural evidence from the tree:" in body else focus_lines(row)
    if focus:
        head.extend(["", *focus])
    return "\n".join(part for part in head if part is not None).rstrip() + "\n\n" + body


def _build_prompt_v1(row: dict[str, Any], *, with_image: bool = False) -> str:
    """The original flat prompt, kept so old reports stay reproducible."""
    kind = str(row.get("type") or "")
    head = ["You write evaluation questions for a web-page question-answering benchmark."]
    head.append(TYPE_PROMPTS.get(kind, GENERIC_PROMPT))
    if with_image:
        head.append(
            "A screenshot of the same page is attached; the outline below is its "
            "accessible UI structure."
        )
    head.append(_RULES)
    body = condition_body(row.get("condition") or row.get("input") or "")
    return "\n".join(head) + "\n\n" + body


# --------------------------------------------------------------------------- #
# Scoring helpers (pure)
# --------------------------------------------------------------------------- #
def normalize(text: Any) -> str:
    """Lowercase, accent-folded, whitespace-collapsed text."""
    raw = unicodedata.normalize("NFKD", str(text or ""))
    ascii_text = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_text.translate(_DASHES)).strip().lower()


def tokens(text: Any) -> list[str]:
    """Word-level tokens (hyphens split, so ``top-left`` == ``top left``)."""
    return _WORD_RE.findall(normalize(text).replace("-", " "))


def token_f1(prediction: Any, gold: Any) -> float:
    """Bag-of-words F1 against the gold question."""
    pred, ref = Counter(tokens(prediction)), Counter(tokens(gold))
    if not pred or not ref:
        return 0.0
    overlap = sum((pred & ref).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(ref.values())
    return round(2 * precision * recall / (precision + recall), 4)


def _lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    """Length of the longest common subsequence (two rolling rows, O(len(right)))."""
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: Any, gold: Any) -> float:
    """Token-level ROUGE-L F-measure against the gold question."""
    pred, ref = tokens(prediction), tokens(gold)
    if not pred or not ref:
        return 0.0
    lcs = _lcs_length(pred, ref)
    if not lcs:
        return 0.0
    precision, recall = lcs / len(pred), lcs / len(ref)
    return round(2 * precision * recall / (precision + recall), 4)


def answer_mentioned(prediction: Any, answer: Any) -> bool | None:
    """Whether the prediction names the gold answer (whole words, hyphen-insensitive).

    ``None`` when there is no gold answer to check (the row is then left out of the mean).
    """
    gold = normalize(answer).replace("-", " ")
    if not gold:
        return None
    text = normalize(prediction).replace("-", " ")
    if re.search(rf"(?<![a-z0-9]){re.escape(gold)}(?![a-z0-9])", text):
        return True
    gold_tokens = tokens(answer)
    return bool(gold_tokens) and all(token in set(tokens(prediction)) for token in gold_tokens)


def is_question(text: Any) -> bool:
    """A cheap sanity check: did the model actually write a question?"""
    return "?" in str(text or "")


#: Function words dropped before comparing referents (question words are shared by every
#: type, so they say nothing about *which* thing the question is about).
_STOPWORDS = frozenset(
    "a an the of in on at to for and or is are was were be been being by with that this "
    "these those from as it its their his her user users page question which what where "
    "when who whom whose does do did can could will would should may might must".split()
)

_QUOTED_RE = re.compile(r'"([^"]{2,160})"')

#: Openers that make a question answerable by yes/no.
_YES_NO = frozenset({"does", "do", "is", "are", "can", "will", "has", "have", "should", "would"})

#: Per-type wording that a correct question is expected to contain.
_SHAPE_HINTS: dict[str, tuple[str, ...]] = {
    "target_region": (
        "where",
        "which part",
        "what part",
        "region",
        "area of the page",
        "located",
    ),
    "container_membership": (
        "which section",
        "what section",
        "which card",
        "which panel",
        "which form",
        "which part of the page",
        "which area",
        "which menu",
        "which modal",
        "which dialog",
    ),
    "consequence": (
        "what happen",
        "what will happen",
        "what occurs",
        "what will occur",
        "what comes next",
    ),
    "target_label": (
        "what text",
        "which text",
        "what label",
        "what is the label",
        "what does",
        "what is written",
        "what's written",
        "what word",
        "text on",
    ),
}

#: Wording that signals "several identical controls".
_SIBLING_HINTS = (
    "same",
    "identical",
    "duplicate",
    "labelled",
    "labeled",
    "called",
    "two",
    "three",
    "four",
    "several",
    "multiple",
    "both",
    "all",
)


def content_tokens(text: Any) -> set[str]:
    """Tokens minus stopwords (shared ``tokens()`` normalisation)."""
    return {token for token in tokens(text) if token not in _STOPWORDS}


def quoted_referents(question: Any, task: Any = "") -> list[str]:
    """Quoted spans in the gold question that name on-page referents.

    The task text is quoted in most templates (``... for "Book a car ...""``) and is
    already in the prompt, so spans that mostly overlap the task are dropped; what is
    left is the control/section the question is about.
    """
    task_tokens = content_tokens(task)
    referents: list[str] = []
    for span in _QUOTED_RE.findall(str(question or "")):
        span_tokens = content_tokens(span)
        if not span_tokens:
            continue
        if task_tokens and len(span_tokens & task_tokens) / len(span_tokens) >= 0.5:
            continue
        referents.append(span)
    return referents


def referent_coverage(prediction: Any, gold_question: Any, task: Any = "") -> float | None:
    """Share of the gold question's referents that the prediction also names.

    ``None`` when the gold question names no referent beyond the task (target_label /
    target_region: there the model has to infer the control from the task text).
    """
    spans = quoted_referents(gold_question, task)
    if not spans:
        return None
    predicted = content_tokens(prediction)
    hits = sum(1.0 for span in spans if content_tokens(span) <= predicted)
    return round(hits / len(spans), 3)


def question_shape_ok(kind: str, question: Any) -> bool | None:
    """Whether the question has the form the type asks for (``None`` = not checked)."""
    text = normalize(question)
    if not text:
        return False
    if kind == "absence":
        words = tokens(question)
        return bool(words) and words[0] in _YES_NO
    if kind == "sibling_disambiguation":
        return "which" in text and any(hint in text for hint in _SIBLING_HINTS)
    hints = _SHAPE_HINTS.get(kind)
    if hints is None:
        return None
    if kind == "consequence" and text.startswith("if "):
        return True
    return any(hint in text for hint in hints)


# --------------------------------------------------------------------------- #
# Row selection
# --------------------------------------------------------------------------- #
def select_rows(
    rows: Iterable[dict[str, Any]],
    *,
    types: Iterable[str] | None = None,
    per_type: int | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filter by type and cap each type, keeping the file order (already sampled)."""
    wanted = set(types) if types else None
    picked: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for row in rows:
        kind = str(row.get("type"))
        if wanted is not None and kind not in wanted:
            continue
        if per_type is not None and counts[kind] >= per_type:
            continue
        counts[kind] += 1
        picked.append(row)
        if limit is not None and len(picked) >= limit:
            break
    return picked


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def _mean(values: Iterable[float]) -> float:
    materialized = [float(value) for value in values]
    return round(sum(materialized) / len(materialized), 3) if materialized else 0.0


def _block(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one group of scored records."""
    return {
        "n": len(records),
        "predicted": sum(1 for record in records if record["prediction"]),
        "asks_rate": _mean(1.0 if record["asks"] else 0.0 for record in records),
        "shape_ok_rate": _mean(
            1.0 if record["shape"] else 0.0
            for record in records
            if record["shape"] is not None and record["prediction"]
        ),
        "referent_coverage": _mean(
            record["referent"]
            for record in records
            if record["referent"] is not None and record["prediction"]
        ),
        "answer_leak": _mean(
            1.0 if record["leak"] else 0.0 for record in records if record["leak"] is not None
        ),
        "token_f1": _mean(record["token_f1"] for record in records),
        "rouge_l": _mean(record["rouge_l"] for record in records),
        "exact_match": _mean(1.0 if record["exact"] else 0.0 for record in records),
    }


def score_predictions(
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score ``predictions`` (keyed by ``id``) against the gold rows."""
    records: list[dict[str, Any]] = []
    for row in rows:
        row_id = str(row.get("id"))
        prediction = str(predictions.get(row_id, {}).get("prediction") or "")
        kind = str(row.get("type"))
        gold_question = str(row.get("question") or "")
        gold_answer = str(row.get("answer") or "")
        task = str(row.get("meta", {}).get("task") or "")
        records.append(
            {
                "id": row_id,
                "type": kind,
                "requires_tree": bool(row.get("meta", {}).get("requires_tree")),
                "prediction": prediction,
                "gold_question": gold_question,
                "gold_answer": gold_answer,
                "asks": is_question(prediction),
                "shape": question_shape_ok(kind, prediction),
                "referent": referent_coverage(prediction, gold_question, task),
                "leak": answer_mentioned(prediction, gold_answer),
                "token_f1": token_f1(prediction, gold_question),
                "rouge_l": rouge_l(prediction, gold_question),
                "exact": bool(prediction) and normalize(prediction) == normalize(gold_question),
            }
        )

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_type[record["type"]].append(record)

    ordered = [kind for kind in TYPES if kind in by_type]
    ordered += sorted(kind for kind in by_type if kind not in TYPES)
    tree_yes = [record for record in records if record["requires_tree"]]
    tree_no = [record for record in records if not record["requires_tree"]]

    evaluation = {
        "rows": len(rows),
        "predicted": sum(1 for row in rows if str(row.get("id")) in predictions),
        "totals": _block(records),
        "by_type": {kind: _block(by_type[kind]) for kind in ordered},
        "by_track": {
            "tree_yes": _block(tree_yes),
            "tree_no": _block(tree_no),
        },
    }
    evaluation["warnings"] = build_warnings(evaluation, records)
    return evaluation


def build_warnings(evaluation: dict[str, Any], records: list[dict[str, Any]]) -> list[str]:
    """Human-readable red flags; each one has a known cause and a known fix."""
    warnings: list[str] = []
    totals = evaluation["totals"]
    if not evaluation["rows"]:
        return ["no rows selected: check --types / --per-type and the examples path"]

    missing = evaluation["rows"] - evaluation["predicted"]
    if missing:
        warnings.append(
            f"{missing} row(s) have no prediction yet; run the command again (resume) "
            "before trusting the means"
        )
    empty = sum(1 for record in records if not record["prediction"])
    if empty:
        warnings.append(
            f"{empty} prediction(s) are empty — the model returned nothing, often a "
            "tokenizer/chat-template problem rather than a hard question"
        )
    if totals["asks_rate"] < 0.9:
        warnings.append(
            f"only {totals['asks_rate']:.0%} of predictions contain '?': the model is "
            "probably answering or explaining instead of asking; tighten the prompt or "
            "raise --max-new-tokens"
        )
    if totals["shape_ok_rate"] < 0.6:
        warnings.append(
            f"only {totals['shape_ok_rate']:.0%} of questions have the form their type asks "
            "for (yes/no, which section, what happens…): fix TYPE_PROMPTS before judging "
            "the model"
        )
    if totals["answer_leak"] > 0.2:
        warnings.append(
            f"{totals['answer_leak']:.0%} of questions contain the gold answer: a correct "
            "question must not give the answer away"
        )
    for kind, block in evaluation["by_type"].items():
        if (
            block["n"] >= 3
            and block["referent_coverage"] > 0
            and block["referent_coverage"] < 0.3
        ):
            warnings.append(
                f"{kind}: referent coverage {block['referent_coverage']:.2f} — the generated "
                "questions talk about a different control/section than the gold question"
            )
    if totals["token_f1"] < 0.15 and totals["asks_rate"] >= 0.9:
        warnings.append(
            f"token F1 {totals['token_f1']:.2f} is low: wording differs from the reference "
            "templates, which is normal zero-shot; read shape and referent coverage first"
        )
    return warnings


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def render_markdown(evaluation: dict[str, Any], *, split: str, settings: dict[str, Any]) -> str:
    totals = evaluation["totals"]
    lines = [
        f"# TreeVQG-Bench v1 — question generation — `{split}`",
        "",
        f"- model: `{settings.get('model')}`",
        f"- examples: `{settings.get('examples')}`",
        f"- screenshot given to the model: {'yes' if settings.get('with_image') else 'no'}",
        f"- rows: {evaluation['rows']} (predicted: {evaluation['predicted']})",
        "",
        "| type | n | asks | shape | referent | leak | token F1 | ROUGE-L |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, block in evaluation["by_type"].items():
        lines.append(_markdown_row(kind, block))
    lines += [
        "",
        "## Aggregate",
        "",
        "| group | n | asks | shape | referent | leak | token F1 | ROUGE-L |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, block in [("all", totals), *evaluation["by_track"].items()]:
        if not block["n"]:
            continue
        lines.append(_markdown_row(name, block))
    lines += ["", "## Warnings", ""]
    warnings = evaluation["warnings"]
    lines += [f"- {warning}" for warning in warnings] if warnings else ["- none"]
    lines += [
        "",
        "## How to read this",
        "",
        "- `asks` must be ~1.0; below that the run is invalid, not just weak.",
        "- `shape` = the question has the form its type asks for (yes/no opener, "
        "“which section”, “what happens”, “what text”). A vague question fails here.",
        "- `referent` = the quoted control/section named by the gold question also appears "
        "in the generated one. `n/a` for `target_label`/`target_region`, where the gold "
        "question names no referent beyond the task.",
        "- `leak` = the question contains the gold answer. **Lower is better**; a correct "
        "question must not give its answer away.",
        "- `token F1` / `ROUGE-L` compare wording with one reference template: useful for "
        "regressions, not as the headline score.",
        "",
    ]
    return "\n".join(lines)


def _markdown_row(name: str, block: dict[str, Any]) -> str:
    referent = f"{block['referent_coverage']:.2f}" if block["referent_coverage"] > 0 else "n/a"
    return (
        f"| `{name}` | {block['n']} | {block['asks_rate']:.2f} | "
        f"{block['shape_ok_rate']:.2f} | {referent} | {block['answer_leak']:.2f} | "
        f"{block['token_f1']:.2f} | {block['rouge_l']:.2f} |"
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def resolve_model_name(name: str) -> str:
    """``Qwen/...`` -> ``vlm/Qwen/...``; known prefixes pass through."""
    if name.startswith(("api/", "hf/", "vlm/")):
        return name
    return f"vlm/{name}"


def load_model(
    name: str,
    *,
    max_new_tokens: int = 96,
    load_in_4bit: bool = False,
    max_pixels: int | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    extra_body: dict[str, Any] | None = None,
    completion_tokens: bool = False,
) -> Any:
    """Build a backend from :mod:`mind2web_vqg.models` (imports torch only here)."""
    from mind2web_vqg.models import build_model

    resolved = resolve_model_name(name)
    if resolved.startswith("api/"):
        # APIModel uses ``max_tokens``; passing ``max_new_tokens`` here used to raise.
        kwargs: dict[str, Any] = {
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        }
        if base_url:
            kwargs["base_url"] = base_url
        if api_key:
            kwargs["api_key"] = api_key
        if extra_body:
            kwargs["extra_body"] = extra_body
        if completion_tokens:
            kwargs["completion_tokens"] = completion_tokens
    elif resolved.startswith("hf/"):
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        }
    else:
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "load_in_4bit": load_in_4bit,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        }
        if max_pixels:
            kwargs["max_pixels"] = max_pixels
    return build_model(resolved, **kwargs)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_dir_for(model_name: str, split: str, out_dir: str | Path | None = None) -> Path:
    if out_dir:
        return Path(out_dir)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)
    return OUTPUT_DIR / "bench_eval" / split / slug


def read_predictions(path: str | Path) -> dict[str, dict[str, Any]]:
    """``{id: record}`` from a (possibly incomplete) ``predictions.jsonl``."""
    path = Path(path)
    if not path.is_file():
        return {}
    return {str(row.get("id")): row for row in tree_io.read_jsonl(path) if row.get("id")}


def generate(
    rows: list[dict[str, Any]],
    *,
    out_dir: str | Path,
    model: Any,
    model_name: str,
    with_image: bool = False,
    resume: bool = True,
    progress: Any = None,
    prompt_version: str = "v2",
    run: int = 1,
    meta_extra: dict[str, Any] | None = None,
) -> Path:
    """Write one prediction per row to ``<out_dir>/predictions.jsonl``, resuming by id.

    Each line is flushed immediately, so an interrupted 7B run keeps its work and the
    next invocation only redoes the missing ids.  A small ``run.json`` records the prompt
    version and model, so a changed setting cannot silently reuse stale predictions.
    """
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "predictions.jsonl"
    meta_path = destination / "run.json"
    meta = {
        "model": model_name,
        "prompt_version": prompt_version,
        "with_image": with_image,
        "run": run,
        **(meta_extra or {}),
    }
    if resume and meta_path.is_file():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        changed = [
            key
            for key, value in meta.items()
            if key in previous and previous[key] != value
        ]
        if changed:
            details = ", ".join(
                f"{key}: {previous[key]!r} -> {meta[key]!r}" for key in changed
            )
            raise ValueError(
                f"{destination} was generated with different settings ({details}). "
                "Use --no-resume, a new --out-dir, or rebuild."
            )
    else:
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    done = set(read_predictions(path)) if resume else set()
    todo = [row for row in rows if str(row.get("id")) not in done]
    print(f"[bench-eval] {len(rows)} row(s), {len(done)} already predicted, {len(todo)} to go")

    missing_images = 0
    with open(path, "a" if resume else "w", encoding="utf-8") as handle:
        for index, row in enumerate(todo, start=1):
            image = row.get("image") if with_image else None
            if image and not Path(str(image)).is_file():
                missing_images += 1
                image = None
            prompt = build_prompt(row, with_image=bool(image), prompt_version=prompt_version)
            prediction = model.generate(prompt, image=image)
            record = {
                "id": str(row.get("id")),
                "type": row.get("type"),
                "website": row.get("meta", {}).get("website"),
                "prediction": prediction,
                "gold_question": row.get("question"),
                "gold_answer": row.get("answer"),
                "image": image,
                "model": model_name,
                "run": run,
                "prompt_version": prompt_version,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if progress is not None:
                progress(index, len(todo), record)

    if missing_images:
        print(
            f"[bench-eval] warning: {missing_images} screenshot(s) were missing; those rows "
            "ran text-only (check the `image` paths in examples.jsonl)"
        )
    return path


def print_summary(evaluation: dict[str, Any], *, model_name: str, with_image: bool) -> None:
    print(f"[bench-eval] model: {model_name} | screenshot: {'yes' if with_image else 'no'}")
    print(
        f"{'type':26s} {'n':>4s} {'asks':>5s} {'shape':>6s} {'refer':>6s} "
        f"{'leak':>5s} {'F1':>6s} {'ROUGE-L':>8s}"
    )
    for kind, block in evaluation["by_type"].items():
        print(f"{kind:26s} " + _summary_row(block))
    print(f"{'ALL':26s} " + _summary_row(evaluation["totals"]))
    for name, block in evaluation["by_track"].items():
        if block["n"]:
            print(f"{name:26s} " + _summary_row(block))
    for warning in evaluation["warnings"]:
        print(f"[bench-eval] warning: {warning}")


def _summary_row(block: dict[str, Any]) -> str:
    referent = f"{block['referent_coverage']:6.2f}" if block["referent_coverage"] > 0 else "   n/a"
    return (
        f"{block['n']:4d} {block['asks_rate']:5.2f} {block['shape_ok_rate']:6.2f} "
        f"{referent} {block['answer_leak']:5.2f} {block['token_f1']:6.2f} "
        f"{block['rouge_l']:8.2f}"
    )


def default_examples_path(split: str) -> Path:
    return PROCESSED_DIR / "bench" / "v1" / split / "examples.jsonl"


def run_eval(
    examples_path: str | Path | None = None,
    *,
    split: str = "test_task",
    types: Iterable[str] | None = None,
    per_type: int | None = None,
    limit: int | None = None,
    model_name: str = DEFAULT_MODEL,
    with_image: bool = False,
    max_new_tokens: int = 96,
    load_in_4bit: bool = False,
    max_pixels: int | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    prompt_version: str = "v2",
    out_dir: str | Path | None = None,
    resume: bool = True,
    model: Any = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Select rows, generate the missing predictions, score, and write the three files."""
    path = Path(examples_path) if examples_path else default_examples_path(split)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `uv run m2w-build-bench --split {split}` first."
        )

    rows = select_rows(tree_io.read_jsonl(path), types=types, per_type=per_type, limit=limit)
    if not rows:
        raise ValueError(
            f"no rows selected from {path}; check --types {list(types or TYPES)} / --per-type"
        )

    if dry_run:
        print(f"[bench-eval] dry run: {len(rows)} row(s) from {path} (no model loaded)")
        for row in rows[:3]:
            print(f"\n--- {row.get('type')} {row.get('id')} ---")
            print(build_prompt(row, with_image=with_image, prompt_version=prompt_version))
        return {
            "dry_run": True,
            "examples": str(path),
            "rows": len(rows),
            "model": model_name,
            "prompt_version": prompt_version,
        }

    destination = run_dir_for(model_name, split, out_dir)
    backend = model or load_model(
        model_name,
        max_new_tokens=max_new_tokens,
        load_in_4bit=load_in_4bit,
        max_pixels=max_pixels,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    predictions_path = generate(
        rows,
        out_dir=destination,
        model=backend,
        model_name=model_name,
        with_image=with_image,
        resume=resume,
        prompt_version=prompt_version,
        meta_extra={
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        },
    )

    predictions = read_predictions(predictions_path)
    evaluation = score_predictions(rows, predictions)
    settings = {
        "split": split,
        "model": model_name,
        "examples": str(path),
        "with_image": with_image,
        "types": list(types or TYPES),
        "per_type": per_type,
        "limit": limit,
        "prompt_version": prompt_version,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "predictions": str(predictions_path),
    }
    evaluation["settings"] = settings

    tree_io.write_json(evaluation, destination / "metrics.json")
    report = render_markdown(evaluation, split=split, settings=settings)
    (destination / "report.md").write_text(report, encoding="utf-8")

    print_summary(evaluation, model_name=model_name, with_image=with_image)
    print(f"[bench-eval] predictions -> {predictions_path}")
    print(f"[bench-eval] metrics     -> {destination / 'metrics.json'}")
    print(f"[bench-eval] report      -> {destination / 'report.md'}")
    return evaluation


def main(argv: list[str] | None = None) -> int:
    ensure_utf8()
    parser = argparse.ArgumentParser(
        description="Generate questions for TreeVQG-Bench with a local model and score them."
    )
    parser.add_argument("--examples", default=None, help="bench examples.jsonl")
    parser.add_argument("--split", default="test_task", help="used to find the default path")
    parser.add_argument("--types", nargs="+", default=None, choices=list(TYPES))
    parser.add_argument("--per-type", type=int, default=None, help="cap rows per type")
    parser.add_argument("--limit", type=int, default=None, help="cap rows in total")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"api/..., hf/... or vlm/... (default {DEFAULT_MODEL}); a bare repo id = vlm/",
    )
    parser.add_argument(
        "--with-image", action="store_true", help="also give the screenshot to the model"
    )
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--load-in-4bit", action="store_true", help="QLoRA-style 4-bit load")
    parser.add_argument("--max-pixels", type=int, default=None, help="per-image pixel budget")
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="0 = greedy; >0 enables sampling"
    )
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--prompt",
        default="v2",
        choices=list(PROMPT_VERSIONS),
        help="v1 = original flat prompt, v2 = tree legend + focus block (default)",
    )
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--no-resume", action="store_true", help="ignore existing predictions")
    parser.add_argument("--dry-run", action="store_true", help="print prompts, load no model")
    args = parser.parse_args(argv)

    run_eval(
        args.examples,
        split=args.split,
        types=args.types,
        per_type=args.per_type,
        limit=args.limit,
        model_name=args.model,
        with_image=args.with_image,
        max_new_tokens=args.max_new_tokens,
        load_in_4bit=args.load_in_4bit,
        max_pixels=args.max_pixels,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        prompt_version=args.prompt,
        out_dir=args.out_dir,
        resume=not args.no_resume,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
