"""Render a TreeVQG-Bench sample as a self-contained HTML gallery.

The point of this tool is to make a generated question **checkable in five seconds**:
the screenshot is cropped around the referents, every node the question depends on is
drawn on the image, and the question/answer pair sits next to it. Without that, a
``container_membership`` row and a ``target_label`` row look equally plausible in JSONL.

The page has two levels:

* **Tổng quan** — KPI tiles plus charts (questions per type, answer sources, leakage,
  website coverage, and the build funnel from ``stats.json`` when it is next to the
  examples file). This is the one-glance view of the whole sample.
* **Theo type** — one collapsible section per question type, each with its own stats and
  cards. A sticky toolbar filters by type / website / tree / leakage and searches across
  question, task and answer, so a 120-row gallery stays navigable.

Outputs (default ``outputs/bench_v1_demo``)::

    gallery.html      overview dashboard + one section per type
    summary.md        per-type counts, leakage, answer sources
    images/*.jpg      crops around the referents

Usage::

    uv run m2w-visualize-bench \
        --examples data/processed/bench/v1/test_task/examples.jsonl \
        --out-dir outputs/bench_v1_demo --per-type 3

    # whole split, still one page
    uv run m2w-visualize-bench --examples ... --per-type 0
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from mind2web_vqg.cli import ensure_utf8
from mind2web_vqg.paths import OUTPUT_DIR
from mind2web_vqg.treevqg import io as tree_io
from mind2web_vqg.treevqg.bench import REQUIRES_TREE, TYPE_DESCRIPTIONS, TYPES

#: Draw order + colour per referent kind.
_KIND_STYLE: dict[str, tuple[str, str, str]] = {
    # kind: (colour, border style, human label)
    "anchor": ("#e11d48", "solid", "anchor"),
    "container": ("#16a34a", "dashed", "container"),
    "candidate": ("#f59e0b", "dashed", "same-label candidate"),
    "reference": ("#2563eb", "dotted", "reference"),
}

#: One colour per question type, reused by the overview charts, the type chips and the
#: section headers so the same colour always means the same type.
_TYPE_COLORS: dict[str, str] = {
    "container_membership": "#2563eb",
    "sibling_disambiguation": "#7c3aed",
    "absence": "#0891b2",
    "consequence": "#ea580c",
    "target_label": "#16a34a",
    "target_region": "#ca8a04",
}

_MIN_WIDTH = 900
_MIN_HEIGHT = 620
_PAD = 70


def _slug(value: str, limit: int = 90) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value)
    return cleaned[:limit] or "row"


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _type_color(kind: str) -> str:
    if kind in _TYPE_COLORS:
        return _TYPE_COLORS[kind]
    # Deterministic fallback palette for arbitrary types / levels (L1, L2, L3, H2, etc.)
    palette = ("#2563eb", "#7c3aed", "#0891b2", "#ea580c", "#16a34a", "#db2777", "#4f46e5")
    idx = sum(ord(ch) for ch in kind) % len(palette)
    return palette[idx]


def _row_type(row: dict[str, Any]) -> str:
    return str(row.get("type") or row.get("level") or _meta(row).get("level") or "unknown")


def _row_question(row: dict[str, Any]) -> str:
    return str(
        row.get("question")
        or row.get("gold_question")
        or row.get("target")
        or ""
    )


def _row_answer(row: dict[str, Any]) -> str:
    return str(row.get("answer") or row.get("gold_answer") or "")


def _row_prediction(row: dict[str, Any]) -> str:
    return str(row.get("prediction") or "")


def _row_task(row: dict[str, Any]) -> str:
    meta = _meta(row)
    if meta.get("task"):
        return str(meta["task"])
    if row.get("task"):
        return str(row["task"])
    raw_input = str(row.get("input") or "")
    for line in raw_input.splitlines():
        if line.lower().startswith("task:"):
            return line.split(":", 1)[1].strip()
    return ""


def _ordered_types(rows: list[dict[str, Any]]) -> list[str]:
    present = {_row_type(row) for row in rows}
    ordered = [kind for kind in TYPES if kind in present]
    return ordered + sorted(present - set(ordered))


def _meta(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("meta") or {}


def _website(row: dict[str, Any]) -> str:
    return str(_meta(row).get("website") or row.get("website") or "?")


def _requires_tree(row: dict[str, Any]) -> bool:
    meta = _meta(row)
    if "requires_tree" in meta:
        return bool(meta["requires_tree"])
    kind = _row_type(row)
    return kind in REQUIRES_TREE or kind in {"L2", "L3"}


def _is_leaky(row: dict[str, Any]) -> bool:
    meta = _meta(row)
    return bool(meta.get("answer_in_input") or meta.get("answer_in_question"))


def _rate(group: list[dict[str, Any]], key: str) -> float:
    if not group:
        return 0.0
    return sum(1 for row in group if _meta(row).get(key)) / len(group)


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


# --------------------------------------------------------------------------- #
# Dataset-level summaries (used by the overview + print view)
# --------------------------------------------------------------------------- #
def _type_summary_table(rows: list[dict[str, Any]]) -> str:
    """One compact table that answers: what is in each type, and how balanced is it?"""
    kinds = _ordered_types(rows)
    head = (
        "<thead><tr><th>type</th><th>n</th><th>tree</th><th>website</th>"
        "<th>từ/câu</th><th>ref/câu</th><th>leak input</th><th>leak Q</th>"
        "<th>prediction</th></tr></thead>"
    )
    body: list[str] = []
    for kind in kinds:
        group = [row for row in rows if _row_type(row) == kind]
        n = len(group)
        tree = any(_requires_tree(row) for row in group)
        sites = len({_website(row) for row in group})
        words = (
            sum(len(_row_question(row).split()) for row in group) / n if n else 0.0
        )
        refs = sum(len(row.get("referents") or []) for row in group)
        preds = sum(1 for row in group if _row_prediction(row))
        body.append(
            "<tr>"
            f'<td><span class="dot" style="background:{_type_color(kind)}"></span>'
            f"{_esc(kind)}</td>"
            f'<td class="num">{n}</td>'
            f'<td class="num">{"yes" if tree else "no"}</td>'
            f'<td class="num">{sites}</td>'
            f'<td class="num">{words:.1f}</td>'
            f'<td class="num">{refs / n:.1f}</td>'
            f'<td class="num">{_pct(_rate(group, "answer_in_input"))}</td>'
            f'<td class="num">{_pct(_rate(group, "answer_in_question"))}</td>'
            f'<td class="num">{preds}/{n}</td>'
            "</tr>"
        )
    table = (
        f'<div class="table-scroll"><table class="rates">{head}<tbody>'
        f'{"".join(body)}</tbody></table></div>'
    )
    return _panel(
        "Tổng hợp theo type",
        table,
        note=(
            "Bảng dataset: số câu, độ phủ website, độ dài câu, số referent và leak. "
            "Điểm model nằm ở panel Đánh giá model."
        ),
        span=True,
    )


def _dataset_health(rows: list[dict[str, Any]]) -> str:
    """Counts that often explain why a row looks wrong before blaming the model."""
    total = len(rows)
    if not total:
        return ""
    missing_image = sum(
        1
        for row in rows
        if not row.get("image") or not Path(str(row["image"])).is_file()
    )
    no_refs = sum(1 for row in rows if not (row.get("referents") or []))
    no_pred = sum(1 for row in rows if not _row_prediction(row))
    short = sum(1 for row in rows if len(_row_question(row).split()) < 5)
    long = sum(1 for row in rows if len(_row_question(row).split()) > 30)
    leak_in = sum(1 for row in rows if _meta(row).get("answer_in_input"))
    leak_q = sum(1 for row in rows if _meta(row).get("answer_in_question"))
    checks = [
        ("Ảnh thiếu / text-only", missing_image, "không có crop/full để review"),
        ("Không có referent", no_refs, "không vẽ được box; câu có thể vẫn hợp lệ"),
        ("Chưa có prediction", no_pred, "chưa chạy generator cho row này"),
        ("Câu < 5 từ", short, "có thể quá chung chung"),
        ("Câu > 30 từ", long, "có thể quá rườm rà"),
        ("Answer trong input", leak_in, "người trả lời có thể copy đáp án"),
        ("Answer trong câu hỏi", leak_q, "lỗi nặng; nên bằng 0"),
    ]
    body = "".join(
        "<tr>"
        f"<td>{_esc(label)}</td>"
        f'<td class="num">{count}</td>'
        f'<td class="num">{_pct(count / total)}</td>'
        f"<td>{_esc(note)}</td>"
        "</tr>"
        for label, count, note in checks
    )
    table = (
        '<div class="table-scroll"><table class="rates">'
        "<thead><tr><th>check</th><th>n</th><th>share</th><th>đọc là</th></tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )
    return _panel(
        "Dataset health",
        table,
        note="Các con số này giúp phân biệt lỗi dữ liệu với lỗi model trước khi kết luận.",
        span=True,
    )


def _referent_kinds(rows: list[dict[str, Any]]) -> str:
    counts = Counter(
        str(ref.get("kind") or "?")
        for row in rows
        for ref in (row.get("referents") or [])
    )
    if not counts:
        return ""
    return _panel(
        "Referent kinds",
        _bar_rows(counts.most_common(), colour="#8b5cf6"),
        note="Một câu có thể có nhiều referent: anchor, container, candidate, reference.",
    )


def _print_summary(rows: list[dict[str, Any]], metrics: dict[str, Any] | None = None) -> str:
    """A compact cover page; only shown by the print stylesheet."""
    total = len(rows)
    kinds = _ordered_types(rows)
    tree = sum(1 for row in rows if _requires_tree(row))
    preds = sum(1 for row in rows if _row_prediction(row))
    sites = len({_website(row) for row in rows})
    leak_q = sum(1 for row in rows if _meta(row).get("answer_in_question"))
    model = ""
    if metrics and metrics.get("settings"):
        model = str(metrics["settings"].get("model") or "")
    model_line = f" · model: <b>{_esc(model)}</b>" if model else ""
    return f"""
<section class="print-only print-summary">
  <p class="eyebrow">TreeVQG-Bench · report snapshot</p>
  <h2>{total} câu hỏi · {len(kinds)} type · {sites} website</h2>
  <p class="lead">
    {_pct(tree / total) if total else "—"} câu tree-dependent · 
    {_pct(preds / total) if total else "—"} câu có prediction · 
    {leak_q} câu có đáp án nằm trong câu hỏi{model_line}.
  </p>
  <ul class="print-notes">
    <li><b>Ảnh mặc định là crop</b> quanh referent; tab <b>Full</b> chỉ dùng khi cần xem toàn trang.
      Bản in chỉ in ảnh crop.</li>
    <li>Mỗi type bắt đầu ở một trang mới; bảng tổng hợp và dataset health nằm ở phần Tổng quan.</li>
    <li>Đọc theo thứ tự: Tổng quan → theo type → từng card (Task, Q, Model, A).</li>
  </ul>
</section>"""


# --------------------------------------------------------------------------- #
# Image crops
# --------------------------------------------------------------------------- #
def _boxes(row: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
    """Referent bboxes in *image* pixel space (DOM boxes use ``source_size``)."""
    source = row.get("source_size") or [width, height]
    try:
        source_w, source_h = float(source[0]), float(source[1])
    except (TypeError, ValueError, IndexError):
        source_w, source_h = float(width), float(height)
    if source_w <= 0 or source_h <= 0:
        source_w, source_h = float(width), float(height)
    scale_x, scale_y = width / source_w, height / source_h

    out: list[dict[str, Any]] = []
    for referent in row.get("referents") or []:
        bbox = referent.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        try:
            x, y, w, h = (float(value) for value in bbox)
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        out.append({**referent, "px": [x * scale_x, y * scale_y, w * scale_x, h * scale_y]})
    return out


def _crop_box(boxes: list[dict[str, Any]], width: int, height: int) -> tuple[int, int, int, int]:
    if not boxes:
        return 0, 0, width, min(height, _MIN_HEIGHT)
    left = min(box["px"][0] for box in boxes)
    top = min(box["px"][1] for box in boxes)
    right = max(box["px"][0] + box["px"][2] for box in boxes)
    bottom = max(box["px"][1] + box["px"][3] for box in boxes)

    left, top = left - _PAD, top - _PAD
    right, bottom = right + _PAD, bottom + _PAD

    # Grow to a readable minimum, keeping the referents centred.
    cx, cy = (left + right) / 2, (top + bottom) / 2
    box_w = max(right - left, _MIN_WIDTH)
    box_h = max(bottom - top, _MIN_HEIGHT)
    left, top = cx - box_w / 2, cy - box_h / 2

    left = max(0, int(left))
    top = max(0, int(top))
    right = min(width, int(left + box_w))
    bottom = min(height, int(top + box_h))
    # Re-expand after clamping so the kept region is never smaller than the minimum.
    left = max(0, right - int(box_w))
    top = max(0, bottom - int(box_h))
    return left, top, max(1, right - left), max(1, bottom - top)


def _draw_boxes(
    image: Any,
    boxes: list[dict[str, Any]],
    *,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> Any:
    from PIL import ImageDraw, ImageFont

    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    # Containers first, the anchor last, so the most important box stays visible.
    order = {"container": 0, "candidate": 1, "reference": 2, "anchor": 3}
    for box in sorted(boxes, key=lambda item: order.get(str(item.get("kind")), -1)):
        colour, _, name = _KIND_STYLE.get(
            str(box.get("kind")), ("#64748b", "solid", str(box.get("kind")))
        )
        x, y, w, h = box["px"]
        x0, y0 = x - offset_x, y - offset_y
        x1, y1 = x0 + w, y0 + h
        draw.rectangle([x0, y0, x1, y1], outline=colour, width=3)
        text = f'{name}: {str(box.get("label") or box.get("role") or "")[:38]}'
        text_w = draw.textlength(text, font=font)
        label_top = max(0, y0 - 16)
        draw.rectangle([x0, label_top, x0 + text_w + 6, label_top + 16], fill=colour)
        draw.text((x0 + 3, label_top + 2), text, fill="#ffffff", font=font)
    return canvas


def _render_images(
    row: dict[str, Any], image_path: Path, crop_path: Path, full_path: Path
) -> list[dict[str, Any]] | None:
    from PIL import Image

    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            width, height = image.size
            boxes = _boxes(row, width, height)
            left, top, box_w, box_h = _crop_box(boxes, width, height)
            cropped = image.crop((left, top, left + box_w, top + box_h))
            _draw_boxes(cropped, boxes, offset_x=left, offset_y=top).save(
                crop_path, format="JPEG", quality=85, optimize=True
            )
            _draw_boxes(image, boxes).save(
                full_path, format="JPEG", quality=85, optimize=True
            )
    except (OSError, ValueError):
        return None
    return boxes


# --------------------------------------------------------------------------- #
# Card pieces
# --------------------------------------------------------------------------- #
def _chips(row: dict[str, Any]) -> str:
    meta = _meta(row)
    kind = _row_type(row)
    chips = [
        f'<span class="chip type" style="background:{_type_color(kind)}">'
        f"{_esc(kind)}</span>",
        f'<span class="chip">{_esc(_website(row))}</span>',
    ]
    if meta.get("answer_source"):
        chips.append(f'<span class="chip">{_esc(meta["answer_source"])}</span>')
    if _requires_tree(row):
        chips.append('<span class="chip tree">tree-dependent</span>')
    if meta.get("answer_in_input"):
        chips.append('<span class="chip leak">answer copyable from question+task</span>')
    if meta.get("answer_in_question"):
        chips.append('<span class="chip leak">answer inside question</span>')
    if meta.get("polarity"):
        chips.append(f'<span class="chip">polarity: {_esc(meta["polarity"])}</span>')
    if meta.get("consequence_class"):
        chips.append(f'<span class="chip">class: {_esc(meta["consequence_class"])}</span>')
    if meta.get("n_candidates"):
        chips.append(f'<span class="chip">distractors: {int(meta["n_candidates"])}</span>')
    if row.get("model"):
        chips.append(f'<span class="chip model-chip">{_esc(row["model"])}</span>')
    return "".join(chips)


def _ref_legend(row: dict[str, Any]) -> str:
    """A per-card legend so the drawn boxes are readable without opening details."""
    parts: list[str] = []
    for ref in row.get("referents") or []:
        kind = str(ref.get("kind"))
        colour, style, name = _KIND_STYLE.get(kind, ("#64748b", "solid", kind))
        role = str(ref.get("role") or "")
        label = str(ref.get("label") or "")
        text = name + (f" · {role}" if role else "") + (f' · "{label}"' if label else "")
        parts.append(
            f'<span class="ref"><i style="border-color:{colour};border-style:{style}"></i>'
            f"{_esc(text)}</span>"
        )
    return f'<div class="refs">{"".join(parts)}</div>' if parts else ""


def _prediction_block(prediction: str, gold_answer: str) -> str:
    if not prediction:
        return ""
    has_qmark = "?" in prediction
    ans_low = gold_answer.strip().lower()
    leaked = bool(ans_low and len(ans_low) >= 2 and ans_low in prediction.lower())
    badges = [
        f'<span class="mini-badge {"ok" if has_qmark else "bad"}">'
        f'{"asks ?" if has_qmark else "no ?"}</span>'
    ]
    if leaked:
        badges.append('<span class="mini-badge bad">leak answer</span>')
    return (
        '<div class="pred">'
        f'<span class="lbl">Model</span>'
        f'<span class="p-text">{_esc(prediction)}</span>'
        f'<span class="pred-meta">{"".join(badges)}'
        '<button class="copy" type="button" data-copy="pred" title="copy prediction">copy</button>'
        "</span></div>"
    )


def _card(
    row: dict[str, Any],
    crop_rel: str,
    full_rel: str,
    index: int,
    *,
    default_full: bool = False,
) -> str:
    kind = _row_type(row)
    question = _row_question(row)
    answer = _row_answer(row)
    prediction = _row_prediction(row)
    task = _row_task(row)
    search = " ".join([kind, _website(row), question, answer, prediction, task]).lower()

    referents = "".join(
        f"<tr><td>{_esc(ref.get('kind'))}</td>"
        f"<td>{_esc(ref.get('role'))}</td>"
        f"<td>{_esc(ref.get('label') or '')}</td>"
        f"<td>{_esc(ref.get('depth'))}</td></tr>"
        for ref in (row.get("referents") or [])
    )
    table_head = (
        "<thead><tr><th>kind</th><th>role</th><th>label</th><th>depth</th></tr></thead>"
    )
    ref_table = (
        f'<table class="refs">{table_head}<tbody>{referents}</tbody></table>'
        if referents
        else ""
    )
    condition_text = str(row.get("condition") or row.get("input") or "")
    if crop_rel and full_rel:
        initial = full_rel if default_full else crop_rel
        shot_html = (
            f'<div class="shot" data-zoom="1" data-crop="{_esc(crop_rel)}" '
            f'data-full="{_esc(full_rel)}">'
            f'<div class="shot-tabs">'
            f'<button type="button" class="shot-tab{" is-active" if not default_full else ""}" '
            f'data-which="crop" title="Ảnh cắt sát quanh referent (mặc định)">Crop</button>'
            f'<button type="button" class="shot-tab{" is-active" if default_full else ""}" '
            f'data-which="full" title="Xem toàn bộ trang">Full</button>'
            f"</div>"
            f'<img src="{_esc(initial)}" alt="screenshot with referents drawn" loading="lazy">'
            f'<span class="zoom-hint">Click để phóng to</span>'
            f"</div>"
        )
    else:
        shot_html = (
            '<div class="shot shot-empty">'
            "<span>Không có ảnh (text-only / missing image)</span></div>"
        )
    task_html = f'<p class="task"><b>Task</b> {_esc(task)}</p>' if task else ""
    answer_html = f'<p class="a"><b>A</b> {_esc(answer)}</p>' if answer else ""
    details_html = (
        f"<details><summary>Chi tiết &amp; condition</summary>{ref_table}"
        f"<pre>{_esc(condition_text)}</pre></details>"
        if (ref_table or condition_text)
        else ""
    )
    return f"""
<article class="card" id="row-{index}" data-type="{_esc(kind)}"
         data-website="{_esc(_website(row))}"
         data-tree="{'1' if _requires_tree(row) else '0'}"
         data-leak="{'1' if _is_leaky(row) else '0'}"
         data-pred="{'1' if prediction else '0'}"
         data-search="{_esc(search)}">
  <header>
    <span class="num">#{index:03d}</span>
    <div class="chips">{_chips(row)}</div>
    <span class="id">{_esc(row.get("id"))}</span>
  </header>
  {shot_html}
  {_ref_legend(row)}
  <div class="qa">
    {task_html}
    <p class="q"><b>Q</b> <span class="q-text">{_esc(question)}</span>
      <button class="copy" type="button" data-copy="gold" title="copy question">copy</button></p>
    {_prediction_block(prediction, answer)}
    {answer_html}
  </div>
  {details_html}
</article>"""


# --------------------------------------------------------------------------- #
# Overview dashboard
# --------------------------------------------------------------------------- #
def _kpi(value: str, label: str, hint: str = "") -> str:
    hint_html = f'<span class="hint">{_esc(hint)}</span>' if hint else ""
    return (
        f'<div class="kpi"><span class="value">{_esc(value)}</span>'
        f'<span class="label">{_esc(label)}</span>{hint_html}</div>'
    )


def _kpis(rows: list[dict[str, Any]], *, metrics: dict[str, Any] | None = None) -> str:
    total = len(rows)
    tree = sum(1 for row in rows if _requires_tree(row))
    leaky = sum(1 for row in rows if _is_leaky(row))
    preds = sum(1 for row in rows if _row_prediction(row))
    sites = {_website(row) for row in rows}
    avg_words = (
        sum(len(_row_question(row).split()) for row in rows) / total if total else 0.0
    )
    refs = sum(len(row.get("referents") or []) for row in rows)
    images = sum(
        1
        for row in rows
        if row.get("image") and Path(str(row["image"])).is_file()
    )
    tiles = [
        _kpi(f"{total}", "câu hỏi trong gallery", "mẫu đang xem, không phải toàn bộ split"),
        _kpi(f"{len(_ordered_types(rows))}", "nhóm / type"),
        _kpi(f"{_pct(tree / total) if total else '–'}", "tree-dependent", f"{tree} câu"),
        _kpi(f"{_pct(leaky / total) if total else '–'}", "có leak", f"{leaky} câu"),
        _kpi(f"{len(sites)}", "website", f"TB {avg_words:.1f} từ/câu"),
        _kpi(f"{images}/{total}", "có ảnh", "raw screenshot để review"),
        _kpi(f"{refs / total:.1f}" if total else "–", "referent/câu", f"{refs} box"),
    ]
    if preds:
        tiles.append(_kpi(f"{preds}/{total}", "có prediction", "từ model"))
    if metrics and metrics.get("totals"):
        tot = metrics["totals"]
        tiles.append(
            _kpi(
                f"{tot.get('shape_ok_rate', 0):.0%}",
                "model shape OK",
                f"asks {tot.get('asks_rate', 0):.0%} · leak {tot.get('answer_leak', 0):.0%}",
            )
        )
    return f'<div class="kpis">{"".join(tiles)}</div>'


def _bar_rows(
    items: list[tuple[str, int]],
    *,
    colour: str | Callable[[str], str] = "#2563eb",
    tags: dict[str, str] | None = None,
) -> str:
    top = max((count for _, count in items), default=0) or 1
    tags = tags or {}
    rows = []
    for label, count in items:
        fill = colour(label) if callable(colour) else colour
        tag = tags.get(label)
        tag_html = f'<em class="tag {_esc(tag)}">{_esc(tag)}</em>' if tag else ""
        rows.append(
            '<div class="bar-row">'
            f'<span class="bar-label">{_esc(label)}{tag_html}</span>'
            '<span class="bar-track">'
            f'<span class="bar-fill" '
            f'style="width:{100 * count / top:.1f}%;background:{fill}"></span>'
            "</span>"
            f'<span class="bar-value">{count}</span>'
            "</div>"
        )
    return f'<div class="bars">{"".join(rows)}</div>'


def _rate_bar(value: float, *, colour: str) -> str:
    return (
        '<span class="rate">'
        '<span class="rate-track">'
        f'<span class="rate-fill" style="width:{value * 100:.1f}%;background:{colour}"></span>'
        "</span>"
        f'<span class="rate-value">{_pct(value)}</span>'
        "</span>"
    )


def _panel(title: str, body: str, *, note: str = "", span: bool = False) -> str:
    note_html = f'<p class="note">{_esc(note)}</p>' if note else ""
    return (
        f'<section class="panel{" span-2" if span else ""}">'
        f"<h3>{_esc(title)}</h3>{note_html}{body}</section>"
    )


def _leak_table(rows: list[dict[str, Any]], kinds: list[str]) -> str:
    head = (
        "<thead><tr><th>type</th><th>trong input</th><th>trong condition</th>"
        "<th>trong câu hỏi</th></tr></thead>"
    )
    body = []
    for kind in kinds:
        group = [row for row in rows if _row_type(row) == kind]
        colour = _type_color(kind)
        body.append(
            "<tr>"
            f'<td><span class="dot" style="background:{colour}"></span>{_esc(kind)}</td>'
            f"<td>{_rate_bar(_rate(group, 'answer_in_input'), colour='#dc2626')}</td>"
            f"<td>{_rate_bar(_rate(group, 'answer_in_condition'), colour='#94a3b8')}</td>"
            f"<td>{_rate_bar(_rate(group, 'answer_in_question'), colour='#b91c1c')}</td>"
            "</tr>"
        )
    return f'<table class="rates">{head}<tbody>{"".join(body)}</tbody></table>'


def _yield_panel(rows: list[dict[str, Any]], stats: dict[str, Any]) -> str:
    selection = stats.get("selection") or {}
    kinds = [kind for kind in _ordered_types(rows) if kind in selection]
    if not kinds:
        return ""
    def _share(kind: str) -> float:
        entry = selection[kind]
        return float(entry.get("selected") or 0) / max(1, int(entry.get("available") or 0))

    top = max((_share(kind) for kind in kinds), default=0) or 1
    body = []
    available_total = selected_total = 0
    for kind in kinds:
        entry = selection[kind]
        available = int(entry.get("available") or 0)
        selected = int(entry.get("selected") or 0)
        available_total += available
        selected_total += selected
        share = _share(kind)
        body.append(
            "<tr>"
            f'<td><span class="dot" style="background:{_type_color(kind)}"></span>{_esc(kind)}</td>'
            f'<td class="num">{available}</td>'
            f'<td class="num">{selected}</td>'
            '<td><span class="rate">'
            '<span class="rate-track">'
            f'<span class="rate-fill" style="width:{100 * share / top:.1f}%;'
            f'background:{_type_color(kind)}"></span>'
            "</span>"
            f'<span class="rate-value">{_pct(share)}</span>'
            "</span></td>"
            "</tr>"
        )
    skipped = sum(int(value) for value in (stats.get("skipped") or {}).values())
    note = (
        f"stats.json của lần build gốc: {available_total} ứng viên → "
        f"{selected_total} câu được chọn; {skipped} lượt bị loại. "
        "Tỉ lệ thấp nghĩa là type đó hiếm trong dữ liệu, không phải câu hỏi kém."
    )
    table = (
        '<table class="rates"><thead><tr><th>type</th><th>ứng viên</th><th>đã chọn</th>'
        f"<th>tỉ lệ chọn</th></tr></thead><tbody>{''.join(body)}</tbody></table>"
    )
    return _panel("Hiệu suất chọn câu hỏi", table, note=note, span=True)


def _reading_guide() -> str:
    legend = "".join(
        f'<span class="ref"><i style="border-color:{colour};border-style:{style}"></i>{name}</span>'
        for colour, style, name in _KIND_STYLE.values()
    )
    return (
        f'<div class="refs">{legend}</div>'
        '<ul class="guide">'
        "<li><b>tree-dependent</b> — đáp án là một referent cấu trúc (section / container / "
        "hậu quả), không phải chuỗi chữ nằm sẵn trên màn hình.</li>"
        "<li><b>leak: in input</b> — đáp án xuất hiện trong <code>Task + Question</code> mà người "
        "trả lời nhìn thấy. Cao ở <code>target_label</code> là dự kiến; thấp ở các type tree là "
        "điều kiện để type đó có nghĩa.</li>"
        "<li><b>leak: in question</b> — câu hỏi tự chứa đáp án; phải bằng 0 với mọi type.</li>"
        "<li>Ảnh mặc định là <b>crop</b> quanh referent. Bấm tab <b>Full</b> trên từng ảnh "
        "khi cần xem toàn trang; bản in chỉ in ảnh crop.</li>"
        "<li>Toolbar phía trên lọc theo type / website / tree / leak và tìm trong câu hỏi, "
        "task, đáp án. Nút <b>In / PDF</b> xuất report; mỗi type bắt đầu ở trang mới.</li>"
        "</ul>"
    )


def _svg_donut(
    slices: list[tuple[str, int, str]], *, center_value: str, center_label: str
) -> str:
    """Self-contained SVG donut chart using stroke-dasharray."""
    total = sum(count for _, count, _ in slices)
    if total <= 0:
        return '<p class="note">Không có dữ liệu.</p>'
    radius = 44.0
    circumference = 2 * 3.141592653589793 * radius
    offset = 0.0
    circles: list[str] = []
    legend: list[str] = []
    for label, count, colour in slices:
        if count <= 0:
            continue
        frac = count / total
        dash = frac * circumference
        circles.append(
            f'<circle cx="60" cy="60" r="{radius}" fill="none" stroke="{colour}" '
            f'stroke-width="18" stroke-dasharray="{dash:.2f} {circumference:.2f}" '
            f'stroke-dashoffset="{-offset:.2f}" transform="rotate(-90 60 60)"/>'
        )
        offset += dash
        legend.append(
            f'<div class="donut-item"><span class="dot" style="background:{colour}"></span>'
            f'<span class="donut-lbl">{_esc(label)}</span>'
            f'<span class="donut-val">{count} ({_pct(frac)})</span></div>'
        )
    svg = (
        '<svg class="donut-svg" viewBox="0 0 120 120" width="132" height="132" aria-hidden="true">'
        '<circle cx="60" cy="60" r="44" fill="none" stroke="var(--track, #eef2f7)" '
        'stroke-width="18"/>'
        + "".join(circles)
        + f'<text x="60" y="57" text-anchor="middle" class="donut-num">{_esc(center_value)}</text>'
        + f'<text x="60" y="72" text-anchor="middle" class="donut-sub">{_esc(center_label)}</text>'
        + "</svg>"
    )
    return f'<div class="donut-wrap">{svg}<div class="donut-legend">{"".join(legend)}</div></div>'


def _svg_histogram(
    values: list[int], *, bins: int = 8, colour: str = "#2563eb", unit: str = "từ"
) -> str:
    if not values:
        return '<p class="note">Không có dữ liệu.</p>'
    lo, hi = min(values), max(values)
    span = max(1, hi - lo + 1)
    step = max(1, (span + bins - 1) // bins)
    buckets: list[tuple[str, int]] = []
    cur = lo
    while cur <= hi:
        end = cur + step - 1
        cnt = sum(1 for v in values if cur <= v <= end)
        lbl = f"{cur}" if step == 1 else f"{cur}–{end}"
        buckets.append((lbl, cnt))
        cur += step
    top = max((c for _, c in buckets), default=1) or 1
    w, h, pad_b = 320, 120, 24
    bar_w = (w - 16) / max(1, len(buckets))
    rects: list[str] = []
    for i, (lbl, cnt) in enumerate(buckets):
        bh = (cnt / top) * (h - pad_b - 18)
        x = 8 + i * bar_w
        y = h - pad_b - bh
        bw = max(4.0, bar_w - 6)
        rects.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="3" fill="{colour}" opacity="0.88">'
            f"<title>{_esc(lbl)} {unit}: {cnt}</title></rect>"
            f'<text x="{x + bw / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle" '
            f'class="hist-val">{cnt or ""}</text>'
            f'<text x="{x + bw / 2:.1f}" y="{h - 6}" text-anchor="middle" '
            f'class="hist-lbl">{_esc(lbl)}</text>'
        )
    avg = sum(values) / len(values)
    svg = (
        f'<svg class="hist-svg" viewBox="0 0 {w} {h}" width="100%" height="{h}">'
        + "".join(rects)
        + "</svg>"
    )
    return f'{svg}<p class="note">TB: {avg:.1f} {unit} · min {lo} · max {hi}</p>'


def _matrix_heatmap(rows: list[dict[str, Any]], kinds: list[str]) -> str:
    """Matrix of Type × Top Websites (or Answer Source when single website)."""
    sites = [name for name, _ in Counter(_website(row) for row in rows).most_common(8)]
    if len(sites) <= 1:
        def _source_col(r: dict[str, Any]) -> str:
            return str(_meta(r).get("answer_source") or "?")

        col_fn: Callable[[dict[str, Any]], str] = _source_col
        cols = [name for name, _ in Counter(col_fn(r) for r in rows).most_common(8)]
        label = "Type × Nguồn đáp án"
    else:
        col_fn = _website
        cols = sites
        label = "Type × Website (top 8)"
    if not cols or not kinds:
        return ""
    counts: dict[tuple[str, str], int] = Counter((_row_type(r), col_fn(r)) for r in rows)
    peak = max(counts.values(), default=1) or 1
    head = (
        "<thead><tr><th>type</th>"
        + "".join(f"<th>{_esc(c)}</th>" for c in cols)
        + "</tr></thead>"
    )
    body: list[str] = []
    for kind in kinds:
        cells = []
        for col in cols:
            val = counts.get((kind, col), 0)
            alpha = 0.08 + 0.72 * (val / peak) if val else 0.0
            bg = f"rgba(37, 99, 235, {alpha:.2f})" if val else "transparent"
            fg = "#fff" if val / peak > 0.55 else "inherit"
            cells.append(
                f'<td class="hm-cell" style="background:{bg};color:{fg}">{val or "·"}</td>'
            )
        body.append(
            f'<tr><td><span class="dot" style="background:{_type_color(kind)}"></span>'
            f'{_esc(kind)}</td>{"".join(cells)}</tr>'
        )
    table_html = (
        f'<div class="table-scroll"><table class="rates hm">{head}'
        f'<tbody>{"".join(body)}</tbody></table></div>'
    )
    return _panel(label, table_html, span=True)


def _model_eval_panel(metrics: dict[str, Any]) -> str:
    by_type = metrics.get("by_type") or {}
    if not by_type:
        return ""
    settings = metrics.get("settings") or {}
    model_name = settings.get("model") or "model"
    with_img = "có ảnh" if settings.get("with_image") else "text-only"
    head = (
        "<thead><tr><th>type</th><th>n</th><th>asks</th><th>shape</th>"
        "<th>referent</th><th>leak</th><th>F1</th><th>ROUGE-L</th></tr></thead>"
    )
    body: list[str] = []
    for kind, block in by_type.items():
        cov = float(block.get("referent_coverage") or 0)
        ref = f"{cov:.2f}" if cov > 0 else "n/a"
        body.append(
            "<tr>"
            f'<td><span class="dot" style="background:{_type_color(kind)}"></span>{_esc(kind)}</td>'
            f'<td class="num">{int(block.get("n") or 0)}</td>'
            f"<td>{_rate_bar(float(block.get('asks_rate') or 0), colour='#0ea5e9')}</td>"
            f"<td>{_rate_bar(float(block.get('shape_ok_rate') or 0), colour='#16a34a')}</td>"
            f'<td class="num">{ref}</td>'
            f"<td>{_rate_bar(float(block.get('answer_leak') or 0), colour='#dc2626')}</td>"
            f'<td class="num">{float(block.get("token_f1") or 0):.2f}</td>'
            f'<td class="num">{float(block.get("rouge_l") or 0):.2f}</td>'
            "</tr>"
        )
    warnings = metrics.get("warnings") or []
    warn_html = (
        '<ul class="warn-list">' + "".join(f"<li>{_esc(w)}</li>" for w in warnings) + "</ul>"
        if warnings
        else ""
    )
    table = (
        f'<div class="table-scroll"><table class="rates">{head}'
        f'<tbody>{"".join(body)}</tbody></table></div>'
    )
    return _panel(
        f"Đánh giá model: {model_name} ({with_img})",
        table + warn_html,
        note=(
            "Đọc từ metrics.json. Mục tiêu: asks ≥ 0.90, shape ≥ 0.60, "
            "referent ≥ 0.30, leak càng thấp càng tốt."
        ),
        span=True,
    )


def _overview(
    rows: list[dict[str, Any]],
    stats: dict[str, Any] | None,
    metrics: dict[str, Any] | None = None,
) -> str:
    kinds = _ordered_types(rows)
    counts = Counter(_row_type(row) for row in rows)
    sources = Counter(str(_meta(row).get("answer_source") or "?") for row in rows)
    sites = Counter(_website(row) for row in rows)
    top_sites = sites.most_common(12)
    rest = sum(count for _, count in sites.most_common()[12:])
    if rest:
        top_sites.append(("khác", rest))

    type_tags = {
        kind: ("tree" if (kind in REQUIRES_TREE or kind in {"L2", "L3"}) else "legacy")
        for kind in kinds
    }
    tree_n = sum(1 for r in rows if _requires_tree(r))
    non_tree_n = len(rows) - tree_n
    q_lengths = [len(_row_question(r).split()) for r in rows if _row_question(r)]
    depths = [
        int(ref["depth"])
        for r in rows
        for ref in (r.get("referents") or [])
        if ref.get("depth") is not None
    ]

    panels = [
        _type_summary_table(rows),
        _panel(
            "Số câu hỏi theo type",
            _bar_rows(
                [(kind, counts[kind]) for kind in kinds],
                colour=_type_color,
                tags=type_tags,
            ),
        ),
        _panel(
            "Tỉ lệ Tree-dependent (Donut)",
            _svg_donut(
                [
                    ("Tree-dependent", tree_n, "#16a34a"),
                    ("Non-tree / Legacy", non_tree_n, "#94a3b8"),
                ],
                center_value=_pct(tree_n / len(rows)) if rows else "–",
                center_label="tree",
            ),
        ),
        _panel(
            "Phân bố độ dài câu hỏi",
            _svg_histogram(q_lengths, bins=8, colour="#2563eb", unit="từ"),
        ),
        _panel(
            "Nguồn đáp án & Website (top 12)",
            _bar_rows(list(sources.most_common()), colour="#0ea5e9")
            + "<h4>Website (top 12)</h4>"
            + _bar_rows(top_sites, colour="#8b5cf6"),
        ),
        _referent_kinds(rows),
    ]
    if depths:
        panels.append(
            _panel(
                "Độ sâu referent trong cây DOM",
                _svg_histogram(depths, bins=8, colour="#7c3aed", unit="depth"),
            )
        )
    panels.append(
        _panel(
            "Leak theo type",
            _leak_table(rows, kinds),
            note="Trong gallery này. Cột condition là cây UI đưa cho generator, "
            "nên cao là bình thường; cột input/câu hỏi mới là vấn đề.",
            span=True,
        )
    )
    hm = _matrix_heatmap(rows, kinds)
    if hm:
        panels.append(hm)
    if metrics:
        eval_panel = _model_eval_panel(metrics)
        if eval_panel:
            panels.append(eval_panel)
    if stats:
        yield_panel = _yield_panel(rows, stats)
        if yield_panel:
            panels.append(yield_panel)
    health = _dataset_health(rows)
    if health:
        panels.append(health)
    panels.append(_panel("Cách đọc", _reading_guide(), span=True))

    return f"""
<section class="overview" id="overview">
  <div class="overview-head">
    <div>
      <h2>Tổng quan</h2>
      <p class="note">{len(rows)} câu hỏi · {len(kinds)} nhóm/type · {len(sites)} website.
      Các panel dưới đây đọc từ đúng những row có trong gallery; riêng hiệu suất chọn
      đọc từ <code>stats.json</code> và điểm model đọc từ <code>metrics.json</code> (nếu có).</p>
    </div>
  </div>
  {_kpis(rows, metrics=metrics)}
  <div class="panels">{''.join(panels)}</div>
</section>"""


# --------------------------------------------------------------------------- #
# Sections + toolbar
# --------------------------------------------------------------------------- #
def _type_section(kind: str, group: list[dict[str, Any]], cards: list[str]) -> str:
    sites = {_website(row) for row in group}
    sources = Counter(str(_meta(row).get("answer_source") or "?") for row in group)
    leak_in = _rate(group, "answer_in_input")
    leak_q = _rate(group, "answer_in_question")
    tree = any(_requires_tree(row) for row in group)
    badges = [
        f'<span class="tag {"tree" if tree else "legacy"}">'
        f'{"tree-dependent" if tree else "non-tree / L1"}</span>',
        f'<span class="tag">answer: {_esc(", ".join(sources))}</span>',
        f'<span class="tag">{len(sites)} website</span>',
        f'<span class="tag {"warn" if leak_in else ""}">leak input {_pct(leak_in)}</span>',
        f'<span class="tag {"warn" if leak_q else ""}">leak question {_pct(leak_q)}</span>',
    ]
    return f"""
<section class="type-section" id="type-{_esc(kind)}" data-type="{_esc(kind)}">
  <header>
    <div class="type-title">
      <h2><span class="dot" style="background:{_type_color(kind)}"></span>{_esc(kind)}
        <span class="count"><span class="shown">{len(group)}</span>/{len(group)}</span></h2>
      <p class="desc">{_esc(TYPE_DESCRIPTIONS.get(kind, ""))}</p>
    </div>
    <div class="badges">{''.join(badges)}</div>
  </header>
  <div class="grid">{''.join(cards)}</div>
</section>"""


def _toolbar(rows: list[dict[str, Any]], kinds: list[str]) -> str:
    counts = Counter(_row_type(row) for row in rows)
    has_preds = any(_row_prediction(row) for row in rows)
    chips = [
        f'<button class="type-chip is-active" type="button" data-type="all" '
        f'style="--c:#0f172a">Tất cả <b>{len(rows)}</b></button>'
    ]
    chips += [
        f'<button class="type-chip" type="button" data-type="{_esc(kind)}" '
        f'style="--c:{_type_color(kind)}">{_esc(kind)} <b>{counts[kind]}</b></button>'
        for kind in kinds
    ]
    sites = sorted({_website(row) for row in rows}, key=lambda name: (name == "?", name.lower()))
    options = "".join(f'<option value="{_esc(name)}">{_esc(name)}</option>' for name in sites)
    pred_toggle = (
        '<label class="toggle"><input type="checkbox" id="pred-only"> có prediction</label>'
        if has_preds
        else ""
    )
    return f"""
<nav class="toolbar">
  <div class="toolbar-row type-filter">
    {''.join(chips)}
    <div class="view-modes" role="group" aria-label="Chế độ xem">
      <button class="mode-btn is-active" type="button" data-mode="grid">Grid</button>
      <button class="mode-btn" type="button" data-mode="compact">Compact</button>
      <button class="mode-btn" type="button" data-mode="list">Text-only</button>
      <button class="mode-btn" id="all-crop" type="button" title="Ảnh cắt">Tất cả Crop</button>
      <button class="mode-btn" id="all-full" type="button" title="Ảnh gốc">Tất cả Full</button>
      <button class="mode-btn" id="print-pdf" type="button" title="Lưu PDF">In / PDF</button>
      <button class="mode-btn" id="theme-toggle" type="button" title="Sáng / Tối">☀/🌙</button>
    </div>
  </div>
  <div class="toolbar-row controls">
    <input id="search" type="search" placeholder="Tìm trong câu hỏi / prediction / task / đáp án…">
    <select id="website"><option value="">Mọi website</option>{options}</select>
    <label class="toggle"><input type="checkbox" id="tree-only"> chỉ tree</label>
    <label class="toggle"><input type="checkbox" id="leak-only"> có leak</label>
    {pred_toggle}
    <button id="reset" class="reset" type="button">Reset</button>
    <span id="visible" class="visible">{len(rows)} / {len(rows)} câu</span>
  </div>
</nav>"""


# --------------------------------------------------------------------------- #
# Summary markdown
# --------------------------------------------------------------------------- #
def render_summary(
    rows: list[dict[str, Any]], out_dir: Path, *, examples_path: Path
) -> Path:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[_row_type(row)].append(row)

    def _fmt_rate(group: list[dict[str, Any]], key: str) -> str:
        if not group:
            return "–"
        return f"{_rate(group, key):.2f}"

    def _sources(group: list[dict[str, Any]]) -> str:
        counts = Counter(str(_meta(row).get("answer_source") or "?") for row in group)
        return ", ".join(f"{name} ({count})" for name, count in counts.most_common())

    tree_count = sum(1 for row in rows if _requires_tree(row))
    tree_share = _pct(tree_count / len(rows)) if rows else "–"
    websites = len({_website(row) for row in rows})
    avg_words = (
        sum(len(_row_question(row).split()) for row in rows) / len(rows)
        if rows
        else 0.0
    )
    refs = sum(len(row.get("referents") or []) for row in rows)
    images = sum(
        1
        for row in rows
        if row.get("image") and Path(str(row["image"])).is_file()
    )
    preds = sum(1 for row in rows if _row_prediction(row))
    lines = [
        "# TreeVQG-Bench v1 — demo summary",
        "",
        f"- Source: `{examples_path}`",
        f"- Rows shown: **{len(rows)}**",
        f"- Types: **{len(by_type)}** · websites: **{websites}** · "
        f"tree-dependent: **{tree_share}**",
        f"- Câu hỏi: **{avg_words:.1f} từ/câu** · referent: **{refs / len(rows):.1f}/câu**"
        if rows
        else "- Câu hỏi: **0**",
        f"- Ảnh có sẵn: **{images}/{len(rows)}** · prediction: **{preds}/{len(rows)}**",
        "",
        "| type | n | tree | website | từ/câu | ref/câu | answer source | "
        "leak: in input | leak: in question | prediction |",
        "| --- | ---: | :---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for kind, group in by_type.items():
        tree_flag = any(_requires_tree(r) for r in group)
        n = len(group)
        words = sum(len(_row_question(r).split()) for r in group) / n if n else 0.0
        group_refs = sum(len(r.get("referents") or []) for r in group)
        group_preds = sum(1 for r in group if _row_prediction(r))
        group_sites = len({_website(r) for r in group})
        lines.append(
            f"| `{kind}` | {n} | {'yes' if tree_flag else 'no'} | {group_sites} | "
            f"{words:.1f} | {group_refs / n:.1f} | {_sources(group)} | "
            f"{_fmt_rate(group, 'answer_in_input')} | "
            f"{_fmt_rate(group, 'answer_in_question')} | {group_preds}/{n} |"
        )
    lines.append(
        f"| **tổng** | **{len(rows)}** | **{tree_count}/{len(rows)}** | **{websites}** | "
        f"**{avg_words:.1f}** | **{refs / len(rows):.1f}** | {_sources(rows)} | "
        f"**{_fmt_rate(rows, 'answer_in_input')}** | "
        f"**{_fmt_rate(rows, 'answer_in_question')}** | **{preds}/{len(rows)}** |"
    )

    lines += [
        "",
        "## Cách đọc",
        "",
        "- **tree = yes** → đáp án là một *referent cấu trúc* (section / container / hậu quả),",
        "  không phải chuỗi chữ nằm sẵn trên màn hình.",
        "- **leak: in input** → đáp án xuất hiện trong `Task + Question` mà người trả lời "
        "nhìn thấy.",
        "  Cao ở `target_label` là *dự kiến* (câu hỏi kiểu caption); thấp ở các type tree là",
        "  điều kiện để type đó có nghĩa.",
        "- **leak: in question** → câu hỏi tự chứa đáp án; phải bằng 0 với mọi type.",
        "- Mở `gallery.html`: panel **Tổng quan** ở đầu trang tóm tắt toàn bộ mẫu, sau đó mỗi",
        "  type là một section riêng; toolbar dính ở đầu trang để lọc/tìm.",
        "- Ảnh mặc định là **crop** quanh referent; bấm tab **Full** khi cần xem toàn trang.",
        "  Bản in giữ ảnh crop, mỗi type bắt đầu trang mới và có thêm trang tóm tắt.",
        "- Khung đỏ = anchor, xanh lá = container, cam = candidate cùng label,",
        "  xanh dương = reference.",
    ]
    path = out_dir / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Gallery
# --------------------------------------------------------------------------- #
def _pick(group: list[dict[str, Any]], per_type: int) -> list[dict[str, Any]]:
    """Take ``per_type`` rows, but make sure a leaky row is shown when one exists.

    The leak is the point of the `target_label` control: a gallery without it looks as
    if every question were equally hard. ``per_type <= 0`` keeps the whole group.
    """
    if per_type <= 0:
        return list(group)
    chosen: list[dict[str, Any]] = []
    if per_type >= 3:
        leaky = next((row for row in group if _is_leaky(row)), None)
        if leaky is not None:
            chosen.append(leaky)
    seen = {id(row) for row in chosen}
    for row in group:
        if len(chosen) >= per_type:
            break
        if id(row) in seen:
            continue
        chosen.append(row)
    return chosen


def render_gallery(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    title: str,
    examples_path: Path,
    stats: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    crop_to_referents: bool = True,
) -> Path:
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for stale in images_dir.glob("*.jpg"):
        stale.unlink(missing_ok=True)

    cards_by_type: dict[str, list[str]] = defaultdict(list)
    kinds = _ordered_types(rows)
    missing = 0
    index = 0
    for row in rows:
        index += 1
        source_image = Path(str(row.get("image") or ""))
        crop_rel = ""
        full_rel = ""
        if source_image.is_file():
            slug = _slug(str(row.get("id") or index))
            crop_name = f"{index:03d}_{slug}_crop.jpg"
            full_name = f"{index:03d}_{slug}_full.jpg"
            rendered = _render_images(
                row, source_image, images_dir / crop_name, images_dir / full_name
            )
            if rendered is not None:
                crop_rel = f"images/{crop_name}"
                full_rel = f"images/{full_name}"
            else:
                missing += 1
        else:
            missing += 1
        cards_by_type[_row_type(row)].append(
            _card(row, crop_rel, full_rel, index, default_full=not crop_to_referents)
        )

    sections = [
        _type_section(
            kind,
            [row for row in rows if _row_type(row) == kind],
            cards_by_type.get(kind, []),
        )
        for kind in kinds
        if cards_by_type.get(kind)
    ]
    total_cards = sum(len(cards) for cards in cards_by_type.values())
    toolbar = _toolbar(rows, kinds) if total_cards else ""
    overview = _overview(rows, stats, metrics=metrics) if rows else ""
    empty = (
        '<p class="empty">Không có dòng dữ liệu nào trong file đầu vào.</p>'
        if not total_cards
        else ""
    )
    document = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{_CSS}</style></head>
<body>
<header class="page">
  <h1>{html.escape(title)}</h1>
  <p>{total_cards} question(s) sampled from <code>{html.escape(str(examples_path))}</code>.
  Screenshots start as <b>crops around the referents</b>; use the <b>Full</b> tab to open the
  whole page. The question and its gold answer sit below.
  {("Missing / text-only images: " + str(missing) + ". ") if missing else ""}
  Open <code>summary.md</code> for the per-type leakage table. Printing uses crops and
  starts every type on a new page.</p>
</header>
{toolbar}
<main>
{_print_summary(rows, metrics) if rows else ""}
{overview}
{empty}
{''.join(sections)}
</main>
<div id="lightbox" class="lightbox" hidden role="dialog" aria-modal="true">
  <button type="button" class="lb-close" id="lb-close" aria-label="Đóng">✕</button>
  <button type="button" class="lb-nav lb-prev" id="lb-prev" aria-label="Trước">‹</button>
  <figure class="lb-figure">
    <img id="lb-img" src="" alt="">
    <figcaption id="lb-cap"></figcaption>
  </figure>
  <button type="button" class="lb-nav lb-next" id="lb-next" aria-label="Sau">›</button>
</div>
<script>{_JS}</script>
</body></html>"""

    path = out_dir / "gallery.html"
    path.write_text(document, encoding="utf-8")
    return path


_CSS = """
:root {
  color-scheme: light;
  --ink: #0f172a; --muted: #64748b; --line: #e2e8f0; --bg: #f8fafc;
  --card: #ffffff; --track: #eef2f7; --code-bg: #eef2f7;
  --a-bg: #ecfdf5; --a-ink: #065f46;
  --pred-bg: #eff6ff; --pred-border: #3b82f6; --pred-ink: #1e3a8a;
}
body.dark {
  color-scheme: dark;
  --ink: #f1f5f9; --muted: #94a3b8; --line: #334155; --bg: #0b1120;
  --card: #111827; --track: #1e293b; --code-bg: #1e293b;
  --a-bg: #064e3b; --a-ink: #a7f3d0;
  --pred-bg: #172554; --pred-border: #60a5fa; --pred-ink: #bfdbfe;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
.print-only { display: none; }
body { margin: 0; font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
       background: var(--bg); color: var(--ink); transition: background .15s, color .15s; }
code { font-size: .92em; background: var(--code-bg); padding: 1px 4px; border-radius: 4px; }
header.page { padding: 24px 32px 16px; background: linear-gradient(135deg, #0f172a, #1e293b);
              color: #f8fafc; }
header.page h1 { margin: 0 0 6px; font-size: 22px; letter-spacing: -.01em; }
header.page p { margin: 0; color: #cbd5e1; max-width: 110ch; font-size: 14px; }
header.page code { background: #1e293b; color: #e2e8f0; }

/* Sticky filter toolbar -------------------------------------------------- */
.toolbar { position: sticky; top: 0; z-index: 30; background: rgb(30 41 59 / .95);
           backdrop-filter: blur(8px); color: #e2e8f0;
           padding: 8px 32px 10px; display: grid; gap: 8px;
           box-shadow: 0 2px 12px rgb(15 23 42 / .28); }
.toolbar-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.type-chip { font: inherit; font-size: 12px; cursor: pointer; color: #e2e8f0;
             background: #273449; border: 1px solid #475569; border-radius: 999px;
             padding: 3px 10px; white-space: nowrap; transition: background .12s; }
.type-chip b { color: #fff; margin-left: 3px; }
.type-chip:hover { background: #334155; }
.type-chip.is-active { background: var(--c, #0f172a); border-color: var(--c, #0f172a);
                       color: #fff; }
.type-chip.is-active b { color: #fff; }
.view-modes { margin-left: auto; display: inline-flex; gap: 4px; background: #0f172a;
              padding: 2px; border-radius: 8px; border: 1px solid #334155; }
.mode-btn { font: inherit; font-size: 11.5px; cursor: pointer; border: 0; background: transparent;
            color: #94a3b8; padding: 3px 9px; border-radius: 6px; }
.mode-btn:hover { color: #f8fafc; }
.mode-btn.is-active { background: #2563eb; color: #fff; }
.controls input[type="search"], .controls select { font: inherit; font-size: 12px;
  padding: 5px 9px; border-radius: 6px; border: 1px solid #475569;
  background: #0f172a; color: #e2e8f0; }
.controls input[type="search"] { flex: 1 1 220px; min-width: 160px; }
.controls select { flex: 0 1 190px; }
.toggle { display: inline-flex; gap: 5px; align-items: center; font-size: 12px; color: #cbd5e1;
          cursor: pointer; }
.reset { font: inherit; font-size: 12px; cursor: pointer; padding: 3px 10px;
         border-radius: 999px; border: 1px solid #475569; background: transparent;
         color: #e2e8f0; }
.reset:hover { background: #334155; }
.visible { margin-left: auto; font-size: 12px; color: #94a3b8; font-variant-numeric: tabular-nums; }

/* Overview --------------------------------------------------------------- */
main { padding: 24px 32px 80px; display: grid; gap: 30px; max-width: 1680px; margin: 0 auto; }
.overview { display: grid; gap: 16px; scroll-margin-top: 110px; }
.overview-head h2 { margin: 0 0 2px; font-size: 20px; }
.note { margin: 0; color: var(--muted); font-size: 12.5px; max-width: 120ch; }
.kpis { display: grid; gap: 10px; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); }
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
       padding: 12px 14px; display: grid; gap: 2px; box-shadow: 0 1px 3px rgb(15 23 42 / .05); }
.kpi .value { font-size: 25px; font-weight: 700; line-height: 1.1; }
.kpi .label { font-size: 12px; color: var(--ink); opacity: .85; }
.kpi .hint { font-size: 11px; color: var(--muted); }
.panels { display: grid; gap: 14px; grid-template-columns: repeat(2, minmax(0, 1fr)); }
.panel { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
         padding: 14px 16px; box-shadow: 0 1px 3px rgb(15 23 42 / .05); min-width: 0; }
.panel.span-2 { grid-column: 1 / -1; }
.panel h3 { margin: 0 0 10px; font-size: 14px; }
.panel h4 { margin: 14px 0 6px; font-size: 12px; color: var(--muted); text-transform: uppercase;
            letter-spacing: .04em; }
.bars { display: grid; gap: 5px; }
.bar-row { display: grid; grid-template-columns: minmax(120px, 210px) 1fr 34px; gap: 8px;
           align-items: center; font-size: 12px; }
.bar-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.bar-track, .rate-track { display: block; height: 9px; border-radius: 999px;
                          background: var(--track); overflow: hidden; }
.bar-fill, .rate-fill { display: block; height: 100%; border-radius: 999px; }
.bar-value { text-align: right; font-variant-numeric: tabular-nums;
             color: var(--ink); opacity: .85; }
.tag { display: inline-block; margin-left: 5px; padding: 0 6px; border-radius: 999px;
       font-size: 10px; font-style: normal; line-height: 1.5; border: 1px solid var(--line);
       background: var(--track); color: var(--muted); vertical-align: 1px; }
.tag.tree { background: #dcfce7; border-color: #86efac; color: #14532d; }
.tag.legacy { background: #f1f5f9; border-color: #cbd5e1; color: #475569; }
.tag.warn { background: #fee2e2; border-color: #fca5a5; color: #7f1d1d; }
.table-scroll { overflow-x: auto; }
.rates { border-collapse: collapse; width: 100%; font-size: 12px; }
.rates th { text-align: left; font-weight: 600; color: var(--muted); padding: 4px 8px;
            border-bottom: 1px solid var(--line); white-space: nowrap; }
.rates td { padding: 5px 8px; border-bottom: 1px solid var(--line); vertical-align: middle; }
.rates td.num { text-align: right; font-variant-numeric: tabular-nums; }
.rates tr:last-child td { border-bottom: 0; }
.hm-cell { text-align: center; font-variant-numeric: tabular-nums; border-radius: 4px;
           font-weight: 500; }
.rate { display: grid; grid-template-columns: 1fr 34px; gap: 6px; align-items: center;
        min-width: 85px; }
.rate-value { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
.guide { margin: 10px 0 0; padding-left: 18px; font-size: 12.5px; color: var(--ink); opacity: .88; }
.guide li { margin: 3px 0; }
.print-summary { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
                 padding: 18px 22px; }
.print-summary .eyebrow { margin: 0; color: var(--muted); font-size: 11px; font-weight: 700;
                          letter-spacing: .08em; text-transform: uppercase; }
.print-summary h2 { margin: 5px 0 9px; font-size: 24px; line-height: 1.2; }
.print-summary .lead { margin: 0; font-size: 14px; max-width: 100ch; }
.print-notes { margin: 12px 0 0; padding-left: 18px; font-size: 12.5px; }
.print-notes li { margin: 4px 0; }
.warn-list { margin: 10px 0 0; padding-left: 18px; font-size: 12px; color: #dc2626; }

/* Donut & Histogram SVG -------------------------------------------------- */
.donut-wrap { display: flex; align-items: center; gap: 18px; flex-wrap: wrap; }
.donut-num { font-size: 18px; font-weight: 700; fill: var(--ink); }
.donut-sub { font-size: 10px; fill: var(--muted); text-transform: uppercase;
             letter-spacing: .06em; }
.donut-legend { display: grid; gap: 6px; font-size: 12.5px; flex: 1 1 160px; }
.donut-item { display: flex; align-items: center; gap: 6px; }
.donut-val { margin-left: auto; font-variant-numeric: tabular-nums; color: var(--muted); }
.hist-svg { display: block; overflow: visible; }
.hist-val { font-size: 10px; fill: var(--muted); }
.hist-lbl { font-size: 10px; fill: var(--muted); }

/* Type sections + cards -------------------------------------------------- */
.type-section { display: grid; gap: 12px; scroll-margin-top: 110px; }
.type-section > header { display: flex; gap: 16px; justify-content: space-between;
                         align-items: end; flex-wrap: wrap; }
.type-title h2 { margin: 0; font-size: 18px; display: flex; align-items: center; gap: 4px; }
.type-title .count { font-size: 12px; font-weight: 500; color: var(--muted); margin-left: 4px;
                     font-variant-numeric: tabular-nums; }
.type-title .desc { margin: 2px 0 0; color: var(--muted); font-size: 13px; }
.badges { display: flex; gap: 6px; flex-wrap: wrap; }
.grid { display: grid; gap: 18px; grid-template-columns: repeat(auto-fill, minmax(540px, 1fr)); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 16px;
        box-shadow: 0 1px 3px rgb(15 23 42 / .06); min-width: 0;
        transition: transform .12s, box-shadow .12s; }
.card:hover { box-shadow: 0 6px 18px rgb(15 23 42 / .10); }
.card header { display: flex; justify-content: space-between; gap: 10px; align-items: start; }
.num { font: 11px/1.6 ui-monospace, SFMono-Regular, Consolas, monospace; color: var(--muted);
       white-space: nowrap; }
.chips { display: flex; gap: 6px; flex-wrap: wrap; }
.chip { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: var(--track);
        color: var(--ink); border: 1px solid var(--line); white-space: nowrap; }
.chip.type { color: #f8fafc; border-color: transparent; }
.chip.tree { background: #dcfce7; border-color: #86efac; color: #14532d; }
.chip.leak { background: #fee2e2; border-color: #fca5a5; color: #7f1d1d; }
.chip.model-chip { background: #ede9fe; border-color: #c4b5fd; color: #4c1d95; }
.id { font: 11px/1.3 ui-monospace, SFMono-Regular, Consolas, monospace; color: var(--muted);
      text-align: right; word-break: break-all; max-width: 38%; }
.shot { position: relative; margin: 12px 0 8px; border: 1px solid var(--line); border-radius: 8px;
        overflow: hidden; max-height: 460px; background: var(--track); cursor: zoom-in; }
.shot img { display: block; width: 100%; object-fit: contain; max-height: 460px; }
.shot-tabs { position: absolute; top: 8px; left: 8px; z-index: 4; display: inline-flex;
             gap: 2px; background: rgb(15 23 42 / .78); padding: 2px; border-radius: 7px; }
.shot-tab { font: inherit; font-size: 11px; border: 0; background: transparent; color: #cbd5e1;
            padding: 2px 8px; border-radius: 5px; cursor: pointer; }
.shot-tab.is-active { background: #2563eb; color: #fff; font-weight: 600; }
.zoom-hint { position: absolute; right: 8px; bottom: 8px; background: rgb(15 23 42 / .72);
             color: #f8fafc; font-size: 11px; padding: 2px 8px; border-radius: 999px;
             opacity: 0; transition: opacity .15s; pointer-events: none; }
.shot:hover .zoom-hint { opacity: 1; }
.shot-empty { cursor: default; padding: 18px; text-align: center; color: var(--muted);
              font-size: 12.5px; border-style: dashed; }
.refs { display: flex; gap: 12px; flex-wrap: wrap; font-size: 11.5px; color: var(--muted);
        margin: 6px 0; }
.ref { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%; }
.ref i { display: inline-block; width: 14px; height: 9px; margin-right: 5px; border-width: 2px;
         border-style: solid; vertical-align: 0; }
.qa p { margin: 6px 0; }
.qa .task { color: var(--muted); font-size: 13px; }
.qa .q { font-size: 15px; }
.qa .a { color: var(--a-ink); background: var(--a-bg); border-left: 3px solid #10b981;
         padding: 6px 10px; border-radius: 0 6px 6px 0; }
.pred { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; margin: 6px 0;
        padding: 6px 10px; background: var(--pred-bg); border-left: 3px solid var(--pred-border);
        border-radius: 0 6px 6px 0; color: var(--pred-ink); font-size: 14px; }
.pred .lbl { font-weight: 700; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
.pred-meta { margin-left: auto; display: inline-flex; gap: 6px; align-items: center; }
.mini-badge { font-size: 10.5px; padding: 1px 6px; border-radius: 999px; font-weight: 600; }
.mini-badge.ok { background: #dcfce7; color: #166534; }
.mini-badge.bad { background: #fee2e2; color: #991b1b; }
.copy { font: inherit; font-size: 11px; cursor: pointer; color: #2563eb; background: #eff6ff;
        border: 1px solid #bfdbfe; border-radius: 999px; padding: 1px 8px; margin-left: 6px;
        vertical-align: 2px; }
.copy:hover { background: #dbeafe; }
details { margin-top: 10px; font-size: 13px; }
summary { cursor: pointer; color: #3b82f6; }
pre { white-space: pre-wrap; word-break: break-word; background: var(--bg); padding: 10px;
      border: 1px solid var(--line); border-radius: 6px; max-height: 320px; overflow: auto;
      font-size: 12px; }
table.refs { border-collapse: collapse; margin: 10px 0; width: 100%; }
table.refs th, table.refs td { text-align: left; padding: 4px 8px;
      border-bottom: 1px solid var(--line); font-size: 12px; vertical-align: top; }
.empty { color: #7f1d1d; background: #fee2e2; border: 1px solid #fca5a5; border-radius: 8px;
         padding: 12px 14px; }

/* View Modes: Compact & Text-only ---------------------------------------- */
body[data-view="compact"] .grid { grid-template-columns: 1fr; gap: 10px; }
body[data-view="compact"] .card { display: grid; grid-template-columns: 260px 1fr; gap: 14px;
                                   align-items: start; padding: 12px; }
body[data-view="compact"] .card header,
body[data-view="compact"] .card .refs,
body[data-view="compact"] .card details { grid-column: 1 / -1; }
body[data-view="compact"] .shot { margin: 0; max-height: 180px; }
body[data-view="compact"] .shot img { max-height: 180px; }

body[data-view="list"] .grid { grid-template-columns: 1fr; gap: 8px; }
body[data-view="list"] .shot,
body[data-view="list"] .refs { display: none; }
body[data-view="list"] .card { padding: 10px 14px; }

/* Lightbox --------------------------------------------------------------- */
.lightbox { position: fixed; inset: 0; z-index: 100; background: rgb(2 6 23 / .90);
            display: flex; align-items: center; justify-content: center; padding: 24px; }
.lb-figure { margin: 0; max-width: 92vw; max-height: 90vh; display: grid; gap: 10px;
             justify-items: center; }
.lb-figure img { max-width: 92vw; max-height: 80vh; border-radius: 8px;
                 box-shadow: 0 20px 50px rgb(0 0 0 / .6); background: #fff; }
.lb-figure figcaption { color: #e2e8f0; font-size: 13.5px; text-align: center; max-width: 90ch; }
.lb-close, .lb-nav { position: fixed; border: 0; background: rgb(30 41 59 / .8); color: #fff;
                     cursor: pointer; border-radius: 999px; display: grid; place-items: center; }
.lb-close { top: 18px; right: 20px; width: 38px; height: 38px; font-size: 18px; }
.lb-nav { top: 50%; transform: translateY(-50%); width: 42px; height: 56px; font-size: 28px; }
.lb-prev { left: 16px; }
.lb-next { right: 16px; }
.lb-close:hover, .lb-nav:hover { background: #2563eb; }

@media (max-width: 860px) {
  main, header.page, .toolbar { padding-left: 16px; padding-right: 16px; }
  .panels { grid-template-columns: 1fr; }
  .grid { grid-template-columns: 1fr; }
  body[data-view="compact"] .card { grid-template-columns: 1fr; }
}
@media print {
  @page { size: A4 portrait; margin: 11mm 10mm 13mm; }
  * { -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
  body, body.dark {
    --ink: #0f172a; --muted: #475569; --line: #cbd5e1; --bg: #ffffff;
    --card: #ffffff; --track: #eef2f7; --code-bg: #f1f5f9;
    background: #fff !important; color: #0f172a !important; font-size: 12px;
  }
  .print-only { display: block !important; }
  .toolbar, .copy, .zoom-hint, .lightbox, .shot-tabs, details, .view-modes {
    display: none !important;
  }
  header.page { padding: 12px 0 10px; background: #fff !important; color: #0f172a !important;
                border-bottom: 2px solid #0f172a; }
  header.page h1 { font-size: 20px; }
  header.page p { color: #334155; max-width: none; font-size: 11.5px; }
  header.page code { background: #f1f5f9; color: #0f172a; }
  main { padding: 0; gap: 14px; max-width: none; }
  .print-summary { break-after: page; page-break-after: always; box-shadow: none; }
  .print-summary h2 { font-size: 21px; }
  .overview { break-after: page; page-break-after: always; }
  .overview-head h2 { font-size: 18px; }
  .panels { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .panel, .card, .kpi { break-inside: avoid; page-break-inside: avoid; box-shadow: none; }
  .panel { padding: 10px 12px; }
  .kpis { grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
  .kpi { padding: 9px 10px; }
  .kpi .value { font-size: 20px; }
  .grid { grid-template-columns: 1fr; gap: 12px; }
  .type-section + .type-section { break-before: page; page-break-before: always; }
  .type-section > header { break-after: avoid; page-break-after: avoid; }
  .type-title h2 { font-size: 17px; }
  .shot { max-height: 300px; margin-top: 8px; }
  .shot img { max-height: 300px; }
  .qa p { margin: 4px 0; }
  .pred { font-size: 12.5px; }
  a { color: inherit; text-decoration: none; }
}
"""

_JS = """
(() => {
  const cards = Array.from(document.querySelectorAll('article.card'));
  const sections = Array.from(document.querySelectorAll('section.type-section'));
  const chips = Array.from(document.querySelectorAll('.type-chip'));
  const modeBtns = Array.from(document.querySelectorAll('.mode-btn[data-mode]'));
  const search = document.getElementById('search');
  const site = document.getElementById('website');
  const treeOnly = document.getElementById('tree-only');
  const leakOnly = document.getElementById('leak-only');
  const predOnly = document.getElementById('pred-only');
  const visible = document.getElementById('visible');
  const themeBtn = document.getElementById('theme-toggle');
  const printBtn = document.getElementById('print-pdf');

  if (printBtn) {
    printBtn.addEventListener('click', () => window.print());
  }

  if (localStorage.getItem('tvqg-theme') === 'dark') document.body.classList.add('dark');
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      document.body.classList.toggle('dark');
      const dark = document.body.classList.contains('dark');
      localStorage.setItem('tvqg-theme', dark ? 'dark' : 'light');
    });
  }

  modeBtns.forEach((btn) => btn.addEventListener('click', () => {
    document.body.dataset.view = btn.dataset.mode;
    modeBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
  }));

  if (!cards.length || !visible) return;
  let active = 'all';

  function apply(scrollTo) {
    const q = (search.value || '').trim().toLowerCase();
    let shown = 0;
    for (const card of cards) {
      const d = card.dataset;
      const ok = (active === 'all' || d.type === active)
        && (!site.value || d.website === site.value)
        && (!treeOnly.checked || d.tree === '1')
        && (!leakOnly.checked || d.leak === '1')
        && (!predOnly || !predOnly.checked || d.pred === '1')
        && (!q || d.search.includes(q));
      card.hidden = !ok;
      if (ok) shown += 1;
    }
    for (const section of sections) {
      const n = section.querySelectorAll('article.card:not([hidden])').length;
      section.hidden = n === 0;
      const badge = section.querySelector('.shown');
      if (badge) badge.textContent = n;
    }
    visible.textContent = shown + ' / ' + cards.length + ' câu';
    if (scrollTo && active !== 'all') {
      const target = document.getElementById('type-' + active);
      if (target) target.scrollIntoView({behavior: 'smooth', block: 'start'});
    }
  }

  chips.forEach((chip) => chip.addEventListener('click', () => {
    active = chip.dataset.type;
    chips.forEach((c) => c.classList.toggle('is-active', c === chip));
    apply(true);
  }));
  [search, site, treeOnly, leakOnly, predOnly].filter(Boolean).forEach((el) => {
    el.addEventListener('input', () => apply(false));
  });
  document.getElementById('reset').addEventListener('click', () => {
    active = 'all';
    chips.forEach((c) => c.classList.toggle('is-active', c.dataset.type === 'all'));
    search.value = '';
    site.value = '';
    treeOnly.checked = false;
    leakOnly.checked = false;
    if (predOnly) predOnly.checked = false;
    apply(false);
  });
  document.addEventListener('click', (event) => {
    const button = event.target.closest('.copy');
    if (!button) return;
    const card = button.closest('article.card');
    const sel = button.dataset.copy === 'pred' ? '.p-text' : '.q-text';
    const node = card.querySelector(sel);
    const text = node ? node.textContent : '';
    const done = () => {
      button.textContent = 'copied';
      setTimeout(() => { button.textContent = 'copy'; }, 1200);
    };
    if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, done);
    else done();
  });

  // Lightbox
  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lb-img');
  const lbCap = document.getElementById('lb-cap');
  let lbItems = [];
  let lbIdx = -1;

  function showLb(idx) {
    if (!lbItems.length) return;
    lbIdx = (idx + lbItems.length) % lbItems.length;
    const card = lbItems[lbIdx];
    const img = card.querySelector('.shot img');
    const q = card.querySelector('.q-text')?.textContent || '';
    const a = card.querySelector('.a')?.textContent || '';
    lbImg.src = img.src;
    lbCap.textContent = q + (a ? '  —  ' + a : '');
    lb.hidden = false;
  }

  document.addEventListener('click', (event) => {
    const tab = event.target.closest('.shot-tab');
    if (tab) {
      event.stopPropagation();
      const shot = tab.closest('.shot');
      const which = tab.dataset.which;
      const img = shot.querySelector('img');
      img.src = which === 'full' ? shot.dataset.full : shot.dataset.crop;
      shot.querySelectorAll('.shot-tab').forEach((t) => t.classList.toggle('is-active', t === tab));
      return;
    }
    const shot = event.target.closest('.shot[data-zoom="1"]');
    if (!shot) return;
    lbItems = cards.filter((c) => !c.hidden && c.querySelector('.shot[data-zoom="1"]'));
    const card = shot.closest('article.card');
    const idx = lbItems.indexOf(card);
    if (idx >= 0) showLb(idx);
  });
  function setAllShots(which) {
    document.querySelectorAll('.shot[data-crop][data-full]').forEach((shot) => {
      const img = shot.querySelector('img');
      img.src = which === 'full' ? shot.dataset.full : shot.dataset.crop;
      shot.querySelectorAll('.shot-tab').forEach((t) => {
        t.classList.toggle('is-active', t.dataset.which === which);
      });
    });
  }
  const allCropBtn = document.getElementById('all-crop');
  const allFullBtn = document.getElementById('all-full');
  if (allCropBtn) allCropBtn.addEventListener('click', () => setAllShots('crop'));
  if (allFullBtn) allFullBtn.addEventListener('click', () => setAllShots('full'));
  window.addEventListener('beforeprint', () => setAllShots('crop'));
  if (lb) {
    document.getElementById('lb-close').addEventListener('click', () => { lb.hidden = true; });
    document.getElementById('lb-prev').addEventListener('click', () => showLb(lbIdx - 1));
    document.getElementById('lb-next').addEventListener('click', () => showLb(lbIdx + 1));
    lb.addEventListener('click', (e) => { if (e.target === lb) lb.hidden = true; });
    document.addEventListener('keydown', (e) => {
      if (lb.hidden) return;
      if (e.key === 'Escape') lb.hidden = true;
      else if (e.key === 'ArrowLeft') showLb(lbIdx - 1);
      else if (e.key === 'ArrowRight') showLb(lbIdx + 1);
    });
  }
  apply(false);
})();
"""


def _load_stats(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _merge_predictions(
    rows: list[dict[str, Any]], predictions_path: Path | None
) -> list[dict[str, Any]]:
    if predictions_path is None or not predictions_path.is_file():
        return rows
    preds = {
        str(item.get("id")): item
        for item in tree_io.read_jsonl(predictions_path)
        if item.get("id")
    }
    merged: list[dict[str, Any]] = []
    for row in rows:
        match = preds.get(str(row.get("id")))
        if match:
            merged.append(
                {
                    **row,
                    "prediction": match.get("prediction", ""),
                    "model": match.get("model") or row.get("model"),
                }
            )
        else:
            merged.append(row)
    return merged


def _find_browser() -> str | None:
    candidates = [
        "google-chrome",
        "chromium",
        "chromium-browser",
        "msedge",
        "chrome",
    ]
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    extra_paths = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for raw in extra_paths:
        if Path(raw).is_file():
            return raw
    return None


def _pdf_via_playwright(html_path: Path, pdf_path: Path) -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
            page.pdf(
                path=str(pdf_path),
                format="A4",
                print_background=True,
                margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"},
            )
            browser.close()
        return pdf_path.is_file() and pdf_path.stat().st_size > 0
    except Exception:
        return False


def _pdf_via_browser(html_path: Path, pdf_path: Path) -> bool:
    exe = _find_browser()
    if not exe:
        return False
    cmd = [
        exe,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
        return res.returncode == 0 and pdf_path.is_file() and pdf_path.stat().st_size > 0
    except (OSError, subprocess.SubprocessError):
        return False


def _load_unicode_font(size: int) -> Any:
    from PIL import ImageFont

    font_paths = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for fp in font_paths:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap_text(draw: Any, text: str, font: Any, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for word in words[1:]:
        trial = f"{cur} {word}"
        if draw.textlength(trial, font=font) <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def _pdf_via_pillow(
    rows: list[dict[str, Any]],
    out_dir: Path,
    pdf_path: Path,
    *,
    title: str,
) -> Path:
    from PIL import Image, ImageDraw

    page_w, page_h = 1240, 1754  # A4 @ 150 DPI
    margin = 56
    content_w = page_w - 2 * margin
    f_title = _load_unicode_font(30)
    f_h2 = _load_unicode_font(22)
    f_body = _load_unicode_font(17)
    f_small = _load_unicode_font(14)

    pages: list[Image.Image] = []

    # Cover / Summary page
    cover = Image.new("RGB", (page_w, page_h), "#ffffff")
    d = ImageDraw.Draw(cover)
    d.rectangle([0, 0, page_w, 120], fill="#0f172a")
    d.text((margin, 38), title[:75], fill="#f8fafc", font=f_title)
    y = 155
    counts = Counter(_row_type(r) for r in rows)
    tree_n = sum(1 for r in rows if _requires_tree(r))
    sites_n = len({_website(r) for r in rows})
    d.text(
        (margin, y),
        f"Tong so cau: {len(rows)}  |  So type: {len(counts)}  |  "
        f"Tree-dependent: {tree_n}  |  Website: {sites_n}",
        fill="#334155",
        font=f_h2,
    )
    y += 55
    d.text((margin, y), "Phan bo theo type:", fill="#0f172a", font=f_h2)
    y += 38
    for kind in _ordered_types(rows):
        group = [r for r in rows if _row_type(r) == kind]
        leak_in = _rate(group, "answer_in_input")
        d.ellipse([margin, y + 5, margin + 12, y + 17], fill=_type_color(kind))
        d.text(
            (margin + 22, y),
            f"{kind}: {len(group)} cau  (leak input: {_pct(leak_in)})",
            fill="#1e293b",
            font=f_body,
        )
        y += 32
    pages.append(cover)

    # Sample pages (2 cards per page)
    images_dir = out_dir / "images"
    crop_files = sorted(images_dir.glob("*.jpg"))
    crop_by_idx: dict[int, Path] = {}
    for p in crop_files:
        prefix = p.name.split("_", 1)[0]
        if prefix.isdigit():
            crop_by_idx[int(prefix)] = p

    slot_h = 770
    for start in range(0, len(rows), 2):
        page = Image.new("RGB", (page_w, page_h), "#ffffff")
        draw = ImageDraw.Draw(page)
        for slot, offset in enumerate(range(start, min(start + 2, len(rows)))):
            idx = offset + 1
            row = rows[offset]
            top_y = margin + slot * (slot_h + 40)
            draw.rounded_rectangle(
                [margin, top_y, page_w - margin, top_y + slot_h],
                radius=12,
                outline="#cbd5e1",
                width=2,
            )
            kind = _row_type(row)
            draw.text(
                (margin + 18, top_y + 14),
                f"#{idx:03d}  [{kind}]  {_website(row)}",
                fill=_type_color(kind),
                font=f_h2,
            )
            cy = top_y + 52
            img_file = crop_by_idx.get(idx)
            if img_file and img_file.is_file():
                with Image.open(img_file) as shot:
                    shot_rgb = shot.convert("RGB")
                    shot_rgb.thumbnail((content_w - 36, 410))
                    page.paste(shot_rgb, (margin + 18, cy))
                    cy += shot_rgb.height + 14
            for prefix_lbl, val, col in [
                ("Task: ", _row_task(row), "#475569"),
                ("Q: ", _row_question(row), "#0f172a"),
                ("Model: ", _row_prediction(row), "#1d4ed8"),
                ("A: ", _row_answer(row), "#047857"),
            ]:
                if not val:
                    continue
                for line in _wrap_text(draw, prefix_lbl + val, f_body, content_w - 36)[:3]:
                    if cy > top_y + slot_h - 32:
                        break
                    draw.text((margin + 18, cy), line, fill=col, font=f_body)
                    cy += 24
        draw.text(
            (margin, page_h - 36),
            f"Trang {len(pages) + 1}",
            fill="#94a3b8",
            font=f_small,
        )
        pages.append(page)

    pages[0].save(
        pdf_path,
        format="PDF",
        resolution=150.0,
        save_all=True,
        append_images=pages[1:],
    )
    return pdf_path


def export_pdf(
    html_path: Path,
    pdf_path: Path,
    *,
    rows: list[dict[str, Any]],
    out_dir: Path,
    title: str,
) -> tuple[Path, str]:
    """Export gallery to PDF via Playwright, headless browser, or Pillow fallback."""
    if _pdf_via_playwright(html_path, pdf_path):
        return pdf_path, "playwright"
    if _pdf_via_browser(html_path, pdf_path):
        return pdf_path, "browser"
    _pdf_via_pillow(rows, out_dir, pdf_path, title=title)
    return pdf_path, "pillow"


def visualize(
    examples_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    types: Iterable[str] | None = None,
    per_type: int = 3,
    max_total: int | None = None,
    title: str = "TreeVQG-Bench v1 — sample gallery",
    stats_path: str | Path | None = None,
    predictions_path: str | Path | None = None,
    metrics_path: str | Path | None = None,
    pdf: bool = False,
    pdf_path: str | Path | None = None,
    crop: bool = True,
) -> dict[str, Any]:
    source = Path(examples_path)
    rows = tree_io.read_jsonl(source)
    pred_file = Path(predictions_path) if predictions_path else None
    rows = _merge_predictions(rows, pred_file)
    if types:
        wanted = set(types)
        rows = [row for row in rows if _row_type(row) in wanted]

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_row_type(row), []).append(row)
    sampled = [row for group in grouped.values() for row in _pick(group, per_type)]
    if max_total:
        sampled = sampled[:max_total]

    stats_file = Path(stats_path) if stats_path else source.with_name("stats.json")
    stats = _load_stats(stats_file)

    metrics_file: Path | None = None
    if metrics_path:
        metrics_file = Path(metrics_path)
    elif pred_file:
        metrics_file = pred_file.with_name("metrics.json")
    elif any(_row_prediction(row) for row in sampled):
        metrics_file = source.with_name("metrics.json")
    metrics = _load_stats(metrics_file)

    destination = Path(out_dir) if out_dir else OUTPUT_DIR / "bench_v1_demo"
    destination.mkdir(parents=True, exist_ok=True)
    gallery = render_gallery(
        sampled,
        destination,
        title=title,
        examples_path=source,
        stats=stats,
        metrics=metrics,
        crop_to_referents=crop,
    )
    summary = render_summary(sampled, destination, examples_path=source)
    pdf_out: Path | None = None
    pdf_engine: str | None = None
    if pdf or pdf_path:
        target_pdf = Path(pdf_path) if pdf_path else destination / "gallery.pdf"
        pdf_out, pdf_engine = export_pdf(
            gallery, target_pdf, rows=sampled, out_dir=destination, title=title
        )
    return {
        "gallery": gallery,
        "summary": summary,
        "rows": len(sampled),
        "stats": stats_file if stats else None,
        "metrics": metrics_file if metrics else None,
        "pdf": pdf_out,
        "pdf_engine": pdf_engine,
    }


def main(argv: list[str] | None = None) -> int:
    ensure_utf8()
    parser = argparse.ArgumentParser(description="Render a TreeVQG-Bench sample as HTML.")
    parser.add_argument(
        "--examples", required=True, help="bench examples.jsonl or predictions.jsonl"
    )
    parser.add_argument("--predictions", default=None, help="optional predictions.jsonl to overlay")
    parser.add_argument("--metrics", default=None, help="optional metrics.json from bench_eval")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--types", nargs="+", default=None)
    parser.add_argument(
        "--per-type",
        type=int,
        default=3,
        help="rows per type; 0 keeps every row (default: 3)",
    )
    parser.add_argument("--max-total", type=int, default=None)
    parser.add_argument("--title", default="TreeVQG-Bench v1 — sample gallery")
    parser.add_argument(
        "--stats",
        default=None,
        help="stats.json from m2w-build-bench (default: next to --examples)",
    )
    parser.add_argument("--pdf", action="store_true", help="also export gallery.pdf for sharing")
    parser.add_argument("--pdf-path", default=None, help="custom output path for PDF")
    view = parser.add_mutually_exclusive_group()
    view.add_argument(
        "--crop",
        dest="crop",
        action="store_true",
        help="start with crop around referents (default)",
    )
    view.add_argument(
        "--full",
        dest="crop",
        action="store_false",
        help="start with the full-page screenshot instead of the crop",
    )
    parser.set_defaults(crop=True)
    args = parser.parse_args(argv)

    result = visualize(
        args.examples,
        out_dir=args.out_dir,
        types=args.types,
        per_type=args.per_type,
        max_total=args.max_total,
        title=args.title,
        stats_path=args.stats,
        predictions_path=args.predictions,
        metrics_path=args.metrics,
        pdf=args.pdf,
        pdf_path=args.pdf_path,
        crop=args.crop,
    )
    print(f"[viz] {result['rows']} row(s) -> {result['gallery']}")
    print(f"[viz] summary -> {result['summary']}")
    if result["stats"]:
        print(f"[viz] overview uses {result['stats']}")
    if result["metrics"]:
        print(f"[viz] model eval uses {result['metrics']}")
    if result["pdf"]:
        print(f"[viz] pdf ({result['pdf_engine']}) -> {result['pdf']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
