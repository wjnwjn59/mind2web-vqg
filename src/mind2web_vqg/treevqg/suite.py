"""Run several models × several samples on TreeVQG-Bench, then combine and report.

The single-run command (``m2w-eval-bench``) is the right tool while iterating on one
model.  This module is the *experiment* wrapper around it:

* **many models** — a list from ``configs/bench_suite.yaml`` or repeated ``--model``;
* **many runs** — ``runs: 3`` samples the same row repeatedly (set ``temperature > 0``);
* **combine** — self-consistency per model, then a cross-model consensus: predictions
  that are near-duplicates (token Jaccard) form a cluster, the largest cluster wins, and
  its medoid is the combined question;
* **one-command report** — ``report.md``, ``report.csv`` and a self-contained
  ``report.html`` with a leaderboard, per-type tables, agreement stats and disagreements.

Usage::

    # one bench file (built once)
    uv run m2w-build-bench --split test_task --per-type 5

    # edit configs/bench_suite.yaml, then
    uv run m2w-bench-suite --config configs/bench_suite.yaml

    # rebuild only the report from an existing output folder (no model, no GPU)
    uv run m2w-bench-report --out-dir outputs/bench_suite/test_task

    # a quick smoke of the whole flow
    uv run m2w-bench-suite --model api/gpt-4o-mini --runs 1 --per-type 2 --dry-run
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import statistics
import sys
import webbrowser
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from mind2web_vqg.cli import ensure_utf8
from mind2web_vqg.paths import OUTPUT_DIR
from mind2web_vqg.treevqg import bench_eval as be
from mind2web_vqg.treevqg import io as tree_io
from mind2web_vqg.treevqg.bench import TYPES

#: Metrics copied from ``bench_eval.score_predictions()``; lower is better for ``leak``.
METRICS: tuple[str, ...] = (
    "asks_rate",
    "shape_ok_rate",
    "referent_coverage",
    "answer_leak",
    "token_f1",
    "rouge_l",
    "exact_match",
)

#: Metrics where a *lower* number is better.
LOWER_IS_BETTER = frozenset({"answer_leak"})


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class SuiteConfig:
    """Everything one suite run needs; mirrors ``configs/bench_suite.yaml``."""

    models: list[str] = field(default_factory=lambda: [be.DEFAULT_MODEL])
    #: Per-model overrides, keyed by the exact model string.  Supported keys:
    #: ``with_image`` (bool), ``prompt`` (v1/v2), ``base_url`` and ``api_key_env``.
    model_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    runs: int = 1
    split: str = "test_task"
    examples: str | None = None
    types: list[str] | None = None
    per_type: int | None = 5
    limit: int | None = None
    with_image: bool = False
    prompt: str = "v2"
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = 13
    max_new_tokens: int = 96
    load_in_4bit: bool = False
    max_pixels: int | None = None
    combine: str = "consensus"
    vote_threshold: float = 0.6
    resume: bool = True
    #: Keep models already present in ``out_dir`` and only evaluate the new ones.
    merge: bool = False
    #: With ``merge``, re-evaluate these models and replace their old runs.
    #: Useful to change a model's condition (e.g. text-only -> with screenshots).
    replace_models: list[str] = field(default_factory=list)
    out_dir: str | None = None
    name: str | None = None
    #: Also render image galleries (gallery.html) from the suite predictions.
    gallery: bool = False
    gallery_per_type: int = 3
    #: Also export a PDF next to each gallery (gallery.pdf).
    gallery_pdf: bool = False
    #: Export report.pdf, and with galleries a combined report_full.pdf.
    pdf: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SuiteConfig:
        raw = dict(data or {})
        allowed = {item.name for item in fields(cls)}
        kwargs = {key: value for key, value in raw.items() if key in allowed}
        models = kwargs.get("models")
        if isinstance(models, str):
            kwargs["models"] = [models]
        replace_models = kwargs.get("replace_models")
        if isinstance(replace_models, str):
            kwargs["replace_models"] = [replace_models]
        if kwargs.get("model_options") is None:
            kwargs.pop("model_options", None)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def options(self, model: str) -> dict[str, Any]:
        """Overrides for one model (empty when nothing was configured)."""
        value = self.model_options.get(model)
        return dict(value) if isinstance(value, dict) else {}

    def with_image_for(self, model: str) -> bool:
        return bool(self.options(model).get("with_image", self.with_image))

    def prompt_for(self, model: str) -> str:
        return str(self.options(model).get("prompt") or self.prompt)

    def api_base_url(self, model: str) -> str | None:
        value = self.options(model).get("base_url")
        return str(value) if value else None

    def api_key(self, model: str) -> str | None:
        env_name = self.options(model).get("api_key_env")
        if not env_name:
            return None
        name = str(env_name)
        key = os.environ.get(name)
        if not key:
            raise ValueError(
                f"model {model!r} expects {name}, but it is not set; "
                "put it in .env and run with --env-file .env"
            )
        return key

    def api_extra_body(self, model: str) -> dict[str, Any] | None:
        value = self.options(model).get("extra_body")
        return dict(value) if isinstance(value, dict) else None

    def completion_tokens_for(self, model: str) -> bool:
        return bool(self.options(model).get("completion_tokens", False))

    def validate(self) -> None:
        if not self.models:
            raise ValueError("at least one model is required")
        if self.runs < 1:
            raise ValueError("runs must be >= 1")
        if self.prompt not in be.PROMPT_VERSIONS:
            raise ValueError(f"prompt must be one of {be.PROMPT_VERSIONS}")
        if self.combine not in {"consensus", "none"}:
            raise ValueError("combine must be 'consensus' or 'none'")
        unknown = sorted(set(self.types or []) - set(TYPES))
        if unknown:
            raise ValueError(f"unknown type(s): {unknown}; choose from {list(TYPES)}")
        for model, options in self.model_options.items():
            if not isinstance(options, dict):
                raise ValueError(f"model_options[{model!r}] must be a mapping")
            prompt = options.get("prompt")
            if prompt is not None and prompt not in be.PROMPT_VERSIONS:
                raise ValueError(
                    f"model_options[{model!r}].prompt must be one of {be.PROMPT_VERSIONS}"
                )


@dataclass
class RunResult:
    model: str
    run: int
    out_dir: Path
    predictions: dict[str, dict[str, Any]]
    evaluation: dict[str, Any]


@dataclass(frozen=True)
class Candidate:
    model: str
    run: int
    prediction: str


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "model"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def open_report(path: str | Path) -> None:
    """Best-effort ``start report.html``; harmless on a headless server."""
    try:
        webbrowser.open(Path(path).resolve().as_uri())
    except Exception:  # pragma: no cover - depends on the desktop environment
        print(f"[suite] open this file in a browser: {path}")


def default_examples_path(config: SuiteConfig) -> Path:
    if config.examples:
        return Path(config.examples)
    return be.default_examples_path(config.split)


def default_out_dir(config: SuiteConfig) -> Path:
    if config.out_dir:
        return Path(config.out_dir)
    return OUTPUT_DIR / "bench_suite" / slugify(config.name or config.split)


def select_rows(config: SuiteConfig, path: str | Path | None = None) -> list[dict[str, Any]]:
    source = Path(path) if path else default_examples_path(config)
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} not found. Run `uv run m2w-build-bench --split {config.split}` first."
        )
    return be.select_rows(
        tree_io.read_jsonl(source),
        types=config.types,
        per_type=config.per_type,
        limit=config.limit,
    )


def run_dir(root: Path, config: SuiteConfig, model: str, run: int) -> Path:
    condition = "img" if config.with_image_for(model) else "txt"
    sample = (
        f"{config.prompt_for(model)}-{condition}-run{run:02d}-t{config.temperature:.2f}"
    )
    return root / "runs" / slugify(model) / sample


def _row_ids(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row.get("id")) for row in rows]


def _manifest_settings(result: RunResult) -> dict[str, Any]:
    """Only the per-run knobs that must survive a gallery merge."""
    settings = result.evaluation.get("settings", {})
    keys = (
        "with_image",
        "prompt_version",
        "temperature",
        "top_p",
        "seed",
        "max_new_tokens",
        "split",
    )
    return {key: settings[key] for key in keys if key in settings}


def _run_entry(result: RunResult) -> dict[str, Any]:
    return {
        "model": result.model,
        "run": result.run,
        "dir": str(result.out_dir),
        "metrics": str(result.out_dir / "metrics.json"),
        "predictions": str(result.out_dir / "predictions.jsonl"),
        "settings": _manifest_settings(result),
    }


def _mean(values: Iterable[float]) -> float:
    materialized = [float(value) for value in values]
    return sum(materialized) / len(materialized) if materialized else 0.0


def _std(values: Iterable[float]) -> float:
    materialized = [float(value) for value in values]
    return statistics.pstdev(materialized) if len(materialized) > 1 else 0.0


def _metric_block(evaluation: dict[str, Any], kind: str | None = None) -> dict[str, float]:
    block = evaluation.get("by_type", {}).get(kind) if kind else evaluation.get("totals")
    block = block or {}
    return {metric: float(block.get(metric) or 0.0) for metric in METRICS}


def _fmt(value: float, spread: float = 0.0) -> str:
    if spread:
        return f"{value:.2f}±{spread:.2f}"
    return f"{value:.2f}"


# --------------------------------------------------------------------------- #
# Consensus / self-consistency
# --------------------------------------------------------------------------- #
def similarity(left: str, right: str) -> float:
    """Token Jaccard on content words (punctuation/stopwords ignored)."""
    a, b = be.content_tokens(left), be.content_tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cluster_candidates(
    candidates: list[Candidate], *, threshold: float = 0.6
) -> list[list[Candidate]]:
    """Single-link clustering: a candidate joins a cluster if it is close to any member."""
    clusters: list[list[Candidate]] = []
    for candidate in candidates:
        for cluster in clusters:
            if any(
                similarity(candidate.prediction, member.prediction) >= threshold
                for member in cluster
            ):
                cluster.append(candidate)
                break
        else:
            clusters.append([candidate])
    return clusters


def _medoid(cluster: list[Candidate]) -> Candidate:
    """The member closest to the rest of the cluster; prefer real questions on ties."""
    best = cluster[0]
    best_key: tuple[float, int, int] | None = None
    for index, candidate in enumerate(cluster):
        total = sum(
            similarity(candidate.prediction, other.prediction)
            for other in cluster
            if other != candidate
        )
        key = (total, 1 if be.is_question(candidate.prediction) else 0, -index)
        if best_key is None or key > best_key:
            best, best_key = candidate, key
    return best


def combine_candidates(
    candidates: list[Candidate], *, threshold: float = 0.6
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return one combined prediction plus the evidence used to pick it."""
    if not candidates:
        return None, {
            "n_candidates": 0,
            "support": 0.0,
            "n_clusters": 0,
            "cluster_sizes": [],
            "groups": [],
            "candidates": [],
        }

    clusters = cluster_candidates(candidates, threshold=threshold)

    def quality(cluster: list[Candidate]) -> tuple[int, float, int]:
        pairwise = [
            similarity(left.prediction, right.prediction)
            for index, left in enumerate(cluster)
            for right in cluster[index + 1 :]
        ]
        valid = sum(1 for candidate in cluster if be.is_question(candidate.prediction))
        return (len(cluster), _mean(pairwise), valid)

    winner = max(clusters, key=quality)
    chosen = _medoid(winner)
    support = len(winner) / len(candidates)
    groups = [
        [
            {"model": candidate.model, "run": candidate.run, "prediction": candidate.prediction}
            for candidate in cluster
        ]
        for cluster in sorted(clusters, key=len, reverse=True)
    ]
    detail = {
        "n_candidates": len(candidates),
        "support": round(support, 3),
        "n_clusters": len(clusters),
        "cluster_sizes": sorted((len(cluster) for cluster in clusters), reverse=True),
        "groups": groups,
        "candidates": [
            {"model": candidate.model, "run": candidate.run, "prediction": candidate.prediction}
            for candidate in candidates
        ],
    }
    record = {
        "prediction": chosen.prediction,
        "model": "consensus",
        "support": round(support, 3),
        "n_candidates": len(candidates),
        "n_clusters": len(clusters),
        "cluster_sizes": detail["cluster_sizes"],
        "chosen_from": {"model": chosen.model, "run": chosen.run},
    }
    return record, detail


def consensus_predictions(
    rows: list[dict[str, Any]],
    results: list[RunResult],
    *,
    model: str | None = None,
    threshold: float = 0.6,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Combine all runs (optionally only one model's runs) row by row."""
    by_id: dict[str, list[Candidate]] = defaultdict(list)
    for result in results:
        if model is not None and result.model != model:
            continue
        for row in rows:
            row_id = str(row.get("id"))
            record = result.predictions.get(row_id) or {}
            text = str(record.get("prediction") or "").strip()
            if text:
                by_id[row_id].append(Candidate(result.model, result.run, text))

    predictions: dict[str, dict[str, Any]] = {}
    details: dict[str, dict[str, Any]] = {}
    for row in rows:
        row_id = str(row.get("id"))
        record, detail = combine_candidates(by_id.get(row_id, []), threshold=threshold)
        if record is not None:
            record.update(
                {
                    "id": row_id,
                    "type": row.get("type"),
                    "website": (row.get("meta") or {}).get("website"),
                    "gold_question": row.get("question"),
                    "gold_answer": row.get("answer"),
                }
            )
            predictions[row_id] = record
        details[row_id] = detail
    return predictions, details


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def aggregate_model(results: list[RunResult]) -> dict[str, Any]:
    """Mean/std of every metric across runs, plus per-type means."""
    total_values = {
        metric: [_metric_block(result.evaluation)[metric] for result in results]
        for metric in METRICS
    }
    summary: dict[str, Any] = {
        "model": results[0].model if results else "",
        "runs": len(results),
        "n": results[0].evaluation.get("rows", 0) if results else 0,
        "metrics": {
            metric: {
                "mean": round(_mean(values), 3),
                "std": round(_std(values), 3),
            }
            for metric, values in total_values.items()
        },
        "by_type": {},
    }
    kinds: set[str] = set()
    for result in results:
        kinds.update(result.evaluation.get("by_type", {}).keys())
    for kind in [name for name in TYPES if name in kinds] + sorted(kinds - set(TYPES)):
        rows = [result.evaluation["by_type"].get(kind) or {} for result in results]
        summary["by_type"][kind] = {
            "n": int(rows[0].get("n") or 0),
            "metrics": {
                metric: {
                    "mean": round(_mean([float(row.get(metric) or 0.0) for row in rows]), 3),
                    "std": round(_std([float(row.get(metric) or 0.0) for row in rows]), 3),
                }
                for metric in METRICS
            },
        }
    return summary


def summary_from_evaluation(
    name: str,
    evaluation: dict[str, Any],
    *,
    runs: int = 1,
) -> dict[str, Any]:
    """Same shape as :func:`aggregate_model`, for one combined evaluation."""
    metrics = {
        metric: {"mean": round(_metric_block(evaluation)[metric], 3), "std": 0.0}
        for metric in METRICS
    }
    by_type = {}
    for kind, block in evaluation.get("by_type", {}).items():
        by_type[kind] = {
            "n": int(block.get("n") or 0),
            "metrics": {
                metric: {"mean": round(float(block.get(metric) or 0.0), 3), "std": 0.0}
                for metric in METRICS
            },
        }
    return {
        "model": name,
        "runs": runs,
        "n": evaluation.get("rows", 0),
        "metrics": metrics,
        "by_type": by_type,
    }


def agreement_stats(details: dict[str, dict[str, Any]]) -> dict[str, Any]:
    values = [detail for detail in details.values() if detail.get("n_candidates", 0) > 1]
    if not values:
        return {
            "rows": 0,
            "mean_support": 0.0,
            "full_agreement": 0.0,
            "any_agreement": 0.0,
            "split_vote": 0.0,
        }
    supports = [float(detail.get("support") or 0.0) for detail in values]
    return {
        "rows": len(values),
        "mean_support": round(_mean(supports), 3),
        "full_agreement": round(_mean(1.0 if support >= 0.999 else 0.0 for support in supports), 3),
        "any_agreement": round(
            _mean(
                1.0 if max(detail.get("cluster_sizes") or [0]) >= 2 else 0.0
                for detail in values
            ),
            3,
        ),
        "split_vote": round(
            _mean(
                1.0 if len(detail.get("cluster_sizes") or []) >= 2
                and max(detail.get("cluster_sizes") or [0]) <= (detail.get("n_candidates", 0) // 2)
                else 0.0
                for detail in values
            ),
            3,
        ),
    }


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def _default_factory(config: SuiteConfig) -> Callable[[str], Any]:
    def factory(name: str) -> Any:
        return be.load_model(
            name,
            max_new_tokens=config.max_new_tokens,
            load_in_4bit=config.load_in_4bit,
            max_pixels=config.max_pixels,
            temperature=config.temperature,
            top_p=config.top_p,
            seed=config.seed,
            base_url=config.api_base_url(name),
            api_key=config.api_key(name),
            extra_body=config.api_extra_body(name),
            completion_tokens=config.completion_tokens_for(name),
        )

    return factory


def run_suite(
    config: SuiteConfig,
    *,
    model_factory: Callable[[str], Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate every (model, run), then score and combine them."""
    config.validate()
    if config.runs > 1 and config.temperature <= 0:
        print(
            "[suite] warning: runs > 1 with temperature=0 is greedy decoding, so every "
            "run will usually be identical; set temperature > 0 to sample."
        )
    examples = default_examples_path(config)
    rows = select_rows(config, examples)
    if not rows:
        raise ValueError("no rows selected; check --types / --per-type and examples path")
    root = default_out_dir(config)

    if dry_run:
        print(f"[suite] examples: {examples}")
        print(f"[suite] rows: {len(rows)} | types: {config.types or list(TYPES)}")
        print(
            f"[suite] default prompt/screenshot: {config.prompt}/{config.with_image}"
        )
        print(f"[suite] models ({len(config.models)}):")
        for model in config.models:
            print(
                f"  - {model} | prompt={config.prompt_for(model)} "
                f"| screenshot={config.with_image_for(model)}"
            )
        print(f"[suite] runs per model: {config.runs} | temperature: {config.temperature}")
        print(f"[suite] output: {root}")
        first = config.models[0]
        sample = be.build_prompt(
            rows[0],
            with_image=config.with_image_for(first),
            prompt_version=config.prompt_for(first),
        )
        print("\n--- first prompt ---\n" + sample[:2500])
        return {"dry_run": True, "rows": len(rows), "output": str(root)}

    root.mkdir(parents=True, exist_ok=True)

    previous_config: SuiteConfig | None = None
    replaced = set(config.replace_models)
    if replaced and not config.merge:
        raise ValueError("--replace-model requires --merge (or merge: true)")
    unknown = sorted(replaced - set(config.models))
    if unknown:
        raise ValueError(
            "--replace-model must name a model in models: " + ", ".join(unknown)
        )

    previous_results: list[RunResult] = []
    if config.merge and (root / "manifest.json").is_file():
        previous_config, previous_results = _load_previous(root, rows)
        existing_models = list(dict.fromkeys(result.model for result in previous_results))
        really_replaced = [
            model
            for model in config.models
            if model in replaced and model in existing_models
        ]
        if really_replaced:
            print("[suite] merge: replacing model(s): " + ", ".join(really_replaced))
        previous_results = [
            result for result in previous_results if result.model not in replaced
        ]
        existing_models = [model for model in existing_models if model not in replaced]
        run_models = [model for model in config.models if model not in existing_models]
        skipped = [model for model in config.models if model in existing_models]
        if skipped:
            print(
                "[suite] merge: keeping already-evaluated model(s): "
                + ", ".join(skipped)
            )
        if run_models:
            print("[suite] merge: evaluating new model(s): " + ", ".join(run_models))
        else:
            print("[suite] merge: no new models; rebuilding the report from disk")
    else:
        run_models = list(config.models)

    factory = model_factory or _default_factory(config)
    results: list[RunResult] = []

    for model_name in run_models:
        with_image = config.with_image_for(model_name)
        prompt_version = config.prompt_for(model_name)
        backend = factory(model_name)
        for run_index in range(1, config.runs + 1):
            seed = None if config.seed is None else int(config.seed) + run_index - 1
            if hasattr(backend, "set_seed"):
                backend.set_seed(seed)
            destination = run_dir(root, config, model_name, run_index)
            predictions_path = be.generate(
                rows,
                out_dir=destination,
                model=backend,
                model_name=model_name,
                with_image=with_image,
                resume=config.resume and model_name not in replaced,
                prompt_version=prompt_version,
                run=run_index,
                meta_extra={
                    "temperature": config.temperature,
                    "top_p": config.top_p,
                    "seed": seed,
                },
            )
            predictions = be.read_predictions(predictions_path)
            evaluation = be.score_predictions(rows, predictions)
            settings = {
                "split": config.split,
                "model": model_name,
                "run": run_index,
                "examples": str(examples),
                "with_image": with_image,
                "types": list(config.types or TYPES),
                "per_type": config.per_type,
                "limit": config.limit,
                "prompt_version": prompt_version,
                "temperature": config.temperature,
                "top_p": config.top_p,
                "seed": seed,
                "max_new_tokens": config.max_new_tokens,
                "predictions": str(predictions_path),
            }
            evaluation["settings"] = settings
            tree_io.write_json(evaluation, destination / "metrics.json")
            (destination / "report.md").write_text(
                be.render_markdown(evaluation, split=config.split, settings=settings),
                encoding="utf-8",
            )
            results.append(RunResult(model_name, run_index, destination, predictions, evaluation))

    if previous_config is not None:
        existing_models = list(dict.fromkeys(result.model for result in previous_results))
        merged_models = list(dict.fromkeys([*config.models, *existing_models]))
        merged_options: dict[str, dict[str, Any]] = {}
        for model_name in existing_models:
            options = dict(previous_config.options(model_name))
            options.setdefault("with_image", previous_config.with_image_for(model_name))
            options.setdefault("prompt", previous_config.prompt_for(model_name))
            merged_options[model_name] = options
        for model_name in run_models:
            merged_options[model_name] = dict(config.options(model_name))
        report_config = replace(
            config,
            models=merged_models,
            model_options=merged_options,
            runs=max(previous_config.runs, config.runs),
            replace_models=[],
        )
        merged_results = [*previous_results, *results]
    else:
        report_config = config
        merged_results = results

    if report_config.replace_models:
        report_config = replace(report_config, replace_models=[])
    order = {model: index for index, model in enumerate(report_config.models)}
    merged_results.sort(
        key=lambda result: (order.get(result.model, len(order)), result.run)
    )
    entries = [_run_entry(result) for result in merged_results]
    entries.sort(key=lambda entry: (order.get(entry["model"], len(order)), entry["run"]))
    manifest = {
        "generated_at": _now(),
        "config": report_config.to_dict(),
        "examples": str(examples),
        "rows": len(rows),
        "output": str(root),
        "runs": entries,
    }
    tree_io.write_json(report_config.to_dict(), root / "suite.json")
    tree_io.write_json(manifest, root / "manifest.json")
    bundle = build_bundle(report_config, rows, merged_results, root, examples=examples)
    galleries: dict[str, str] = {}
    if report_config.gallery:
        galleries = build_galleries(
            report_config,
            root,
            merged_results,
            examples,
            pdf=report_config.gallery_pdf or report_config.pdf,
        )
        bundle["galleries"] = galleries
    pdfs = export_pdfs(report_config, root, rows, bundle, galleries)
    if pdfs:
        bundle["pdfs"] = pdfs
    return bundle


def load_results(
    root: str | Path,
) -> tuple[SuiteConfig, list[dict[str, Any]], list[RunResult], dict]:
    """Re-read a finished suite from disk; used by ``m2w-bench-report``."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found; run m2w-bench-suite first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = SuiteConfig.from_dict(manifest.get("config"))
    examples = Path(manifest.get("examples") or default_examples_path(config))
    rows = select_rows(config, examples)
    results: list[RunResult] = []
    for entry in manifest.get("runs", []):
        directory = Path(entry["dir"])
        predictions = be.read_predictions(directory / "predictions.jsonl")
        evaluation = be.score_predictions(rows, predictions)
        model_name = str(entry.get("model"))
        settings = config.to_dict() | {
            "model": model_name,
            "run": entry.get("run"),
            "with_image": config.with_image_for(model_name),
            "prompt_version": config.prompt_for(model_name),
        }
        entry_settings = entry.get("settings")
        if isinstance(entry_settings, dict):
            settings.update(entry_settings)
            settings.update({"model": model_name, "run": entry.get("run")})
        evaluation["settings"] = settings
        results.append(
            RunResult(
                model=str(entry.get("model")),
                run=int(entry.get("run") or 1),
                out_dir=directory,
                predictions=predictions,
                evaluation=evaluation,
            )
        )
    return config, rows, results, manifest


def _load_previous(
    root: Path, rows: list[dict[str, Any]]
) -> tuple[SuiteConfig, list[RunResult]]:
    """Load the models already in ``root``, refusing a different row set."""
    previous_config, previous_rows, previous_results, _ = load_results(root)
    if _row_ids(previous_rows) != _row_ids(rows):
        raise ValueError(
            "cannot merge: the existing gallery was evaluated on a different row set. "
            "Use a new --out-dir, or match split/types/per_type/limit."
        )
    return previous_config, previous_results


# --------------------------------------------------------------------------- #
# Report data
# --------------------------------------------------------------------------- #
def build_bundle(
    config: SuiteConfig,
    rows: list[dict[str, Any]],
    results: list[RunResult],
    root: Path,
    *,
    examples: str | Path | None = None,
) -> dict[str, Any]:
    """Score the individual runs, build both consensus views, write every report."""
    by_model: dict[str, list[RunResult]] = defaultdict(list)
    for result in results:
        by_model[result.model].append(result)
    global_summaries = [
        aggregate_model(sorted(group, key=lambda item: item.run))
        for group in by_model.values()
    ]

    self_consensus: dict[str, dict[str, Any]] = {}
    if config.combine == "consensus":
        for model_name, group in by_model.items():
            predictions, details = consensus_predictions(
                rows, group, model=model_name, threshold=config.vote_threshold
            )
            evaluation = be.score_predictions(rows, predictions)
            evaluation["settings"] = config.to_dict() | {
                "model": model_name,
                "combine": "self-consistency",
            }
            destination = root / "consensus" / slugify(model_name)
            destination.mkdir(parents=True, exist_ok=True)
            prediction_rows = _prediction_rows(rows, predictions)
            tree_io.write_jsonl(prediction_rows, destination / "predictions.jsonl")
            tree_io.write_json(evaluation, destination / "metrics.json")
            self_consensus[model_name] = {
                "summary": summary_from_evaluation(
                    f"{model_name} (self-consistency)", evaluation, runs=len(group)
                ),
                "evaluation": evaluation,
                "details": details,
            }

    if config.combine == "consensus":
        all_predictions, all_details = consensus_predictions(
            rows, results, threshold=config.vote_threshold
        )
        all_evaluation = be.score_predictions(rows, all_predictions)
        all_evaluation["settings"] = config.to_dict() | {
            "model": "ALL",
            "combine": "consensus",
        }
        all_dir = root / "consensus" / "all"
        all_dir.mkdir(parents=True, exist_ok=True)
        tree_io.write_jsonl(
            _prediction_rows(rows, all_predictions), all_dir / "predictions.jsonl"
        )
        tree_io.write_json(all_evaluation, all_dir / "metrics.json")
        all_summary = summary_from_evaluation(
            "ALL (consensus)", all_evaluation, runs=len(results)
        )
        all_summary["warnings"] = all_evaluation.get("warnings", [])
        agreement = agreement_stats(all_details)
    else:
        all_details = {}
        all_evaluation = {
            "rows": len(rows),
            "totals": {},
            "by_type": {},
            "by_track": {},
            "warnings": ["combine=none: consensus was skipped; use the per-run tables"],
        }
        all_summary = aggregate_model(results)
        all_summary["model"] = "ALL (mean over runs)"
        all_summary["warnings"] = all_evaluation["warnings"]
        agreement = agreement_stats({})
    report_md = render_markdown(
        config,
        rows,
        results,
        global_summaries,
        self_consensus,
        all_summary,
        all_evaluation,
        all_details,
        agreement,
    )
    report_html = render_html(
        config,
        rows,
        results,
        global_summaries,
        self_consensus,
        all_summary,
        all_details,
        agreement,
    )
    (root / "report.md").write_text(report_md, encoding="utf-8")
    (root / "report.html").write_text(report_html, encoding="utf-8")
    write_csv(root / "report.csv", results, global_summaries, self_consensus, all_summary)

    print_report_summary(root, global_summaries, self_consensus, all_summary, agreement)
    return {
        "output": str(root),
        "rows": len(rows),
        "results": results,
        "models": global_summaries,
        "self_consensus": self_consensus,
        "combined": all_summary,
        "combined_evaluation": all_evaluation,
        "details": all_details,
        "agreement": agreement,
        "report_md": str(root / "report.md"),
        "report_html": str(root / "report.html"),
        "report_csv": str(root / "report.csv"),
        "examples": str(examples or default_examples_path(config)),
    }


def build_galleries(
    config: SuiteConfig,
    root: Path,
    results: list[RunResult],
    examples: str | Path,
    *,
    per_type: int | None = None,
    pdf: bool = False,
) -> dict[str, str]:
    """Render image galleries from the suite's predictions; returns label -> path."""
    from mind2web_vqg.treevqg import visualize as viz

    limit = config.gallery_per_type if per_type is None else per_type
    source = Path(examples)
    source_rows = tree_io.read_jsonl(source)
    stats_source = source.with_name("stats.json")
    stats_path = stats_source if stats_source.is_file() else None
    grouped: dict[str, list[RunResult]] = defaultdict(list)
    for result in results:
        grouped[result.model].append(result)

    galleries: dict[str, str] = {}

    def render(label: str, destination: Path, predictions: Path, metrics: Path, title: str) -> None:
        if not predictions.is_file():
            print(f"[suite] gallery ({label}): no predictions, skipped")
            return
        predicted_ids = {str(row_id) for row_id in be.read_predictions(predictions)}
        selected = [row for row in source_rows if str(row.get("id")) in predicted_ids]
        if not selected:
            print(f"[suite] gallery ({label}): no matching rows, skipped")
            return
        destination.mkdir(parents=True, exist_ok=True)
        mini = destination / "examples.jsonl"
        tree_io.write_jsonl(selected, mini)
        viz.visualize(
            mini,
            out_dir=destination,
            per_type=limit,
            title=title,
            stats_path=stats_path,
            predictions_path=predictions,
            metrics_path=metrics,
            crop=True,
            pdf=pdf,
        )
        galleries[label] = str(destination / "gallery.html")
        print(f"[suite] gallery ({label}) -> {galleries[label]}")
        if pdf:
            print(f"[suite] gallery PDF ({label}) -> {destination / 'gallery.pdf'}")

    if config.combine == "consensus":
        consensus_all = root / "consensus" / "all"
        render(
            "all",
            root / "galleries" / "all",
            consensus_all / "predictions.jsonl",
            consensus_all / "metrics.json",
            f"ALL consensus — {config.split}",
        )

    for model, group in grouped.items():
        latest = max(group, key=lambda item: item.run)
        predictions = latest.out_dir / "predictions.jsonl"
        metrics = latest.out_dir / "metrics.json"
        title = f"{model} — {config.split}"
        if config.combine == "consensus":
            consensus = root / "consensus" / slugify(model)
            if (consensus / "predictions.jsonl").is_file():
                predictions = consensus / "predictions.jsonl"
                metrics = consensus / "metrics.json"
                title = f"{model} (self-consistency) — {config.split}"
        render(
            model,
            root / "galleries" / slugify(model),
            predictions,
            metrics,
            title,
        )

    return galleries


def build_report_pdf(
    config: SuiteConfig,
    root: Path,
    rows: list[dict[str, Any]],
    report_html: str | Path,
) -> Path:
    """Export the self-contained suite report to ``report.pdf``."""
    from mind2web_vqg.treevqg import visualize as viz

    destination = root / "report.pdf"
    _, engine = viz.export_pdf(
        Path(report_html),
        destination,
        rows=rows,
        out_dir=root,
        title=f"TreeVQG-Bench — {config.split}",
    )
    print(f"[suite] report PDF -> {destination} ({engine})")
    return destination


def merge_pdfs(paths: list[Path], destination: Path) -> Path:
    """Concatenate PDFs in order; used for the combined report."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    for path in paths:
        writer.append(str(path))
    with destination.open("wb") as handle:
        writer.write(handle)
    writer.close()
    print(f"[suite] combined PDF -> {destination}")
    return destination


def export_pdfs(
    config: SuiteConfig,
    root: Path,
    rows: list[dict[str, Any]],
    bundle: dict[str, Any],
    galleries: dict[str, str],
) -> dict[str, str]:
    """Build ``report.pdf`` and, when galleries exist, ``report_full.pdf``."""
    if not config.pdf:
        return {}
    report_pdf = build_report_pdf(config, root, rows, bundle["report_html"])
    result = {"report": str(report_pdf)}
    pdfs = [report_pdf]
    for html_path in galleries.values():
        pdf = Path(html_path).with_suffix(".pdf")
        if pdf.is_file():
            pdfs.append(pdf)
    if len(pdfs) > 1:
        full = merge_pdfs(pdfs, root / "report_full.pdf")
        result["full"] = str(full)
    return result


def _prediction_rows(
    rows: list[dict[str, Any]], predictions: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    return [predictions[str(row.get("id"))] for row in rows if str(row.get("id")) in predictions]


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def _metric_cells(summary: dict[str, Any]) -> list[str]:
    cells = []
    for metric in METRICS:
        stats = summary["metrics"].get(metric, {"mean": 0.0, "std": 0.0})
        cells.append(_fmt(float(stats.get("mean") or 0.0), float(stats.get("std") or 0.0)))
    return cells


def _model_rows(
    config: SuiteConfig, results: list[RunResult]
) -> list[list[str]]:
    """One row per model, including the condition it was evaluated under."""
    counts: dict[str, int] = defaultdict(int)
    for result in results:
        counts[result.model] += 1
    models = list(dict.fromkeys([*config.models, *(result.model for result in results)]))
    return [
        [
            model,
            str(counts.get(model, 0)),
            "yes" if config.with_image_for(model) else "no",
            config.prompt_for(model),
        ]
        for model in models
    ]


def _leaderboard_rows(
    global_summaries: list[dict[str, Any]],
    self_consensus: dict[str, dict[str, Any]],
    all_summary: dict[str, Any],
) -> list[tuple[str, int, int, list[str]]]:
    rows = [
        (summary["model"], summary["runs"], summary["n"], _metric_cells(summary))
        for summary in global_summaries
    ]
    for entry in self_consensus.values():
        summary = entry["summary"]
        rows.append(
            (summary["model"], summary["runs"], summary["n"], _metric_cells(summary))
        )
    rows.append(
        (all_summary["model"], all_summary["runs"], all_summary["n"], _metric_cells(all_summary))
    )
    return rows


def render_markdown(
    config: SuiteConfig,
    rows: list[dict[str, Any]],
    results: list[RunResult],
    global_summaries: list[dict[str, Any]],
    self_consensus: dict[str, dict[str, Any]],
    all_summary: dict[str, Any],
    all_evaluation: dict[str, Any],
    details: dict[str, dict[str, Any]],
    agreement: dict[str, Any],
) -> str:
    header = ["scope", "runs", "n", *METRICS]
    lines = [
        f"# TreeVQG-Bench suite — `{config.split}`",
        "",
        f"- rows: **{len(rows)}** · models: **{len(config.models)}** · "
        f"runs/model: **{config.runs}** · default prompt: **{config.prompt}**",
        f"- default screenshot: {'yes' if config.with_image else 'no'} · "
        f"temperature: {config.temperature} · combine: {config.combine}",
        f"- generated: {_now()}",
        "",
        "## Models",
        "",
        "| model | runs | screenshot | prompt |",
        "| --- | ---: | :---: | --- |",
    ]
    for model, runs, screenshot, prompt in _model_rows(config, results):
        lines.append(f"| `{model}` | {runs} | {screenshot} | `{prompt}` |")
    lines += [
        "",
        "## Leaderboard (mean ± std across runs)",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---", "---:", "---:"] + ["---:"] * len(METRICS)) + " |",
    ]
    for name, runs, n, cells in _leaderboard_rows(global_summaries, self_consensus, all_summary):
        lines.append(f"| `{name}` | {runs} | {n} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Agreement (cross-model consensus)",
        "",
        f"- rows with >1 candidate: **{agreement['rows']}**",
        f"- mean support of the winning cluster: **{agreement['mean_support']:.2f}**",
        f"- full agreement: **{agreement['full_agreement']:.2f}** · "
        f"at least two votes agree: **{agreement['any_agreement']:.2f}** · "
        f"split vote: **{agreement['split_vote']:.2f}**",
        "",
        "## Per type (mean over runs)",
        "",
        "| scope | type | n | asks | shape | referent | leak | token F1 | ROUGE-L |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in global_summaries:
        for kind, block in summary["by_type"].items():
            cells = [_fmt(block["metrics"][metric]["mean"]) for metric in METRICS]
            lines.append(
                f"| `{summary['model']}` | `{kind}` | {block['n']} | " + " | ".join(cells) + " |"
            )
    for kind, block in all_summary["by_type"].items():
        cells = [_fmt(block["metrics"][metric]["mean"]) for metric in METRICS]
        lines.append(f"| `ALL` | `{kind}` | {block['n']} | " + " | ".join(cells) + " |")

    lines += ["", "## Disagreements (sample)", ""]
    disagreements = _top_disagreements(rows, details, limit=12)
    if not disagreements:
        lines.append("- none: every row had a single consensus cluster")
    for row, detail in disagreements:
        lines.append(
            f"### `{row.get('type')}` · `{row.get('id')}` · "
            f"support {detail['support']:.2f} ({detail['n_candidates']} votes, "
            f"{detail['n_clusters']} clusters)"
        )
        lines.append("")
        lines.append(f"- gold: {row.get('question')}")
        for index, group in enumerate(detail.get("groups", []), start=1):
            lines.append(f"- cluster {index} ({len(group)}):")
            for candidate in group:
                lines.append(
                    f"  - `{candidate['model']}` run {candidate['run']}: "
                    f"{candidate['prediction']}"
                )
        lines.append("")

    warning_lines = [f"- {warning}" for warning in all_evaluation.get("warnings", [])]
    lines += [
        "## Warnings",
        "",
        *(warning_lines or ["- none"]),
        "",
        "## Files",
        "",
        "- `runs/<model>/<prompt>-runNN/` — raw predictions + metrics for every run",
        "- `consensus/<model>/` — self-consistency of one model's runs",
        "- `consensus/all/` — cross-model consensus",
        "- `report.html` — the same report, ready to open/print",
        "- `report.csv` — one row per scope/type for plotting or a spreadsheet",
        "",
        "## How to read",
        "",
        "- `asks` must be ~1; below that the run is invalid, not just weak.",
        "- `shape` = the question has the form its type asks for.",
        "- `referent` = the gold question's named control/section also appears in the output.",
        "- `leak` = the generated question contains the gold answer; **lower is better**.",
        "- `F1`/`ROUGE-L` compare wording with one template: useful for regressions, "
        "not the headline.",
        "- `support` = share of all votes in the winning cluster (1.0 = unanimous).",
        "",
    ]
    return "\n".join(lines)


def _top_disagreements(
    rows: list[dict[str, Any]], details: dict[str, dict[str, Any]], *, limit: int
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pairs = []
    for row in rows:
        detail = details.get(str(row.get("id"))) or {}
        if detail.get("n_candidates", 0) > 1 and detail.get("n_clusters", 0) > 1:
            pairs.append((row, detail))
    pairs.sort(key=lambda pair: (float(pair[1].get("support") or 0.0), -pair[1]["n_candidates"]))
    return pairs[:limit]


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _bar(value: float, *, lower_is_better: bool = False) -> str:
    value = max(0.0, min(1.0, float(value)))
    good = value <= 0.2 if lower_is_better else value >= 0.7
    warn = value <= 0.4 if lower_is_better else value >= 0.4
    color = "#2e7d32" if good else ("#ef6c00" if warn else "#c62828")
    return (
        f'<div class="bar"><span style="width:{value * 100:.0f}%;background:{color}"></span></div>'
        f'<small>{value:.2f}</small>'
    )


def _html_table(headers: list[str], rows: list[list[str]], *, bars: set[str] | None = None) -> str:
    bars = bars or set()
    head = "".join(f"<th>{_esc(header)}</th>" for header in headers)
    body = []
    for row in rows:
        cells = []
        for header, cell in zip(headers, row, strict=False):
            rendered = _esc(cell)
            if header in bars:
                try:
                    rendered = _bar(float(cell))
                except ValueError:
                    rendered = _esc(cell)
            cells.append(f"<td>{rendered}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def render_html(
    config: SuiteConfig,
    rows: list[dict[str, Any]],
    results: list[RunResult],
    global_summaries: list[dict[str, Any]],
    self_consensus: dict[str, dict[str, Any]],
    all_summary: dict[str, Any],
    details: dict[str, dict[str, Any]],
    agreement: dict[str, Any],
) -> str:
    headers = ["scope", "runs", "n", *METRICS]
    table_rows = [
        [name, str(runs), str(n), *cells]
        for name, runs, n, cells in _leaderboard_rows(global_summaries, self_consensus, all_summary)
    ]
    leaderboard = _html_table(
        headers,
        table_rows,
        bars={"asks_rate", "shape_ok_rate", "referent_coverage", "answer_leak"},
    )
    models_table = _html_table(
        ["model", "runs", "screenshot", "prompt"],
        _model_rows(config, results),
    )

    type_rows: list[list[str]] = []
    for summary in global_summaries:
        for kind, block in summary["by_type"].items():
            type_rows.append(
                [summary["model"], kind, str(block["n"])]
                + [_fmt(block["metrics"][metric]["mean"]) for metric in METRICS]
            )
    for kind, block in all_summary["by_type"].items():
        type_rows.append(
            ["ALL (consensus)", kind, str(block["n"])]
            + [_fmt(block["metrics"][metric]["mean"]) for metric in METRICS]
        )
    per_type = _html_table(["scope", "type", "n", *METRICS], type_rows)

    disagreement_html = []
    for row, detail in _top_disagreements(rows, details, limit=30):
        groups = []
        for index, group in enumerate(detail.get("groups", []), start=1):
            items = "".join(
                f'<li><code>{_esc(candidate["model"])}</code> · run {candidate["run"]}: '
                f'{_esc(candidate["prediction"])}</li>'
                for candidate in group
            )
            groups.append(
                f'<div class="cluster"><b>cluster {index}</b> '
                f"({len(group)})<ul>{items}</ul></div>"
            )
        disagreement_html.append(
            f'<div class="card"><div class="meta"><code>{_esc(row.get("type"))}</code> · '
            f'<code>{_esc(row.get("id"))}</code> · support {detail["support"]:.2f} · '
            f'{detail["n_candidates"]} votes / {detail["n_clusters"]} clusters</div>'
            f'<div class="gold"><b>gold:</b> {_esc(row.get("question"))}</div>'
            f'{"".join(groups)}</div>'
        )

    warnings = "".join(f"<li>{_esc(warning)}</li>" for warning in all_summary.get("warnings", []))
    if not warnings:
        warnings = "<li>none</li>"
    metric_cards = "".join(
        f'<div class="stat"><div class="k">{_esc(metric)}</div>'
        f'{_bar(all_summary["metrics"][metric]["mean"], lower_is_better=metric in LOWER_IS_BETTER)}'
        f"</div>"
        for metric in METRICS
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TreeVQG-Bench suite — {_esc(config.split)}</title>
<style>
:root {{ color-scheme: light; }}
body {{ font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
       margin: 0 auto; max-width: 1400px; padding: 24px; color: #1b1f24; background: #f6f7f9; }}
h1, h2 {{ margin: 28px 0 12px; }}
h1 {{ font-size: 1.65rem; }}
.meta {{ color: #57606a; font-size: .9rem; }}
.summary {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(150px,1fr)); gap: 12px; }}
.stat, .card {{ background: #fff; border: 1px solid #d8dee4; border-radius: 10px; padding: 12px; }}
.stat .k {{ font-size: .8rem; color: #57606a; margin-bottom: 6px; }}
.bar {{ height: 10px; background: #eaeef2; border-radius: 6px; overflow: hidden; margin: 4px 0; }}
.bar span {{ display: block; height: 100%; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; border: 1px solid #d8dee4;
         border-radius: 10px; overflow: hidden; font-size: .88rem; }}
th, td {{ padding: 8px 9px; border-bottom: 1px solid #eaeef2; text-align: right; }}
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
thead th {{ background: #f0f3f6; position: sticky; top: 0; }}
tr:hover td {{ background: #fafbfc; }}
code {{ background: #eff2f5; padding: 1px 5px; border-radius: 5px; }}
details {{ margin: 12px 0; }}
summary {{ cursor: pointer; font-weight: 600; }}
.card {{ margin: 10px 0; }}
.gold {{ margin: 8px 0; color: #57606a; }}
.cluster {{ margin: 6px 0 6px 12px; }}
.cluster ul {{ margin: 4px 0 4px 18px; }}
footer {{ margin-top: 32px; color: #57606a; font-size: .85rem; }}
</style></head>
<body>
<h1>TreeVQG-Bench suite</h1>
<div class="meta">split <code>{_esc(config.split)}</code> · rows <b>{len(rows)}</b> ·
models <b>{len(config.models)}</b> · runs/model <b>{config.runs}</b> ·
default prompt <b>{_esc(config.prompt)}</b> ·
default screenshot <b>{'yes' if config.with_image else 'no'}</b> ·
temperature <b>{config.temperature}</b> ·
combine <b>{_esc(config.combine)}</b></div>
<div class="meta">generated {_esc(_now())}</div>

<h2>Models</h2>
{models_table}

<h2>Combined model</h2>
<div class="summary">{metric_cards}</div>

<h2>Leaderboard</h2>
{leaderboard}

<h2>Agreement</h2>
<div class="summary">
<div class="stat"><div class="k">rows with &gt;1 candidate</div><b>{agreement['rows']}</b></div>
<div class="stat"><div class="k">mean support</div><b>{agreement['mean_support']:.2f}</b></div>
<div class="stat"><div class="k">full agreement</div><b>{agreement['full_agreement']:.2f}</b></div>
<div class="stat"><div class="k">any agreement</div><b>{agreement['any_agreement']:.2f}</b></div>
<div class="stat"><div class="k">split vote</div><b>{agreement['split_vote']:.2f}</b></div>
</div>

<h2>Per-type detail</h2>
<details open><summary>Show table</summary>{per_type}</details>

<h2>Disagreements</h2>
{''.join(disagreement_html) or '<p>Every row had a single consensus cluster.</p>'}

<h2>Warnings</h2>
<ul>{warnings}</ul>

<footer>Open <code>report.csv</code> for plotting, or rerun the report with
<code>uv run m2w-bench-report --out-dir &lt;this folder&gt;</code>.</footer>
</body></html>
"""


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def write_csv(
    path: str | Path,
    results: list[RunResult],
    global_summaries: list[dict[str, Any]],
    self_consensus: dict[str, dict[str, Any]],
    all_summary: dict[str, Any],
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["scope", "model", "run", "type", "n", *METRICS]
    with open(destination, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for kind in [None, *TYPES]:
                if kind and kind not in result.evaluation.get("by_type", {}):
                    continue
                block = (
                    result.evaluation["by_type"][kind]
                    if kind
                    else result.evaluation.get("totals", {})
                )
                writer.writerow(
                    {
                        "scope": "run",
                        "model": result.model,
                        "run": result.run,
                        "type": kind or "ALL",
                        "n": block.get("n", 0),
                        **{metric: block.get(metric, 0.0) for metric in METRICS},
                    }
                )
        summaries = [
            *global_summaries,
            *(entry["summary"] for entry in self_consensus.values()),
            all_summary,
        ]
        for summary in summaries:
            for kind in [None, *TYPES]:
                block = summary["by_type"].get(kind) if kind else None
                if kind and not block:
                    continue
                metrics = block["metrics"] if block else summary["metrics"]
                writer.writerow(
                    {
                        "scope": "summary",
                        "model": summary["model"],
                        "run": summary["runs"],
                        "type": kind or "ALL",
                        "n": block["n"] if block else summary["n"],
                        **{metric: metrics[metric]["mean"] for metric in METRICS},
                    }
                )
    return destination


# --------------------------------------------------------------------------- #
# Console
# --------------------------------------------------------------------------- #
def print_report_summary(
    root: Path,
    global_summaries: list[dict[str, Any]],
    self_consensus: dict[str, dict[str, Any]],
    all_summary: dict[str, Any],
    agreement: dict[str, Any],
) -> None:
    print(f"[suite] output: {root}")
    print(
        f"{'scope':42s} {'runs':>4s} {'n':>4s} {'asks':>5s} "
        f"{'shape':>5s} {'leak':>5s} {'F1':>5s}"
    )
    rows = [
        (summary["model"], summary["runs"], summary["n"], summary["metrics"])
        for summary in global_summaries
    ]
    for entry in self_consensus.values():
        summary = entry["summary"]
        rows.append((summary["model"], summary["runs"], summary["n"], summary["metrics"]))
    rows.append(
        (all_summary["model"], all_summary["runs"], all_summary["n"], all_summary["metrics"])
    )
    for name, runs, n, metrics in rows:
        print(
            f"{name:42s} {runs:4d} {n:4d} {metrics['asks_rate']['mean']:5.2f} "
            f"{metrics['shape_ok_rate']['mean']:5.2f} {metrics['answer_leak']['mean']:5.2f} "
            f"{metrics['token_f1']['mean']:5.2f}"
        )
    print(
        f"[suite] agreement: support {agreement['mean_support']:.2f} | "
        f"full {agreement['full_agreement']:.2f} | any {agreement['any_agreement']:.2f}"
    )
    print(f"[suite] report -> {root / 'report.html'}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _config_from_args(args: argparse.Namespace) -> SuiteConfig:
    base = SuiteConfig()
    if args.config:
        import yaml

        data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        base = SuiteConfig.from_dict(data)
    overrides: dict[str, Any] = {}
    models = args.models or args.model or []
    if models:
        overrides["models"] = models
    for key in (
        "runs",
        "split",
        "examples",
        "types",
        "per_type",
        "limit",
        "with_image",
        "prompt",
        "temperature",
        "top_p",
        "seed",
        "max_new_tokens",
        "load_in_4bit",
        "max_pixels",
        "combine",
        "vote_threshold",
        "merge",
        "replace_models",
        "out_dir",
        "name",
        "gallery",
        "gallery_per_type",
        "gallery_pdf",
        "pdf",
    ):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    if args.no_resume:
        overrides["resume"] = False
    if args.quick:
        overrides.setdefault("per_type", 3)
        overrides.setdefault("runs", 1)
    return replace(base, **overrides)


def main(argv: list[str] | None = None) -> int:
    ensure_utf8()
    parser = argparse.ArgumentParser(
        description="Run several models × several samples on TreeVQG-Bench and combine them."
    )
    parser.add_argument(
        "--config", default=None, help="YAML suite config (configs/bench_suite.yaml)"
    )
    parser.add_argument(
        "--model", action="append", default=None, help="one model; repeat --model for more"
    )
    parser.add_argument("--models", nargs="+", default=None, help="space-separated model list")
    parser.add_argument("--runs", type=int, default=None, help="samples per model")
    parser.add_argument("--split", default=None)
    parser.add_argument("--examples", default=None)
    parser.add_argument("--types", nargs="+", default=None, choices=list(TYPES))
    parser.add_argument("--per-type", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--with-image", action="store_true", default=None)
    parser.add_argument("--prompt", default=None, choices=list(be.PROMPT_VERSIONS))
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--load-in-4bit", action="store_true", default=None)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--combine", default=None, choices=["consensus", "none"])
    parser.add_argument("--vote-threshold", type=float, default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--merge",
        dest="merge",
        action="store_true",
        default=None,
        help="keep models already in --out-dir and only evaluate the new ones",
    )
    parser.add_argument(
        "--no-merge",
        dest="merge",
        action="store_false",
        help="re-evaluate every model and overwrite the gallery",
    )
    parser.add_argument(
        "--replace-model",
        dest="replace_models",
        action="append",
        default=None,
        metavar="MODEL",
        help="with --merge, re-evaluate this model and replace its old runs",
    )
    parser.add_argument("--quick", action="store_true", help="per-type 3, runs 1")
    parser.add_argument(
        "--gallery",
        dest="gallery",
        action="store_true",
        default=None,
        help="also render image galleries per model (and consensus/all)",
    )
    parser.add_argument(
        "--no-gallery",
        dest="gallery",
        action="store_false",
        help="skip image galleries",
    )
    parser.add_argument(
        "--gallery-per-type",
        type=int,
        default=None,
        help="rows per type in each gallery (default: 3)",
    )
    parser.add_argument(
        "--gallery-pdf",
        action="store_true",
        default=None,
        help="also export gallery.pdf next to each gallery",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        default=None,
        help="export report.pdf, plus report_full.pdf with galleries",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan, load no model")
    parser.add_argument("--open", action="store_true", help="open report.html when done")
    args = parser.parse_args(argv)

    config = _config_from_args(args)
    result = run_suite(config, dry_run=args.dry_run)
    if args.open and not args.dry_run:
        open_report(result["report_html"])
        galleries = result.get("galleries") or {}
        if galleries:
            open_report(galleries.get("all") or next(iter(galleries.values())))
    return 0


def report_main(argv: list[str] | None = None) -> int:
    """``m2w-bench-report``: rebuild the report from an existing suite folder."""
    ensure_utf8()
    parser = argparse.ArgumentParser(description="Rebuild a TreeVQG-Bench suite report.")
    parser.add_argument("--out-dir", required=True, help="suite output folder")
    parser.add_argument("--examples", default=None, help="override the bench examples.jsonl")
    parser.add_argument(
        "--gallery",
        action="store_true",
        help="also re-render galleries/<model>/gallery.html (images + predictions)",
    )
    parser.add_argument("--gallery-per-type", type=int, default=None)
    parser.add_argument(
        "--gallery-pdf",
        action="store_true",
        help="also export gallery.pdf next to each gallery",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="export report.pdf, plus report_full.pdf with galleries",
    )
    parser.add_argument(
        "--open", action="store_true", help="open report.html (and the first gallery)"
    )
    args = parser.parse_args(argv)
    root = Path(args.out_dir)
    config, rows, results, manifest = load_results(root)
    examples = args.examples or manifest.get("examples") or default_examples_path(config)
    if args.examples:
        rows = select_rows(config, args.examples)
        for result in results:
            result.evaluation = be.score_predictions(rows, result.predictions)
    bundle = build_bundle(config, rows, results, root, examples=examples)
    galleries: dict[str, str] = {}
    if args.gallery:
        galleries = build_galleries(
            config,
            root,
            results,
            examples,
            per_type=args.gallery_per_type,
            pdf=args.gallery_pdf or args.pdf,
        )
    if args.pdf:
        export_pdfs(replace(config, pdf=True), root, rows, bundle, galleries)
    if args.open:
        open_report(bundle["report_html"])
        if galleries:
            open_report(galleries.get("all") or next(iter(galleries.values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
