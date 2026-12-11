"""Tests for the multi-model / multi-run suite (no model, no GPU, no dataset)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mind2web_vqg.treevqg import bench_eval as be
from mind2web_vqg.treevqg.suite import (
    Candidate,
    SuiteConfig,
    agreement_stats,
    cluster_candidates,
    combine_candidates,
    consensus_predictions,
    load_results,
    run_suite,
    similarity,
)

CONDITION = (
    "You are building ONE question about the web page shown by the UI tree below. "
    "The node marked with * is the element the question must be about. "
    "Output only the question.\n\n"
    "User's task: add the cheapest item to the cart.\n\n"
    "UI tree (the node marked with * is what the question is about):\n"
    "  - <main> main\n"
    '    - <div> card "Recommended"\n'
    '      - <button> button "Add" *'
)


def _row(row_id: str, kind: str = "container_membership") -> dict[str, Any]:
    return {
        "id": row_id,
        "type": kind,
        "condition": CONDITION,
        "input": "Task: add the cheapest item.\nQuestion:",
        "question": 'Which section of the page contains the "Add" button?',
        "answer": "Recommended",
        "image": None,
        "image_size": [1280, 2000],
        "referents": [
            {
                "node": 3,
                "kind": "anchor",
                "tag": "button",
                "role": "button",
                "label": "Add",
                "bbox": [10, 10, 80, 30],
                "line": '<button> button "Add"',
                "path": ['<html> document', '<body> body', '<main> main', '<button> button "Add"'],
            },
            {
                "node": 2,
                "kind": "container",
                "tag": "div",
                "role": "card",
                "label": "Recommended",
                "bbox": [0, 0, 200, 100],
                "line": '<div> card "Recommended"',
                "path": ['<html> document', '<body> body', '<div> card "Recommended"'],
            },
        ],
        "meta": {"requires_tree": True, "website": "shop.example", "task": "add the cheapest item"},
    }


class FakeModel:
    """A deterministic stand-in that does not import torch."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seeds: list[int | None] = []

    def set_seed(self, seed: int | None) -> None:
        self.seeds.append(seed)

    def generate(self, prompt: str, image: Any = None) -> str:
        return self.reply


# --------------------------------------------------------------------------- #
# Prompt v2
# --------------------------------------------------------------------------- #
def test_prompt_v2_explains_the_tree_and_adds_structural_evidence() -> None:
    prompt = be.build_prompt(_row("a:0"))
    assert "How to read the UI tree" in prompt
    assert "Structural evidence from the tree" in prompt
    assert 'path: <html> document > <body> body' in prompt
    assert be.ANSWER_CONTRACTS["container_membership"] in prompt
    # the original condition stays last, so the * marker is the final token
    assert prompt.endswith("*")


def test_prompt_v2_does_not_repeat_a_focus_block_already_in_the_condition() -> None:
    row = _row("a:0")
    row["condition"] = CONDITION.replace(
        "User's task:",
        'Structural evidence from the tree:\n- target: <button> button "Add"\n\n'
        "User's task:",
    )
    prompt = be.build_prompt(row)
    assert prompt.count("Structural evidence from the tree:") == 1


def test_prompt_v1_stays_flat() -> None:
    prompt = be.build_prompt(_row("a:0"), prompt_version="v1")
    assert "How to read the UI tree" not in prompt
    assert be.TYPE_PROMPTS["container_membership"] in prompt


# --------------------------------------------------------------------------- #
# Consensus
# --------------------------------------------------------------------------- #
def test_similarity_is_token_jaccard() -> None:
    assert similarity("Which section contains the Add button?", "Which section holds Add?") > 0
    assert similarity("Which section contains Add?", "Where is the search field?") == 0.0


def test_cluster_candidates_groups_near_duplicates() -> None:
    candidates = [
        Candidate("a", 1, "Which section contains the Add button?"),
        Candidate("a", 2, "Which section holds the Add button?"),
        Candidate("b", 1, "What text is shown on the link?"),
    ]
    clusters = cluster_candidates(candidates, threshold=0.5)
    assert sorted(len(cluster) for cluster in clusters) == [1, 2]


def test_combine_candidates_picks_the_majority_cluster() -> None:
    candidates = [
        Candidate("a", 1, "Which section contains the Add button?"),
        Candidate("a", 2, "Which section holds the Add button?"),
        Candidate("b", 1, "Which section has the Add button?"),
        Candidate("b", 2, "What text is written on the Add button?"),
    ]
    record, detail = combine_candidates(candidates, threshold=0.5)
    assert record is not None
    assert record["support"] == 0.75
    assert record["n_candidates"] == 4
    assert detail["cluster_sizes"][0] == 3
    assert "Add" in record["prediction"]


def test_combine_candidates_handles_no_votes() -> None:
    record, detail = combine_candidates([])
    assert record is None
    assert detail["n_candidates"] == 0


def test_consensus_predictions_are_keyed_by_row_id() -> None:
    rows = [_row("a:0"), _row("a:1", kind="target_label")]
    model = "fake"
    results = [
        _run_result(
            model, 1, {"a:0": "Which section contains Add?", "a:1": "What text is on Add?"}
        ),
        _run_result(
            model, 2, {"a:0": "Which section holds Add?", "a:1": "What label is on Add?"}
        ),
    ]
    predictions, details = consensus_predictions(rows, results, threshold=0.5)
    assert set(predictions) == {"a:0", "a:1"}
    assert predictions["a:0"]["support"] == 1.0
    assert details["a:0"]["n_candidates"] == 2


def _run_result(model: str, run: int, predictions: dict[str, str]) -> Any:
    from mind2web_vqg.treevqg.suite import RunResult

    return RunResult(
        model=model,
        run=run,
        out_dir=Path("."),
        predictions={key: {"prediction": value} for key, value in predictions.items()},
        evaluation={},
    )


def test_agreement_stats_summarise_support() -> None:
    details = {
        "a": {"n_candidates": 3, "support": 1.0, "cluster_sizes": [3]},
        "b": {"n_candidates": 3, "support": 0.67, "cluster_sizes": [2, 1]},
        "c": {"n_candidates": 1, "support": 1.0, "cluster_sizes": [1]},
    }
    stats = agreement_stats(details)
    assert stats["rows"] == 2  # single-candidate rows are not informative
    assert stats["full_agreement"] == 0.5
    assert stats["any_agreement"] == 1.0


# --------------------------------------------------------------------------- #
# End-to-end with fake backends
# --------------------------------------------------------------------------- #
def test_run_suite_writes_reports_and_consensus(tmp_path: Path) -> None:
    examples = tmp_path / "examples.jsonl"
    rows = [_row("a:0"), _row("a:1", kind="target_label")]
    examples.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    config = SuiteConfig(
        models=["fake/a", "fake/b"],
        runs=2,
        examples=str(examples),
        out_dir=str(tmp_path / "suite"),
        per_type=None,
        types=None,
        temperature=0.7,
        seed=7,
        combine="consensus",
    )
    replies = {
        "fake/a": "Which section contains the Add button?",
        "fake/b": 'What text is written on the "Add" button?',
    }
    bundle = run_suite(config, model_factory=lambda name: FakeModel(replies[name]))

    root = Path(bundle["output"])
    assert (root / "manifest.json").is_file()
    assert (root / "suite.json").is_file()
    assert (root / "report.md").is_file()
    assert (root / "report.html").is_file()
    assert (root / "report.csv").is_file()
    assert (root / "consensus" / "all" / "predictions.jsonl").is_file()
    assert (root / "consensus" / "fake_a" / "metrics.json").is_file()
    assert len(bundle["results"]) == 4

    html = (root / "report.html").read_text(encoding="utf-8")
    assert "TreeVQG-Bench suite" in html
    assert "Leaderboard" in html
    assert "Agreement" in html
    csv_text = (root / "report.csv").read_text(encoding="utf-8")
    assert csv_text.splitlines()[0].startswith("scope,model,run,type,n")

    # reload + rebuild with no model: this is what m2w-bench-report does
    loaded_config, loaded_rows, results, manifest = load_results(root)
    assert loaded_config.models == ["fake/a", "fake/b"]
    assert len(loaded_rows) == 2
    assert len(results) == 4
    assert manifest["rows"] == 2


def test_config_from_dict_accepts_a_single_model() -> None:
    config = SuiteConfig.from_dict({"models": "api/gpt-4o-mini", "runs": 2})
    assert config.models == ["api/gpt-4o-mini"]
    config.validate()


def test_dry_run_needs_no_model(tmp_path: Path) -> None:
    examples = tmp_path / "examples.jsonl"
    examples.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    config = SuiteConfig(models=["fake/a"], examples=str(examples), out_dir=str(tmp_path / "out"))
    result = run_suite(config, dry_run=True)
    assert result["dry_run"] is True
    assert result["rows"] == 1
