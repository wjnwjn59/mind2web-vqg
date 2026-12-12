"""Tests for the multi-model / multi-run suite (no model, no GPU, no dataset)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mind2web_vqg.treevqg import bench_eval as be
from mind2web_vqg.treevqg.suite import (
    Candidate,
    SuiteConfig,
    agreement_stats,
    cluster_candidates,
    combine_candidates,
    consensus_predictions,
    load_results,
    merge_pdfs,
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


def test_prompt_v2_does_not_contain_the_gold_question_or_a_sample_question() -> None:
    row = _row("a:0")
    prompt = be.build_prompt(row, with_image=True, prompt_version="v2")
    assert row["question"] not in prompt
    assert "Checkout" not in prompt
    assert "for example" not in prompt.lower()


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


def test_merge_keeps_existing_models_and_adds_only_the_new_one(
    tmp_path: Path,
) -> None:
    examples = tmp_path / "examples.jsonl"
    examples.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    root = tmp_path / "suite"
    first = SuiteConfig(
        models=["fake/a"],
        runs=1,
        examples=str(examples),
        out_dir=str(root),
        per_type=None,
        types=None,
        with_image=True,
        prompt="v2",
        temperature=0.7,
        seed=7,
    )
    run_suite(first, model_factory=lambda name: FakeModel("Which section contains Add?"))

    second = SuiteConfig(
        models=["fake/a", "fake/b"],
        runs=1,
        examples=str(examples),
        out_dir=str(root),
        per_type=None,
        types=None,
        with_image=False,
        prompt="v1",
        temperature=0.7,
        seed=7,
        merge=True,
    )
    calls: list[str] = []

    def factory(name: str) -> FakeModel:
        calls.append(name)
        return FakeModel('What text is written on the "Add" button?')

    bundle = run_suite(second, model_factory=factory)

    assert calls == ["fake/b"]
    assert [summary["model"] for summary in bundle["models"]] == ["fake/a", "fake/b"]
    loaded_config, _, results, manifest = load_results(root)
    assert loaded_config.models == ["fake/a", "fake/b"]
    by_model = {result.model: result for result in results}
    assert by_model["fake/a"].evaluation["settings"]["with_image"] is True
    assert by_model["fake/a"].evaluation["settings"]["prompt_version"] == "v2"
    assert by_model["fake/b"].evaluation["settings"]["with_image"] is False
    assert by_model["fake/b"].evaluation["settings"]["prompt_version"] == "v1"
    assert loaded_config.with_image_for("fake/a") is True
    assert loaded_config.prompt_for("fake/a") == "v2"
    assert loaded_config.with_image_for("fake/b") is False
    assert loaded_config.prompt_for("fake/b") == "v1"
    assert len(manifest["runs"]) == 2
    assert all("settings" in entry for entry in manifest["runs"])

    html = (root / "report.html").read_text(encoding="utf-8")
    assert "<h2>Models</h2>" in html
    assert "fake/a" in html and "fake/b" in html


def test_gallery_flag_renders_model_and_consensus_galleries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    examples = tmp_path / "examples.jsonl"
    examples.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    config = SuiteConfig(
        models=["fake/a"],
        runs=1,
        examples=str(examples),
        out_dir=str(tmp_path / "suite"),
        per_type=None,
        types=None,
        temperature=0.7,
        combine="consensus",
        gallery=True,
        gallery_per_type=2,
        gallery_pdf=True,
    )

    from mind2web_vqg.treevqg import visualize as viz

    calls: list[dict[str, Any]] = []

    def fake_visualize(examples_path: str | Path, **kwargs: Any) -> dict[str, Any]:
        calls.append({"examples": examples_path, **kwargs})
        destination = Path(kwargs["out_dir"])
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "gallery.html").write_text("gallery", encoding="utf-8")
        return {"gallery": destination / "gallery.html"}

    monkeypatch.setattr(viz, "visualize", fake_visualize)
    bundle = run_suite(
        config, model_factory=lambda name: FakeModel("Which section contains Add?")
    )

    assert len(calls) == 2
    assert {Path(call["out_dir"]).name for call in calls} == {"all", "fake_a"}
    assert all(call["per_type"] == 2 for call in calls)
    assert all(call["pdf"] is True for call in calls)
    for call in calls:
        mini = Path(call["examples"])
        assert mini.name == "examples.jsonl"
        assert mini.parent == Path(call["out_dir"])
        rows = [json.loads(line) for line in mini.read_text(encoding="utf-8").splitlines()]
        assert [row["id"] for row in rows] == ["a:0"]
    assert set(bundle["galleries"]) == {"all", "fake/a"}
    assert all(path.endswith("gallery.html") for path in bundle["galleries"].values())


def test_replace_model_reruns_only_that_model(tmp_path: Path) -> None:
    examples = tmp_path / "examples.jsonl"
    examples.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    root = tmp_path / "suite"
    first = SuiteConfig(
        models=["fake/a", "fake/b"],
        runs=1,
        examples=str(examples),
        out_dir=str(root),
        per_type=None,
        types=None,
        temperature=0.7,
        combine="none",
    )
    run_suite(first, model_factory=lambda name: FakeModel("Which section contains Add?"))

    calls: list[str] = []

    def factory(name: str) -> FakeModel:
        calls.append(name)
        if name != "fake/a":
            raise AssertionError(f"model {name} should not be loaded")
        return FakeModel("Which section contains Search?")

    second = replace(first, merge=True, replace_models=["fake/a"])
    bundle = run_suite(second, model_factory=factory)

    assert calls == ["fake/a"]
    assert [summary["model"] for summary in bundle["models"]] == ["fake/a", "fake/b"]
    _, _, results, manifest = load_results(root)
    assert {result.model for result in results} == {"fake/a", "fake/b"}
    assert len(manifest["runs"]) == 2
    entry = next(item for item in manifest["runs"] if item["model"] == "fake/a")
    predictions = [
        json.loads(line)
        for line in (Path(entry["dir"]) / "predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert "Search" in predictions[0]["prediction"]
    suite = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    assert suite["replace_models"] == []


def test_replace_model_requires_merge(tmp_path: Path) -> None:
    examples = tmp_path / "examples.jsonl"
    examples.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    config = SuiteConfig(
        models=["fake/a"],
        runs=1,
        examples=str(examples),
        out_dir=str(tmp_path / "suite"),
        per_type=None,
        types=None,
        temperature=0.7,
        replace_models=["fake/a"],
    )
    with pytest.raises(ValueError, match="requires --merge"):
        run_suite(config, model_factory=lambda name: FakeModel("Which section contains Add?"))


def test_merge_refuses_a_different_row_set(tmp_path: Path) -> None:
    examples_a = tmp_path / "examples_a.jsonl"
    examples_a.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    examples_b = tmp_path / "examples_b.jsonl"
    examples_b.write_text(json.dumps(_row("b:0")) + "\n", encoding="utf-8")
    root = tmp_path / "suite"
    first = SuiteConfig(
        models=["fake/a"],
        runs=1,
        examples=str(examples_a),
        out_dir=str(root),
        per_type=None,
        types=None,
        temperature=0.7,
    )
    run_suite(first, model_factory=lambda name: FakeModel("Which section contains Add?"))

    second = replace(first, models=["fake/b"], examples=str(examples_b), merge=True)
    with pytest.raises(ValueError, match="different row set"):
        run_suite(second, model_factory=lambda name: FakeModel("Which section holds Add?"))


def test_merge_pdfs_concatenates_pages(tmp_path: Path) -> None:
    from pypdf import PdfReader, PdfWriter

    def make_pdf(path: Path, pages: int) -> None:
        writer = PdfWriter()
        for _ in range(pages):
            writer.add_blank_page(width=100, height=100)
        with path.open("wb") as handle:
            writer.write(handle)

    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    make_pdf(first, 1)
    make_pdf(second, 2)
    merged = merge_pdfs([first, second], tmp_path / "merged.pdf")
    assert len(PdfReader(str(merged)).pages) == 3


def test_merge_on_a_fresh_directory_runs_every_model(tmp_path: Path) -> None:
    examples = tmp_path / "examples.jsonl"
    examples.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    config = SuiteConfig(
        models=["fake/a"],
        runs=1,
        examples=str(examples),
        out_dir=str(tmp_path / "suite"),
        per_type=None,
        types=None,
        temperature=0.7,
        merge=True,
    )
    bundle = run_suite(
        config, model_factory=lambda name: FakeModel("Which section contains Add?")
    )
    assert [summary["model"] for summary in bundle["models"]] == ["fake/a"]
    assert (tmp_path / "suite" / "manifest.json").is_file()


def test_merge_with_no_new_models_rebuilds_without_loading_a_model(
    tmp_path: Path,
) -> None:
    examples = tmp_path / "examples.jsonl"
    examples.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    first = SuiteConfig(
        models=["fake/a"],
        runs=1,
        examples=str(examples),
        out_dir=str(tmp_path / "suite"),
        per_type=None,
        types=None,
        temperature=0.7,
    )
    run_suite(first, model_factory=lambda name: FakeModel("Which section contains Add?"))

    def factory(name: str) -> FakeModel:
        raise AssertionError(f"model {name} should not be loaded")

    bundle = run_suite(replace(first, merge=True), model_factory=factory)
    assert len(bundle["results"]) == 1
    assert bundle["models"][0]["model"] == "fake/a"


def test_config_from_dict_accepts_a_single_model() -> None:
    config = SuiteConfig.from_dict({"models": "api/gpt-4o-mini", "runs": 2})
    assert config.models == ["api/gpt-4o-mini"]
    config.validate()


def test_model_options_override_the_global_condition() -> None:
    config = SuiteConfig.from_dict(
        {
            "models": ["api/a", "api/b"],
            "with_image": True,
            "prompt": "v2",
            "model_options": {
                "api/b": {"with_image": False, "prompt": "v1"},
            },
        }
    )
    assert config.with_image_for("api/a") is True
    assert config.with_image_for("api/b") is False
    assert config.prompt_for("api/a") == "v2"
    assert config.prompt_for("api/b") == "v1"
    config.validate()


def test_model_options_resolve_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_TEST_KEY", "gsk_test")
    config = SuiteConfig(
        models=["api/qwen/qwen3.8-27b"],
        model_options={
            "api/qwen/qwen3.8-27b": {
                "base_url": "https://api.groq.com/openai/v1",
                "api_key_env": "GROQ_TEST_KEY",
            }
        },
    )
    assert config.api_base_url("api/qwen/qwen3.8-27b") == "https://api.groq.com/openai/v1"
    assert config.api_key("api/qwen/qwen3.8-27b") == "gsk_test"
    assert config.api_key("api/other") is None


def test_model_options_require_the_named_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MISSING_GROQ_KEY", raising=False)
    config = SuiteConfig(
        models=["api/a"],
        model_options={"api/a": {"api_key_env": "MISSING_GROQ_KEY"}},
    )
    with pytest.raises(ValueError, match="MISSING_GROQ_KEY"):
        config.api_key("api/a")


def test_model_options_reject_an_unknown_prompt() -> None:
    config = SuiteConfig(
        models=["api/a"], model_options={"api/a": {"prompt": "v9"}}
    )
    with pytest.raises(ValueError, match="prompt"):
        config.validate()


def test_default_factory_passes_per_model_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mind2web_vqg.treevqg import suite as suite_mod

    captured: dict[str, dict[str, Any]] = {}

    def fake_load_model(name: str, **kwargs: Any) -> Any:
        captured[name] = kwargs
        return FakeModel("x")

    monkeypatch.setattr(be, "load_model", fake_load_model)
    config = SuiteConfig(
        models=["api/qwen/qwen3.8-27b"],
        model_options={
            "api/qwen/qwen3.8-27b": {
                "base_url": "https://api.groq.com/openai/v1",
                "api_key_env": "GROQ_TEST_KEY",
                "extra_body": {"reasoning_effort": "low"},
                "completion_tokens": True,
            }
        },
    )
    monkeypatch.setenv("GROQ_TEST_KEY", "gsk_test")
    suite_mod._default_factory(config)("api/qwen/qwen3.8-27b")
    assert captured["api/qwen/qwen3.8-27b"]["base_url"] == "https://api.groq.com/openai/v1"
    assert captured["api/qwen/qwen3.8-27b"]["api_key"] == "gsk_test"
    assert captured["api/qwen/qwen3.8-27b"]["extra_body"] == {"reasoning_effort": "low"}
    assert captured["api/qwen/qwen3.8-27b"]["completion_tokens"] is True


def test_load_model_forwards_provider_options(monkeypatch: pytest.MonkeyPatch) -> None:
    import mind2web_vqg.models as models

    captured: dict[str, Any] = {}

    def fake_build_model(name: str, **kwargs: Any) -> Any:
        captured.update({"name": name, **kwargs})
        return FakeModel("x")

    monkeypatch.setattr(models, "build_model", fake_build_model)
    be.load_model(
        "api/qwen/qwen3.8-27b",
        max_new_tokens=64,
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_test",
        extra_body={"reasoning_effort": "low"},
        completion_tokens=True,
    )
    assert captured["name"] == "api/qwen/qwen3.8-27b"
    assert captured["base_url"] == "https://api.groq.com/openai/v1"
    assert captured["api_key"] == "gsk_test"
    assert captured["max_tokens"] == 64
    assert captured["extra_body"] == {"reasoning_effort": "low"}
    assert captured["completion_tokens"] is True


def test_run_suite_applies_per_model_condition(tmp_path: Path) -> None:
    examples = tmp_path / "examples.jsonl"
    examples.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    config = SuiteConfig(
        models=["fake/a", "fake/b"],
        model_options={
            "fake/a": {"with_image": True, "prompt": "v2"},
            "fake/b": {"with_image": False, "prompt": "v1"},
        },
        with_image=False,
        prompt="v1",
        runs=1,
        examples=str(examples),
        out_dir=str(tmp_path / "suite"),
        per_type=None,
        types=None,
        temperature=0.7,
        seed=7,
    )
    replies = {
        "fake/a": "Which section contains the Add button?",
        "fake/b": 'What text is written on the "Add" button?',
    }
    bundle = run_suite(config, model_factory=lambda name: FakeModel(replies[name]))

    by_model = {result.model: result for result in bundle["results"]}
    assert by_model["fake/a"].evaluation["settings"]["with_image"] is True
    assert by_model["fake/a"].evaluation["settings"]["prompt_version"] == "v2"
    assert by_model["fake/b"].evaluation["settings"]["with_image"] is False
    assert by_model["fake/b"].evaluation["settings"]["prompt_version"] == "v1"
    assert "-img-" in by_model["fake/a"].out_dir.name
    assert "-txt-" in by_model["fake/b"].out_dir.name


def test_dry_run_needs_no_model(tmp_path: Path) -> None:
    examples = tmp_path / "examples.jsonl"
    examples.write_text(json.dumps(_row("a:0")) + "\n", encoding="utf-8")
    config = SuiteConfig(models=["fake/a"], examples=str(examples), out_dir=str(tmp_path / "out"))
    result = run_suite(config, dry_run=True)
    assert result["dry_run"] is True
    assert result["rows"] == 1
