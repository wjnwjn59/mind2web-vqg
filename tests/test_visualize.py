from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from mind2web_vqg.treevqg.visualize import main, visualize


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_visualize_bench_with_predictions_and_metrics(tmp_path: Path) -> None:
    img_path = tmp_path / "shot.jpg"
    Image.new("RGB", (1200, 800), color=(240, 244, 248)).save(img_path)

    examples = tmp_path / "examples.jsonl"
    _write_jsonl(
        examples,
        [
            {
                "id": "r1::container_membership",
                "type": "container_membership",
                "question": 'Which section contains "Checkout"?',
                "answer": "Cart summary",
                "condition": "Task: Buy item\n* [button] Checkout",
                "image": str(img_path),
                "source_size": [1200, 800],
                "referents": [
                    {
                        "kind": "anchor",
                        "role": "button",
                        "label": "Checkout",
                        "bbox": [100, 100, 120, 40],
                        "depth": 4,
                    }
                ],
                "meta": {
                    "website": "shop.example",
                    "task": "Buy item",
                    "answer_source": "dom_container",
                    "requires_tree": True,
                },
            },
            {
                "id": "r2::target_label",
                "type": "target_label",
                "question": 'What text is on the button?',
                "answer": "Submit",
                "condition": "Task: Send form",
                "image": str(img_path),
                "source_size": [1200, 800],
                "referents": [],
                "meta": {
                    "website": "form.example",
                    "task": "Send form",
                    "answer_source": "target_label",
                    "requires_tree": False,
                },
            },
        ],
    )

    preds = tmp_path / "predictions.jsonl"
    _write_jsonl(
        preds,
        [
            {
                "id": "r1::container_membership",
                "type": "container_membership",
                "prediction": 'Which section has the "Checkout" button?',
                "model": "vlm/Qwen/Qwen2.5-VL-7B-Instruct",
            }
        ],
    )
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "settings": {"model": "vlm/Qwen/Qwen2.5-VL-7B-Instruct", "with_image": False},
                "totals": {"asks_rate": 1.0, "shape_ok_rate": 1.0, "answer_leak": 0.0},
                "by_type": {
                    "container_membership": {
                        "n": 1,
                        "asks_rate": 1.0,
                        "shape_ok_rate": 1.0,
                        "referent_coverage": 1.0,
                        "answer_leak": 0.0,
                        "token_f1": 0.6,
                        "rouge_l": 0.6,
                    }
                },
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    res = visualize(examples, out_dir=out_dir, predictions_path=preds, per_type=0, pdf=True)
    html_text = res["gallery"].read_text(encoding="utf-8")

    assert res["rows"] == 2
    assert res["metrics"] == metrics
    assert res["pdf"] is not None
    assert res["pdf"].is_file()
    assert res["pdf"].read_bytes().startswith(b"%PDF")
    assert "donut-svg" in html_text
    assert "hist-svg" in html_text
    assert "Type × Website" in html_text
    assert "Đánh giá model" in html_text
    assert 'Which section has the &quot;Checkout&quot; button?' in html_text
    assert 'id="lightbox"' in html_text
    assert 'data-mode="compact"' in html_text
    assert "print-only print-summary" in html_text
    assert "Dataset health" in html_text
    assert "Tổng hợp theo type" in html_text
    assert 'class="shot-tab is-active" data-which="crop"' in html_text
    assert "beforeprint" in html_text
    assert "@media print" in html_text
    assert (out_dir / "summary.md").is_file()


def test_visualize_legacy_schema_without_images(tmp_path: Path) -> None:
    examples = tmp_path / "legacy.jsonl"
    _write_jsonl(
        examples,
        [
            {
                "id": "leg-1",
                "level": "L2",
                "target": "Which panel holds the filter?",
                "answer": "Sidebar",
                "input": "Task: Filter products\nQuestion: Which panel holds the filter?",
                "meta": {"website": "store.test"},
            }
        ],
    )
    out_dir = tmp_path / "out_legacy"
    rc = main(["--examples", str(examples), "--out-dir", str(out_dir), "--per-type", "0"])
    assert rc == 0
    html_text = (out_dir / "gallery.html").read_text(encoding="utf-8")
    assert "L2" in html_text
    assert "Which panel holds the filter?" in html_text
    assert "Không có ảnh (text-only / missing image)" in html_text
