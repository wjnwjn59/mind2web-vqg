# Ngày 6 — Lọc câu hỏi trùng và generic

**Mục tiêu:** giảm câu hỏi lặp mẫu (“What is this?”, “What is the button labelled?”) và
câu gần trùng giữa các mẫu, trước khi freeze dataset.

**Input:** tập đã sinh bằng rule hoặc LLM (Ngày 4).
**Output:** `treevqg/filter.py` + số liệu trước/sau + ngưỡng trong stats.

---

## 1. Ba loại câu cần lọc

| Loại | Ví dụ | Cách phát hiện |
| --- | --- | --- |
| Rỗng/không phải câu hỏi | “The button.” | không kết thúc `?`, < 3 từ |
| Generic | “What is this?”, “What can you see?” | blacklist + quá ngắn + không chứa anchor label/role |
| Gần trùng | 50 câu “What is the button labelled X?” | embedding similarity > ngưỡng |

Không lọc câu khó nhưng hợp lệ. Mục tiêu là bỏ **mẫu lặp**, không bỏ đa dạng.

---

## 2. Cài `filter.py`

Khung:

```python
def normalize(text: str) -> str: ...

def is_generic(question: str, *, anchor_label: str, anchor_role: str) -> bool:
    text = normalize(question)
    if text in GENERIC_QUESTIONS:
        return True
    if len(text.split()) < 4:
        return True
    # câu không nhắc gì đến element/container cụ thể
    if anchor_label and normalize(anchor_label) not in text and normalize(anchor_role) not in text:
        return True
    return False

def dedupe(rows, *, threshold: float = 0.9) -> tuple[list, list]:
    # 1) exact duplicate trên (level, normalized question)
    # 2) embedding similarity nếu có sentence-transformers
    ...
```

### Embedding

- Có `sentence-transformers`: dùng `all-MiniLM-L6-v2`, cosine.
- Không có: fallback TF-IDF (scikit-learn) hoặc Jaccard token.
- Chỉ so **trong cùng level** (câu L1 và L2 khác bản chất).
- Ngưỡng khởi điểm: `0.90`; nếu mất > 20% mẫu, tăng lên `0.95`.

Không thêm dependency nặng vào `pyproject` nếu chỉ dùng một lần; có thể để trong extra
`filter`.

---

## 3. Nối vào build

Thêm bước sau khi có rows, trước khi ghi file:

```python
rows, dropped = filter_rows(rows, threshold=args.max_similarity)
stats["filter"] = {
    "dropped_generic": dropped.generic,
    "dropped_duplicate": dropped.duplicate,
    "kept": len(rows),
}
```

CLI:

```bash
uv run m2w-build-treevqg --split test_task --limit 200 --synth llm \
  --filter --max-similarity 0.92
```

Mặc định `--filter` tắt để không phá kết quả cũ.

---

## 4. Đo trước/sau

```bash
uv run python - <<'PY'
import json
from mind2web_vqg.metrics import compute_metrics
rows = [json.loads(l) for l in open("data/processed/treevqg/test_task/examples.jsonl", encoding="utf-8")]
for row in rows:
    row["prediction"] = row["target"]
m = compute_metrics(rows)
print("n", m["n"], "unique", m["unique_ratio"], "self_bleu", m["self_bleu"])
PY
```

Kỳ vọng:

| Metric | Trước | Sau |
| --- | --- | --- |
| `unique_ratio` | thấp | tăng |
| `self_bleu` | cao | giảm |
| `n` | | giảm < 20% |
| `well_formed_rate` | | không giảm |

Nếu `unique_ratio` không tăng, filter chưa bắt đúng; xem 20 câu bị bỏ.

---

## 5. Kiểm tra không bỏ oan

Lấy 20 câu bị loại, đọc thủ công:

- câu generic thật → đúng;
- câu hay nhưng bị loại → nới ngưỡng hoặc bỏ rule.

Ghi vào log.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/filter.py` | mới: generic, exact dedupe, embedding dedupe |
| `treevqg/build.py` | thêm `--filter`, `--max-similarity`, stats |
| `tests/test_treevqg.py` | test generic/duplicate/ngưỡng |
| `pyproject.toml` | extra `filter` nếu dùng sentence-transformers |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg.py -q
uv run ruff check src tests
uv run m2w-build-treevqg --split test_task --limit 200 --synth llm --filter
```

---

## Tiêu chí xong

- [ ] Có `filter.py` với 3 rule (generic, exact, near-duplicate).
- [ ] Filter tắt mặc định; bật bằng CLI.
- [ ] Stats ghi số bị bỏ theo lý do.
- [ ] Bảng trước/sau + 20 câu review tay.

---

## Cạm bẫy

- **Đừng dedupe toàn bộ theo câu.** Hai action khác nhau có thể cùng label “Save”; câu hỏi
  giống nhau nhưng ngữ cảnh khác vẫn hợp lệ. Chỉ dedupe trong cùng `(level, anchor_role)`
  hoặc dùng embedding + ngưỡng cao.
- **Đừng lọc theo độ dài quá mạnh.** Câu hỏi tốt có thể 5 từ.
- **Đừng thêm scikit-learn/sentence-transformers vào dependency chính** nếu chỉ dùng cho
  filter; để extra.
