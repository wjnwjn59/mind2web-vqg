# Ngày 14 — Eval model TreeVQG + ablation đầu tiên

**Mục tiêu:** đưa checkpoint vào đúng eval hiện có, so sánh công bằng với baseline, và có
bảng theo L1/L2/L3.

**Input:** checkpoint Ngày 13 + dataset v0.
**Output:** backend `treevqg/<path>`, bảng so sánh, nhận xét level nào được lợi.

---

## 1. Thêm backend

Trong `models/__init__.py::build_model`, thêm nhánh:

```python
if name.startswith("treevqg/"):
    from mind2web_vqg.treevqg.infer import TreeVQGModel

    return TreeVQGModel(name.removeprefix("treevqg/"))
```

`treevqg/infer.py` cần cùng interface `QuestionGenerator`:

```python
class TreeVQGModel(QuestionGenerator):
    def __init__(self, checkpoint):
        self.model = load_checkpoint(checkpoint)
        self.tokenizer = ...

    def generate(self, prompt, image=None):
        # Ở đây prompt là text outline; model TreeVQG cần cả `tree`.
        # Cách sạch: eval truyền nguyên row, không chỉ prompt.
        ...
```

**Vấn đề interface:** `QuestionGenerator.generate(prompt, image)` không truyền `tree`.
Hai cách:

- **A.** Mở rộng `evaluate.run_eval` để nếu row có `tree` thì gọi
  `model.generate_from_row(row)`; fallback `generate` cho baseline.
- **B.** Nhét tree vào `prompt` dưới dạng JSON và parse lại — xấu, chậm.

Chọn A. Thêm method tuỳ chọn:

```python
class QuestionGenerator:
    def generate_from_row(self, row):
        return self.generate(row["input"], image=row.get("image"))
```

TreeVQG override. Baseline không cần sửa.

---

## 2. Chạy

```bash
# Cùng 100 mẫu cho mọi model
uv run m2w-eval-treevqg --split test_task \
  --examples data/processed/treevqg/v0/test_task/examples_100.jsonl \
  --model treevqg/outputs/treevqg_train/v0/checkpoint-200
```

So sánh với 2 baseline đã chạy Ngày 7 trên **cùng file 100 mẫu**.

---

## 3. Bảng kết quả

| Model | L1 BLEU-4 | L1 ROUGE-L | L2 BLEU-4 | L2 ROUGE-L | L3 BLEU-4 | L3 ROUGE-L | well-formed | round-trip EM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| API | | | | | | | | |
| Base VLM | | | | | | | | |
| TreeVQG | | | | | | | | |

Đọc thêm:

- `self_bleu` thấp hơn = ít lặp mẫu;
- `unique_ratio` cao hơn = đa dạng hơn;
- round-trip answerability (nếu chạy `--round-trip`) là metric quan trọng nhất.

---

## 4. Ablation tối thiểu

Chạy 4 cấu hình trên cùng dữ liệu:

| # | Cấu hình | Trả lời câu hỏi |
| --- | --- | --- |
| 1 | full TreeVQG | kết quả chính |
| 2 | bỏ tree condition (chỉ ảnh) | cấu trúc có giúp không? |
| 3 | bỏ `L_CL` (λ1 = 0) | contrastive có giúp không? |
| 4 | bỏ `L_center` (λ2 = 0) | level conditioning có giúp không? |

Mỗi cấu hình ghi `metrics.json` riêng + cùng seed. Không chọn hyperparameter trên
`test_task`; dùng `val` carve từ `train`.

---

## 5. Đọc lỗi

Lấy 20 prediction tệ nhất (ROUGE-L thấp) và phân loại:

| Mã | Lỗi | Ví dụ |
| --- | --- | --- |
| E1 | câu hỏi lặp template | “What text is shown on the ...” |
| E2 | nhầm level | câu L1 hỏi cả trang |
| E3 | bịa chi tiết không có trên ảnh | màu sắc, số lượng |
| E4 | bỏ qua container | L2 chỉ nói element |
| E5 | sai ngữ pháp | |

Đếm tỉ lệ từng mã; đây là chất liệu cho phần error analysis của báo cáo.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `models/__init__.py` | nhánh `treevqg/` |
| `models/base.py` | thêm `generate_from_row` (mặc định gọi `generate`) |
| `treevqg/infer.py` | mới |
| `treevqg/evaluate.py` | gọi `generate_from_row` nếu có |
| `tests/test_treevqg_model.py` | test backend interface |

---

## Lệnh kiểm tra

```bash
uv run pytest -q
uv run ruff check src tests
uv run m2w-eval-treevqg --split test_task --model treevqg/<checkpoint> --max-samples 3
```

---

## Tiêu chí xong

- [ ] `treevqg/<path>` chạy được qua eval hiện có.
- [ ] Bảng so sánh trên cùng 100 mẫu.
- [ ] 4 cấu hình ablation, cùng seed.
- [ ] 20 lỗi được phân loại.
- [ ] Kết luận bằng số, không bằng cảm giác.

---

## Cạm bẫy

- **Đừng so trên tập mẫu khác nhau.** Cố định file `examples_100.jsonl`.
- **Đừng chọn checkpoint theo test.** Dùng val.
- **Đừng báo metric của model sinh câu hỏi bằng template của chính nó.** Baseline phải là
  model thật (API/VLM).
- **BLEU/ROUGE thấp không có nghĩa model dở** nếu reference là template; luôn đọc kèm
  round-trip và ví dụ thật.
