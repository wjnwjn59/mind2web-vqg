# Ngày 11 — Chạy baseline trên benchmark

**Mục tiêu:** có bảng baseline **zero-shot** trên dataset v0 để trả lời: “model hiện tại làm
được đến đâu?”. Không huấn luyện gì trong ngày này; chỉ dùng model có sẵn.

**Input:** `bench_300.jsonl` (Ngày 10), dataset v0, API key hoặc VLM weights.
**Output:** predictions + metrics cho 3–4 baseline + bảng so sánh theo level.

---

## 1. Chọn baseline

| Mã | Model | Input | Vai trò |
| --- | --- | --- | --- |
| B0 | reference question | — | trần dữ liệu (không phải model) |
| B1 | `api/gpt-4o-mini` | outline text | text-only mạnh |
| B2 | `api/gpt-4o-mini` | outline + ảnh | multimodal mạnh |
| B3 | `vlm/Qwen/Qwen3.5-9B` | outline + ảnh | local VLM |
| B4 | `hf/<text-llm>` | outline text | kiểm tra model nhỏ/không vision |

Không cần chạy hết nếu thiếu tài nguyên, nhưng phải có **ít nhất một text-only và một
multimodal**. B2/B3 là baseline chính của benchmark.

---

## 2. Vấn đề text-only hiện tại

`m2w-eval-treevqg` luôn truyền `image=row["image"]` vào `model.generate`. Với backend
text-only (`hf/...`), `HFModel` sẽ báo lỗi. Thêm cờ:

```bash
uv run m2w-eval-treevqg ... --no-image
```

Cách sửa gọn trong `treevqg/evaluate.py`:

```python
parser.add_argument("--no-image", action="store_true", help="text-only baseline")
...
image = None if args.no_image else row.get("image")
prediction = model.generate(str(row.get("input") or ""), image=image)
```

Với API/VLM, `image=None` vẫn chạy bình thường (chỉ text).

Thêm test:

```python
def test_no_image_passes_none(monkeypatch):
    ...
```

---

## 3. Chạy

Dùng **cùng một file** `bench_300.jsonl` cho mọi model.

```bash
# Text-only
uv run m2w-eval-treevqg \
  --split test_task \
  --examples data/processed/treevqg/v0/test_task/bench_300.jsonl \
  --model api/gpt-4o-mini --no-image \
  --out outputs/bench/gpt-4o-mini-text

# Multimodal
uv run m2w-eval-treevqg \
  --split test_task \
  --examples data/processed/treevqg/v0/test_task/bench_300.jsonl \
  --model api/gpt-4o-mini \
  --out outputs/bench/gpt-4o-mini-mm

# Local VLM (nếu có weights)
CUDA_VISIBLE_DEVICES=1 uv run m2w-eval-treevqg \
  --split test_task \
  --examples data/processed/treevqg/v0/test_task/bench_300.jsonl \
  --model vlm/Qwen/Qwen3.5-9B \
  --out outputs/bench/qwen35-9b
```

Ghi lại:

- model name + ngày chạy;
- `temperature=0` (API) hoặc greedy (local);
- prompt version (`input` do builder sinh — ghi `git_commit`);
- số mẫu mỗi level;
- chi phí ước tính (API).

---

## 4. Chấm answerability

```bash
uv run m2w-metrics \
  --predictions outputs/bench/gpt-4o-mini-mm/predictions.json \
  --round-trip --model api/gpt-4o-mini --limit 300 \
  --out outputs/bench/gpt-4o-mini-mm/metrics.json
```

Dùng **cùng answerer** cho mọi baseline. Nếu answerer là API, ghi tên + version; nếu local,
ghi checkpoint.

---

## 5. Bảng kết quả

| Model | Input | L1 ROUGE-L | L2 ROUGE-L | L3 ROUGE-L | Macro | Answer EM | Ceiling EM | well-formed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | text | | | | | | | |
| B2 | mm | | | | | | | |
| B3 | mm | | | | | | | |

Thêm cột `BLEU-4`, `chrF`, `self_bleu` nếu cần. **Luôn có cột `n`** cho từng level.

Đọc kết quả:

- Nếu B2 ≈ B1: ảnh không giúp; kiểm tra prompt/ảnh resize.
- Nếu L3 thấp hơn nhiều: history chưa được truyền đúng.
- Nếu L2 thấp hơn L1: container khó hơn — đây có thể là finding chính của benchmark.

---

## 6. Không tune trên test

Nếu muốn thử prompt khác, tách **50 mẫu từ `train`** làm dev set. Chọn prompt trên dev,
sau đó chạy đúng một lần trên `bench_300`. Ghi rõ prompt nào được chọn và tại sao.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/evaluate.py` | thêm `--no-image` |
| `tests/test_treevqg.py` | test `--no-image` |
| `outputs/bench/<model>/` | predictions + metrics |
| `docs/treevqg/baselines.md` | bảng + nhận xét |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg.py -q
uv run ruff check src tests
uv run m2w-eval-treevqg --help
```

---

## Tiêu chí xong

- [ ] Có ít nhất 1 text-only + 1 multimodal baseline trên cùng 300 mẫu.
- [ ] Có metric theo L1/L2/L3 + macro.
- [ ] Có answerability prediction + ceiling.
- [ ] Có bảng `docs/treevqg/baselines.md` với model/ngày/settings.
- [ ] Không dùng test để chọn prompt.

---

## Cạm bẫy

- **Đừng chạy API 300 mẫu mà không cache.** Lỗi giữa chừng là mất tiền; lưu predictions
  từng phần nếu cần.
- **Đừng so model ở temperature khác nhau.** API dùng 0; local dùng greedy.
- **Đừng quên ảnh trong `predictions.json`.** Round-trip cần `image` để trả lời.
- **Đừng báo một con số trung bình** che mất L3 yếu.
- **Đừng đổi `input` giữa các baseline.** Cùng builder, cùng `git_commit`.
