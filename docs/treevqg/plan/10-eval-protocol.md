# Ngày 10 — Evaluation protocol & metrics

**Mục tiêu:** định nghĩa **benchmark chính thức**: model nhận gì, sinh gì, chấm bằng metric
nào, chạy trên mẫu nào. Không có protocol cố định thì các baseline không so sánh được.

**Input:** dataset v0 (Ngày 7) + kết quả audit (Ngày 9) + human validation (Ngày 8).
**Output:** `docs/treevqg/benchmark-protocol.md` + metric code còn thiếu + test.

---

## 1. Định nghĩa task

Với mỗi mẫu:

```text
Input : ảnh I, cây UI T, lịch sử H (nếu L3), level L ∈ {L1, L2, L3}
Output: một câu hỏi Q
Gold  : câu hỏi tham chiếu Q*, đáp án A
```

Model **không được** thấy `Q*` hay `A` khi sinh. Đây là điểm dễ vi phạm nhất khi viết
prompt: nhớ chỉ đưa `input` (outline), ảnh và level.

Hai chế độ báo cáo:

| Chế độ | Model thấy gì | Mục đích |
| --- | --- | --- |
| `text` | outline text + level | baseline rẻ, kiểm tra model có đọc cấu trúc không |
| `multimodal` | outline + screenshot | benchmark chính |

Không trộn hai chế độ trong cùng một bảng.

---

## 2. Metric

### 2.1 Đã có trong `metrics.py`

| Metric | Ý nghĩa | Ghi chú |
| --- | --- | --- |
| `bleu4` | trùng n-gram với reference | reference là template → đọc để so sánh, không phải mục tiêu tuyệt đối |
| `rouge_l` | overlap chuỗi dài nhất | ổn định với câu ngắn |
| `chrf` | overlap ký tự | tốt cho ngôn ngữ ít tài nguyên |
| `exact_match` / `containment` / `token_f1` | so đáp án round-trip | dùng với `--round-trip` |
| `unique_ratio`, `distinct_1`, `distinct_2`, `self_bleu` | đa dạng | phát hiện model lặp template |
| `well_formed_rate` | câu đúng format (3–40 từ, kết thúc `?`) | phải ≥ 0.95 khi release |

### 2.2 Cần thêm

| Metric | Khi nào | Cách làm |
| --- | --- | --- |
| METEOR | nếu muốn so với paper dùng METEOR | `nltk.translate.meteor_score`, thêm extra `metrics` |
| CIDEr | nếu so với VQA/VQG papers | `pycocoevalcap` hoặc CIDEr-D tự viết |
| Level alignment | kiểm tra câu đúng phạm vi L1/L2/L3 | judge LLM + hiệu chỉnh bằng 50 mẫu người chấm |
| Answerability | metric chính theo paper | round-trip có sẵn, xem §3 |

Thứ tự ưu tiên: **answerability > level alignment > diversity > BLEU/ROUGE**. Một câu BLEU
thấp nhưng trả lời được và đúng level vẫn tốt hơn câu copy template.

---

## 3. Round-trip answerability (metric chính)

Quy trình:

1. Model sinh câu hỏi `Q` từ `(I, T, H, L)`.
2. Một **answerer cố định** (cùng model cho mọi baseline) nhận `(I, Q)` và trả lời `A'`.
3. So `A'` với `A` bằng EM / containment / F1.
4. Lặp lại với **reference question** `Q*` để lấy **ceiling**.
5. Báo cáo `prediction` và `ceiling` cạnh nhau; thiếu ceiling thì con số vô nghĩa.

Đã có sẵn:

```bash
uv run m2w-metrics \
  --predictions outputs/treevqg_eval_test_task/predictions.json \
  --round-trip --model vlm/Qwen/Qwen3.5-9B --limit 200 \
  --out outputs/treevqg_eval_test_task/metrics.json
```

Lưu ý đường dẫn: `m2w-metrics` mặc định đọc `outputs/eval_<split>/`, còn TreeVQG ghi
`outputs/treevqg_eval_<split>/` — luôn truyền `--predictions` và `--out` rõ ràng.

Nếu chưa có GPU, dùng API làm answerer cho cả prediction và ceiling; **không** dùng chính
model sinh câu hỏi làm answerer (vòng lặp tự khen).

---

## 4. Quy trình chạy benchmark

### 4.1 Cố định mẫu

Tạo **một** file đánh giá, dùng cho mọi model:

```bash
uv run python -m mind2web_vqg.treevqg.evaluate sample \
  --examples data/processed/treevqg/v0/test_task/examples.jsonl \
  --per-level 100 100 100 --seed 42 \
  --out data/processed/treevqg/v0/test_task/bench_300.jsonl
```

Nếu chưa có lệnh `sample`, viết script nhỏ; yêu cầu: stratified theo level, seed cố định,
giữ `id`.

### 4.2 Sinh dự phòng

```bash
uv run m2w-eval-treevqg \
  --split test_task \
  --examples data/processed/treevqg/v0/test_task/bench_300.jsonl \
  --model api/gpt-4o-mini \
  --out outputs/bench/gpt-4o-mini/test_task
```

### 4.3 Chấm

```bash
uv run m2w-metrics \
  --predictions outputs/bench/gpt-4o-mini/test_task/predictions.json \
  --out outputs/bench/gpt-4o-mini/test_task/metrics.json
```

### 4.4 Báo cáo

Mỗi lần chạy phải có:

- `metrics.json` tổng + `by_category` / `by_level`;
- số mẫu mỗi level;
- decoding settings (temperature 0 nếu API, `max_new_tokens`, prompt version);
- model version/date;
- `git_commit` + `manifest.json` của dataset.

Macro-average 3 level, **không** lấy trung bình cộng đè lên mất cân bằng.

---

## 5. Ý nghĩa thống kê

- Báo cáo **bootstrap 95% CI** (1000 lần) cho metric chính.
- So sánh 2 model: paired bootstrap trên cùng mẫu, không so 2 tập khác nhau.
- Với 300 mẫu, chênh lệch < 2 điểm BLEU thường không có ý nghĩa; đừng viết “vượt trội”.

---

## 6. Test cho metric mới

```python
def test_meteor_perfect_match():
    assert meteor("save the file", ["save the file"]) > 0.99

def test_round_trip_uses_reference_ceiling():
    ...
```

Không cần gọi model thật; dùng fake model như `tests/test_metrics.py` hiện có.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `metrics.py` | thêm METEOR/CIDEr nếu dùng, giữ `compute_metrics` ổn định |
| `treevqg/evaluate.py` | thêm `sample` (stratified) nếu chưa có |
| `docs/treevqg/benchmark-protocol.md` | mới: bản protocol chính thức |
| `tests/test_metrics.py` | test metric mới |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_metrics.py tests/test_treevqg.py -q
uv run ruff check src tests
uv run m2w-metrics --help
```

---

## Tiêu chí xong

- [ ] Có `benchmark-protocol.md` mô tả input/output/metric/quy trình.
- [ ] Có file mẫu cố định 300 dòng (100/100/100) với seed.
- [ ] Answerability có cả prediction và ceiling.
- [ ] Báo cáo tách L1/L2/L3 + macro average.
- [ ] Có ít nhất một metric mới (METEOR hoặc level alignment) nếu dùng trong báo cáo.

---

## Cạm bẫy

- **Đừng dùng `target` làm một phần prompt.** Đó là rò rỉ đáp án.
- **Đừng so BLEU giữa hai bộ reference khác nhau.** Cùng file, cùng thứ tự.
- **Đừng báo answerability mà không có ceiling**; ceiling thấp nghĩa là answerer kém, không
  phải câu hỏi hay.
- **Đừng để mỗi baseline dùng một sample khác nhau** vì “tiện”.
- **Đừng chọn metric sau khi xem kết quả.** Chốt trước, ghi vào protocol.
