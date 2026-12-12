# MVP — TreeVQG chạy được trong một buổi

Mục tiêu: có một **tập dữ liệu 3 mức + một lần eval** trên vài mẫu, để chứng minh định
nghĩa của paper là khả thi trước khi đầu tư vào dataset/benchmark hoàn chỉnh.

Phạm vi chính của repo là **dataset + benchmark**, không phải method. Structural Transformer
Encoder, vision encoder, các loss và huấn luyện nằm ngoài phạm vi; nếu cần, xem
[`plan/optional-method/`](plan/optional-method/). Lộ trình chính ở [`plan.md`](plan.md)
(mỗi ngày một file trong [`plan/`](plan/)).

---

## 1. Định nghĩa hoàn thành (Definition of Done)

- [ ] `m2w-build-treevqg --split test_task --limit 5` sinh ra `examples.jsonl` có **cả 3 level**.
- [ ] Mỗi dòng có `tree.anchor` trỏ tới một node tồn tại trong `tree.nodes`.
- [ ] Mỗi dòng có `target` kết thúc bằng `?` và `answer` không rỗng.
- [ ] `m2w-eval-treevqg --max-samples 3` ghi `predictions.json` + `metrics.json`, có
      breakdown theo L1/L2/L3.
- [ ] `uv run pytest tests/test_treevqg.py` xanh.
- [ ] `stats.json` cho biết lý do bỏ mẫu (không HTML, thiếu ảnh, không có anchor...).

---

## 2. Chuẩn bị dữ liệu (một lần)

Cần **hai** nguồn, vì Mind2Web JSON có HTML còn Multimodal-Mind2Web parquet có ảnh:

```bash
# 1) JSON gốc: cleaned_html, pos_candidates, action history
uv run m2w-download

# 2) Ảnh chụp màn hình theo từng action
uv run m2w-download-mm --splits test_task

# 3) Parquet -> data/processed/multimodal/<split>/{images,examples.jsonl}
uv run m2w-mm-export --split test_task --limit 5
```

Kiểm tra nhanh:

```bash
uv run python -m mind2web_vqg.paths   # đường dẫn thật đang dùng
```

---

## 3. Build tập TreeVQG

```bash
# 5 action -> tối đa 15 câu hỏi (5 cho mỗi level)
uv run m2w-build-treevqg --split test_task --limit 5

# Chỉ một level, cây nhỏ hơn cho prompt ngắn
uv run m2w-build-treevqg --split test_task --limit 5 --levels L1 --max-tree-nodes 400
```

Kết quả:

```
data/processed/treevqg/test_task/
├── examples.jsonl      # {id, level, input, target, answer, image, tree, meta}
└── stats.json          # số mẫu theo level + lý do bỏ + kích thước cây
```

`stats.json` là thứ cần đọc trước khi tin dữ liệu:

```json
{
  "matched_actions": 5,
  "built_examples": 15,
  "by_level": {"L1": 5, "L2": 5, "L3": 5},
  "skipped": {},
  "tree": {"mean_nodes": 212.4, "max_nodes": 380, "mean_max_depth": 12.2}
}
```

### Xem thử một dòng

```bash
uv run python -c "import json; r=json.loads(open('data/processed/treevqg/test_task/examples.jsonl',encoding='utf-8').readline()); print(r['level']); print(r['target']); print('ANSWER:', r['answer']); print(r['input'])"
```

Câu hỏi tự kiểm tra:

- Outline có dấu `*` đúng node không?
- `answer` có thực sự nhìn thấy trên ảnh không (L1/L2) hoặc đúng lịch sử không (L3)?
- Nếu `target_matched=false`, câu hỏi vẫn hợp lệ nhưng không bám action gốc — ghi lại.

---

## 4. Eval baseline (không cần GPU)

```bash
# API (cần OPENAI_API_KEY; dùng .env)
uv run m2w-eval-treevqg --split test_task --model api/gpt-4o-mini --max-samples 6

# Hoặc VLM local nếu đã có weights
uv run m2w-eval-treevqg --split test_task --model vlm/Qwen/Qwen3.5-9B --max-samples 6
```

Kết quả: `outputs/treevqg_eval_test_task/{predictions.json,metrics.json}`.
`metrics.json` có `by_category` / `by_level` cho từng mức.

Đây là **baseline để so sánh**, chưa phải kết quả nghiên cứu: model chỉ thấy outline
text/ảnh, chưa có structural encoder. Benchmark hoàn chỉnh cần thêm human validation,
protocol và báo cáo leakage (Ngày 8–12).

---

## 5. Kiểm tra tự động

```bash
uv run pytest tests/test_treevqg.py -q   # parser, level, template, builder, metrics
uv run ruff check src tests
```

---

## 6. Khi có lỗi

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
| --- | --- | --- |
| `FileNotFoundError: ... multimodal/.../examples.jsonl` | chưa export ảnh | chạy `m2w-mm-export --split ... --limit ...` |
| `matched_actions: 0` | `action_uid` không khớp, hoặc split chưa download | kiểm tra `stats.json`, chạy `m2w-download` |
| `by_level` thiếu `L1`/`L2` | cây quá nông / không có control | xem `skipped`; thử `--html raw` hoặc tăng `--max-tree-nodes` |
| `missing_image` lớn | ảnh bị xoá hoặc `MIND2WEB_DATA_DIR` đổi | chạy lại `m2w-mm-export`; kiểm tra `python -m mind2web_vqg.paths` |
| Prompt dài, model trả lời lan man | outline quá nhiều node | giảm `--max-lines 30`, `--max-tree-nodes 400` |

---

## 7. Sau MVP

Thứ tự đúng (mục lục ở [`plan.md`](plan.md), chi tiết từng ngày trong [`plan/`](plan/)):

1. Đo chất lượng parser/level trên 50–200 mẫu thật, sửa parser.
2. Thay template bằng LMM generation + contrastive filtering (Sentence-BERT).
3. Thêm bbox bằng Playwright để bật câu hỏi `region` cho mọi node.
4. Human validation: rubric, agreement, pass rate theo level.
5. Chốt evaluation protocol + metric + baseline text-only/multimodal.
6. Audit dataset, kiểm tra split/leakage, đóng gói release + viết báo cáo benchmark.
