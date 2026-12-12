# Ngày 1 — Chạy MVP và đọc kết quả

**Mục tiêu:** chứng minh pipeline TreeVQG chạy end-to-end trên máy của bạn, và biết dữ liệu
sai ở đâu trước khi sửa bất cứ thứ gì.

**Input:** repo sạch, đã `uv sync`.
**Output:** `data/processed/treevqg/test_task/{examples.jsonl,stats.json}` + ghi chú lỗi.

**Thời lượng gợi ý:** 2–3 giờ.

---

## Các bước

### 1. Chuẩn bị dữ liệu

MVP cần **hai** nguồn:

```bash
uv run m2w-download                       # JSON gốc: cleaned_html + candidates
uv run m2w-download-mm --splits test_task # parquet: screenshot từng action
uv run m2w-mm-export --split test_task --limit 5
```

Kiểm tra đường dẫn thật đang dùng (tránh tải sai chỗ):

```bash
uv run python -m mind2web_vqg.paths
```

### 2. Build 5 action

```bash
uv run m2w-build-treevqg --split test_task --limit 5
```

Đọc output console:

```
[treevqg] 5/5 action(s) matched, 15 example(s)
  L1=5  L2=5  L3=5
```

Nếu `matched` < `exported`, xem `stats.json` mục `skipped`.

### 3. Đọc `stats.json`

Ghi lại 4 con số:

- `by_level` — mỗi level có bao nhiêu mẫu;
- `skipped` — lý do bỏ (`no_html`, `missing_image`, `no_anchor:L2`, ...);
- `tree.mean_nodes` / `tree.mean_max_depth` — cây Mind2Web thực tế nông/sâu bao nhiêu;
- `matched_actions` — join `action_uid` có đúng không.

### 4. Đọc 5 dòng JSONL

```bash
uv run python - <<'PY'
import json
path = "data/processed/treevqg/test_task/examples.jsonl"
for line in open(path, encoding="utf-8"):
    row = json.loads(line)
    print("=" * 60)
    print("LEVEL:", row["level"])
    print("Q:", row["target"])
    print("A:", row["answer"])
    print("ANCHOR:", row["meta"]["anchor_tag"], row["meta"]["anchor_depth"])
    print("TREE NODES:", row["meta"]["tree_nodes"])
    print(row["input"][:500])
PY
```

Với mỗi dòng, trả lời 3 câu:

1. `*` có đánh đúng node không?
2. `answer` có thật sự nhìn thấy trên ảnh (L1/L2) hoặc đúng lịch sử (L3) không?
3. `target_matched = false` à? Nếu có, câu hỏi vẫn hợp lệ nhưng không bám action gốc.

### 5. Ghi lại lỗi

Tạo `docs/treevqg/log/YYYY-MM-DD.md` theo mẫu trong [`../plan.md`](../plan.md).
Phân loại lỗi:

| Mã | Nghĩa | Ví dụ |
| --- | --- | --- |
| `P1` | parser sai cấu trúc | form bị nuốt, text dính vào container |
| `P2` | parser đúng nhưng thiếu label | `<div role=button>` không có text |
| `A1` | anchor sai level | L2 trả về `document` thay vì form |
| `Q1` | câu hỏi tối nghĩa | “What is this?” |
| `Q2` | đáp án không có trên ảnh | answer lấy từ task text |

Lỗi `P*` → Ngày 2. Lỗi `A*` → Ngày 3. Lỗi `Q*` → Ngày 4.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `src/mind2web_vqg/treevqg/build.py` | chỉ đọc, chưa sửa |
| `src/mind2web_vqg/treevqg/templates.py` | chỉ đọc, chưa sửa |
| `docs/treevqg/log/...` | ghi kết quả |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg.py -q
uv run ruff check src tests
```

---

## Tiêu chí xong

- [ ] Có `examples.jsonl` với **cả 3 level**.
- [ ] `stats.json` có `by_level` và `skipped`.
- [ ] Đã đọc 5 dòng và ghi ít nhất 3 lỗi cụ thể (không ghi “nhìn chung ổn”).
- [ ] Test + lint xanh.

---

## Cạm bẫy

- **`matched_actions: 0`**: thường do chưa `m2w-download` đúng split, hoặc `MIND2WEB_DATA_DIR`
  trỏ sai. Chạy `python -m mind2web_vqg.paths` trước.
- **Ảnh không có**: `m2w-mm-export` chỉ export metadata nếu ảnh đã tồn tại nhưng lần đầu vẫn
  cần parquet. Kiểm tra `data/processed/multimodal/<split>/images/` không rỗng.
- **Không nên sửa code ngay.** Ngày 1 chỉ đo; sửa khi đã có danh sách lỗi.
