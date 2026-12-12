# Ngày 13 — Đóng gói dataset & benchmark để phát hành

**Mục tiêu:** người khác tải về, chạy được baseline trong 10 phút, và hiểu rõ dataset được
xây thế nào. Đây là “sản phẩm” của hướng benchmark.

**Input:** dataset v0/v1 đã audit (Ngày 9) + split/leakage (Ngày 12).
**Output:** thư mục release + dataset card + datasheet + loader + checksums.

---

## 1. Cấu trúc release

```text
treevqg-v0/
├── README.md                 # quickstart, 3 lệnh
├── dataset_card.md           # HF-style card
├── datasheet.md              # motivations, composition, collection, uses
├── LICENSE / NOTICE          # theo Mind2Web gốc
├── manifest.json             # git commit, params, sha256
├── stats.json                # theo split/level
├── examples/
│   ├── train.jsonl
│   ├── test_task.jsonl
│   ├── test_website.jsonl
│   └── test_domain.jsonl
├── images/                   # hoặc trỏ tới nguồn gốc nếu license không cho redistribute
└── load.py                   # loader tối giản, không phụ thuộc repo
```

Nếu không được phép phát hành lại ảnh, ghi rõ: “tải ảnh từ Multimodal-Mind2Web theo
hướng dẫn, rồi chạy script join”. Đừng giả vờ dataset tự chứa ảnh.

---

## 2. Dataset card (HF-style)

Các mục bắt buộc:

```markdown
# TreeVQG v0

## Motivation
## Composition        (3 level, splits, số mẫu, ngôn ngữ, ngôn ngữ hình ảnh)
## Collection         (Mind2Web, cleaned_html, screenshots, parser, LMM/rule)
## Preprocessing      (prune, anchor, template, filter, human validation)
## Uses               (benchmark VQG, evaluation; không dùng cho hành vi thật)
## Biases / Risks     (website/domain bias, PII trong screenshot, template bias)
## Limitations        (bbox coverage, L2 missing, L3 history)
## Maintenance        (version, contact, cách báo lỗi)
## Citation
```

Ghi **số liệu thật** từ `stats.json`/audit, không viết “large-scale” chung chung.

---

## 3. Datasheet

Trả lời ngắn gọn:

| Câu hỏi | Nội dung |
| --- | --- |
| Vì sao tạo dataset? | benchmark VQG theo 3 mức cấu trúc UI |
| Ai tạo, tài trợ? | |
| Dữ liệu gốc? | Mind2Web + Multimodal-Mind2Web |
| Quy trình? | parse → anchor → synth → filter → human validation |
| Người tham gia? | annotator, số lượng, trả công (nếu có) |
| Dùng được cho gì? | đánh giá VQG, nghiên cứu UI grounding |
| Không dùng cho gì? | tự động điều khiển web thật, dữ liệu cá nhân |
| Rủi ro? | screenshot chứa thông tin nhạy cảm, bias website |
| Giới hạn? | |

---

## 4. Loader tối giản

`load.py` chỉ dùng stdlib để người dùng không phải cài repo:

```python
import json
from pathlib import Path

def load_split(root: str, split: str) -> list[dict]:
    path = Path(root) / "examples" / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    for row in rows:
        anchor = row["tree"]["anchor"]
        assert 0 <= anchor < len(row["tree"]["nodes"]), row["id"]
    return rows
```

Thêm `README.md` quickstart:

```python
rows = load_split("treevqg-v0", "test_task")
print(rows[0]["level"], rows[0]["target"], rows[0]["answer"])
```

---

## 5. Checksums & versioning

```bash
uv run python - <<'PY'
import hashlib, json
from pathlib import Path
root = Path("treevqg-v0")
files = {}
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name != "checksums.json":
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        files[str(path.relative_to(root))] = h
Path(root / "checksums.json").write_text(json.dumps(files, indent=2))
PY
```

Quy ước version:

- `v0`: bản freeze đầu tiên, dùng cho baseline paper.
- `v1`: sửa lỗi hệ thống (level/template/answer); **không** ghi đè v0.
- Mỗi version có `manifest.json` riêng.

---

## 6. License & an toàn

- Đọc license của `osunlp/Mind2Web` và Multimodal-Mind2Web trước khi phát hành.
- Nếu license không cho redistribute ảnh: phát hành JSONL + script tải/ghép ảnh.
- Kiểm tra screenshot có chứa email/tên/số điện thoại không; nếu có, ghi cảnh báo.
- Không đóng gói API key, `.env`, hay output có prompt nội bộ.

---

## 7. Upload (tuỳ chọn)

```bash
# chỉ chạy khi đã có quyền và license rõ ràng
huggingface-cli upload <org>/treevqg-v0 treevqg-v0 --repo-type dataset
```

Không cần upload trong ngày này; mục tiêu là **gói đủ để upload**.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg-v0/` (hoặc `data/release/`) | thư mục release |
| `docs/treevqg/dataset-card.md` | card |
| `docs/treevqg/datasheet.md` | datasheet |
| `treevqg/load.py` | loader tối giản + test |
| `manifest.json`, `checksums.json` | tái lập |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg.py -q
uv run python -c "from treevqg.load import load_split; print(len(load_split('treevqg-v0','test_task')))"
```

---

## Tiêu chí xong

- [ ] Có thư mục release đủ file, không thiếu split nào đã công bố.
- [ ] `dataset_card.md` có số liệu thật + limitations.
- [ ] `datasheet.md` trả lời đủ 8 câu hỏi.
- [ ] Loader chạy chỉ với stdlib.
- [ ] Có `manifest.json` + `checksums.json`.
- [ ] License/terms rõ ràng; ảnh không bị phát hành sai.

---

## Cạm bẫy

- **Đừng tự đặt license mới** cho dữ liệu phái sinh khi chưa đọc license gốc.
- **Đừng phát hành ảnh nếu terms không cho.** JSONL + hướng dẫn join là đủ.
- **Đừng để loader phụ thuộc `mind2web_vqg`.** Người dùng benchmark không cần cài repo.
- **Đừng quên `checksums.json`.** Không có thì không ai kiểm tra được file hỏng.
- **Đừng ghi “benchmark chuẩn”** khi chưa có human validation + leakage report.
