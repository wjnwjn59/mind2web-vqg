# Ngày 7 — Freeze dataset v0 + baseline

**Mục tiêu:** chốt một phiên bản dữ liệu **không sửa nữa** để mọi thí nghiệm sau so sánh
trên cùng một tập; chạy baseline API + VLM.

**Input:** parser/level/synth/filter đã ổn (Ngày 2–6).
**Output:** `data/processed/treevqg/<split>/` + `manifest.json` + `docs/treevqg/dataset-v0.md`
+ `outputs/treevqg_eval_*`.

**Quan trọng:** từ đây, thay đổi schema `tree` phải có version mới (`v1`), không sửa `v0`.

---

## 1. Chọn phạm vi

Khuyến nghị:

| Tập | Số task | Mục đích |
| --- | --- | --- |
| `train` | 1009 | split cho người dùng benchmark tự huấn luyện (repo này không train) |
| `test_task` | 252 | báo cáo chính |
| `test_website` | 177 | cross-website |
| `test_domain` | 912 | cross-domain |

Số **action** lớn hơn số task 3–10 lần; `--limit` đếm theo hàng export (action), không theo
task.

Nếu thời gian hạn chế: freeze `train` 500 action + `test_task` trước; các split còn lại sau.

Mind2Web **không có split `val`**. Tự tách ~10% action từ `train` (theo `annotation_id`,
không cắt theo hàng) thành `val`, và ghi cách tách vào manifest. Dùng `val` để chọn
checkpoint/hyperparameter; chỉ báo cáo số trên test.

---

## 2. Build

```bash
# 1) ảnh (nếu chưa)
uv run m2w-mm-export --split train --limit 0
uv run m2w-mm-export --split test_task --limit 0

# 2) TreeVQG
uv run m2w-build-treevqg --split train --limit 0
uv run m2w-build-treevqg --split test_task --limit 0
```

Lưu ý `--limit 0` = toàn bộ split (đúng quy ước của repo).

Nếu dùng LLM synth, chạy trong `screen` và theo dõi cache:

```bash
screen -S "<servername>_treevqg_build"
uv run m2w-build-treevqg --split train --limit 0 --synth llm --filter
```

---

## 3. Tạo `manifest.json`

Thêm script nhỏ `treevqg/manifest.py` hoặc làm thủ công bằng Python:

```python
import hashlib, json, subprocess
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    for chunk in iter(lambda: open(path, "rb").read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()

manifest = {
    "dataset": "treevqg-v0",
    "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
    "split": "test_task",
    "examples": str(path),
    "sha256": sha256(path),
    "rows": sum(1 for _ in open(path, encoding="utf-8")),
    "params": {"html": "cleaned", "synth": "llm", "filter": True},
}
Path(path).with_name("manifest.json").write_text(json.dumps(manifest, indent=2))
```

`manifest.json` là thứ dán vào phụ lục báo cáo để tái lập.

---

## 4. Baseline nhanh (bản đầy đủ ở Ngày 11)

Hai baseline tối thiểu:

```bash
# API
OPENAI_API_KEY=... uv run m2w-eval-treevqg --split test_task \
  --model api/gpt-4o-mini --max-samples 100

# VLM nền (chưa fine-tune)
CUDA_VISIBLE_DEVICES=1 uv run m2w-eval-treevqg --split test_task \
  --model vlm/Qwen/Qwen3.5-9B --max-samples 100
```

Nếu chỉ có 100 mẫu, lấy **cùng 100 mẫu** cho mọi baseline (cùng file, cùng thứ tự). Tốt
nhất: tách `examples_v0_100.jsonl` một lần và dùng lại.

Ghi lại:

| Model | L1 ROUGE-L | L2 ROUGE-L | L3 ROUGE-L | well-formed |
| --- | --- | --- | --- | --- |
| API | | | | |
| Base VLM | | | | |

---

## 5. Viết `docs/treevqg/dataset-v0.md`

Mẫu:

```markdown
# Dataset v0

- Ngày freeze: 2026-...
- Git commit: ...
- Nguồn: Mind2Web cleaned_html + Multimodal-Mind2Web screenshots
- Split / số dòng: ...
- Synth: rule | llm (model ...)
- Filter: on/off, ngưỡng ...
- `stats.json`: by_level, skipped, tree size
- Baseline: bảng trên
- Giới hạn đã biết: bbox coverage, L2 missing, ...
- Lệnh tái lập: ...
```

---

## 6. Đóng băng

- [ ] Copy `examples.jsonl` sang `data/processed/treevqg/v0/<split>/` (hoặc tag git).
- [ ] Không sửa file gốc nữa; mọi thử nghiệm đọc bản v0.
- [ ] Ghi `sha256` vào manifest.
- [ ] Nếu phải sửa schema, tạo `v1` và giữ `v0` để so sánh.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/manifest.py` | mới (hoặc script trong `notebooks/`) |
| `docs/treevqg/dataset-v0.md` | mới |
| `outputs/treevqg_eval_*` | baseline |

---

## Lệnh kiểm tra

```bash
uv run pytest -q
uv run ruff check src tests
uv run m2w-eval-treevqg --split test_task --model api/gpt-4o-mini --max-samples 5
```

---

## Tiêu chí xong

- [ ] Có `manifest.json` (git commit + sha256 + params).
- [ ] Có `dataset-v0.md` với stats + baseline.
- [ ] `v0` không bị sửa sau ngày này.
- [ ] Baseline chạy được bằng một lệnh copy-paste.

---

## Cạm bẫy

- **Đừng “tiện tay” sửa template rồi build lại cùng thư mục.** Tạo `v1`.
- **Đừng so baseline trên các tập mẫu khác nhau.** Metric sẽ vô nghĩa.
- **Đừng bỏ qua `skipped`.** Nếu L2 thiếu 40% vì lỗi parser, baseline L2 sẽ đẹp giả tạo.
