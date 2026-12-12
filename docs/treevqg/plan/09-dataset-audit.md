# Ngày 9 — Dataset audit & error analysis

**Mục tiêu:** tìm lỗi hệ thống trong dataset **trước khi freeze/release**: rò rỉ đáp án, câu
lặp template, mất cân bằng level, mẫu không trả lời được. Đây là phần “phản biện chính
mình” của một benchmark paper.

**Input:** dataset v0 nháp + kết quả human validation (Ngày 8).
**Output:** `docs/treevqg/audit.md` + `outputs/treevqg_audit/` (số liệu + hình).

---

## 1. Kiểm tra tự động

Viết `treevqg/audit.py` chạy trên `examples.jsonl` và in/tạo JSON:

### 1.1 Cân bằng

| Số đo | Câu hỏi |
| --- | --- |
| `n` theo level | có đủ 3 level không? |
| `n` theo split | test_task/test_website/test_domain |
| `n` theo website/domain | có site nào chiếm > 20%? |
| `meta.target_matched` | tỉ lệ bám action gốc |

### 1.2 Rò rỉ đáp án

- `answer` xuất hiện nguyên văn trong `target`? (đặc biệt L1: “What is the button labelled
  Save?” → answer “Save” nằm trong câu hỏi → quá dễ)
- `answer` trùng với task instruction?
- `answer` là chuỗi generic: “button”, “click”, “yes”, “none”?
- `target` chứa chính `input` hoặc tên level?

Ngưỡng: **< 10%** câu có answer nằm trong question. Nếu cao hơn, sửa template/prompt.

### 1.3 Trùng lặp

- exact duplicate trên `(level, normalized target)`;
- near-duplicate: TF-IDF cosine > 0.9 hoặc embedding > 0.9;
- duplicate `(image, answer)` — cùng ảnh, cùng đáp án nhưng câu khác.

Báo cáo số cặp và top 20 ví dụ.

### 1.4 Thiên lệch template

- top 10 cụm mở đầu (`What text is shown...`, `Which element...`);
- nếu một mẫu chiếm > 30% một level → dataset đang học template, không học ngữ nghĩa.

### 1.5 Nhiễm level

Heuristic:

| Level | Dấu hiệu sai |
| --- | --- |
| L1 | câu nhắc “page”, “form”, “screen”, hoặc nhiều element |
| L2 | câu chỉ nhắc một element đơn lẻ, không có quan hệ container |
| L3 | câu không cần history, chỉ hỏi text trên ảnh |

Đếm tỉ lệ theo từng dấu hiệu; đối chiếu với 50 mẫu người chấm (Ngày 8).

### 1.6 Độ dài & dạng đáp án

- số từ câu hỏi (3–40);
- `answer_type` / `hint` distribution;
- câu hỏi quá ngắn (< 4 từ) hoặc quá dài (> 40 từ).

### 1.7 Ảnh

- file tồn tại, mở được, kích thước > 0;
- ảnh trùng hash (cùng screenshot cho nhiều action — có thể đúng, nhưng đếm);
- tỉ lệ `bbox` coverage.

---

## 2. Mẫu audit tối thiểu

Script nên tạo:

```json
{
  "n": 3000,
  "by_level": {"L1": 1000, "L2": 1000, "L3": 1000},
  "answer_in_question_rate": 0.07,
  "exact_duplicate_pairs": 12,
  "near_duplicate_pairs": 41,
  "top_prefix": ["what text is shown ...", "which element ..."],
  "generic_answer_rate": 0.02,
  "image_missing": 0,
  "bbox_coverage": 0.31
}
```

Xuất thêm CSV/PNG cho báo cáo nếu có thời gian.

---

## 3. Đọc lỗi thủ công

Lấy ngẫu nhiên 30 mẫu **bị cảnh báo** + 30 mẫu bình thường, đọc và gán mã:

| Mã | Lỗi | Hành động |
| --- | --- | --- |
| D1 | answer nằm trong câu hỏi | sửa template/prompt |
| D2 | câu generic | lọc (Ngày 6) |
| D3 | trùng ý | dedupe |
| D4 | sai level | sửa anchor/câu hỏi |
| D5 | answer không có trên ảnh | bỏ hoặc sửa answer |
| D6 | câu quá dài/tối nghĩa | lọc/viết lại |
| D7 | ảnh lỗi | bỏ |

Ghi tỉ lệ từng mã; đây là bảng error analysis cho paper.

---

## 4. Quyết định: giữ v0 hay tạo v1

- Nếu lỗi **cục bộ** (< 5%): sửa bằng filter, giữ v0, ghi log.
- Nếu lỗi **hệ thống** (template/level/answer): tạo `v1`, build lại, chạy lại audit.
- Không sửa lén file v0; luôn version hoá.

---

## 5. Viết `docs/treevqg/audit.md`

Cấu trúc:

```markdown
# Dataset audit — v0

## 1. Quy mô & cân bằng
## 2. Rò rỉ đáp án
## 3. Trùng lặp
## 4. Thiên lệch template
## 5. Nhiễm level
## 6. Chất lượng ảnh/bbox
## 7. Lỗi thủ công (D1–D7)
## 8. Quyết định (giữ v0 / tạo v1)
## 9. Việc còn lại
```

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/audit.py` | mới: các check + JSON/CSV |
| `docs/treevqg/audit.md` | mới |
| `outputs/treevqg_audit/` | số liệu, hình |
| `treevqg/filter.py` | dùng lại cho D2/D3 nếu cần |

---

## Lệnh kiểm tra

```bash
uv run python -m mind2web_vqg.treevqg.audit \
  --examples data/processed/treevqg/v0/test_task/examples.jsonl \
  --out outputs/treevqg_audit/test_task
uv run pytest tests/test_treevqg.py -q
```

---

## Tiêu chí xong

- [ ] Có JSON audit với 7 nhóm số đo.
- [ ] Có top 20 ví dụ cho rò rỉ/trùng lặp.
- [ ] Có 60 mẫu đọc thủ công, gán D1–D7.
- [ ] Có quyết định rõ: giữ v0 hay tạo v1.
- [ ] `audit.md` có số liệu, không chỉ nhận xét.

---

## Cạm bẫy

- **Đừng chỉ nhìn `stats.json`.** Nó không phát hiện answer nằm trong câu hỏi.
- **Đừng coi mọi ảnh trùng là lỗi.** Nhiều action trên cùng trang dùng cùng screenshot;
  chỉ báo động nếu cùng ảnh + cùng đáp án + câu khác nhau.
- **Đừng sửa dataset mà không ghi version.** Mọi con số baseline sẽ mất ý nghĩa.
- **Đừng đánh giá “ổn” bằng mắt trên 5 mẫu.** 30–60 mẫu mới thấy mẫu lỗi.
