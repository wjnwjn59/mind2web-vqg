# Ngày 8 — Human validation & annotation guideline

**Mục tiêu:** chứng minh dataset **đáng tin** bằng người thật, không chỉ bằng metric tự động.
Đây là bước biến “JSONL sinh tự động” thành “benchmark có kiểm chứng”.

**Input:** dataset ứng viên (v0 nháp), 300–500 dòng lấy stratified theo level.
**Output:** annotation guideline + bảng annotation + agreement + pass rate theo level.

**File mới:** `docs/treevqg/annotation-guideline.md`, `treevqg/validate.py` (sample + merge).

---

## 1. Lấy mẫu

Không annotate toàn bộ nếu dataset lớn. Lấy mẫu có chủ đích:

| Level | Số mẫu | Ghi chú |
| --- | --- | --- |
| L1 | 120 | ưu tiên đủ loại control: button/link/input/select |
| L2 | 120 | ưu tiên nhiều loại container: form/card/table/nav |
| L3 | 60 | ưu tiên workflow dài (≥ 3 bước) |

Giữ nguyên `id` để merge lại. Ghi seed vào file mẫu.

```bash
uv run python -m mind2web_vqg.treevqg.validate sample \
  --examples data/processed/treevqg/v0/test_task/examples.jsonl \
  --per-level 120 120 60 --seed 42 \
  --out data/annotations/v0/sample.jsonl
```

Nếu chưa có script, dùng đoạn Python ngắn và lưu `sample.jsonl`; điều quan trọng là **có
seed và tái lập được**.

---

## 2. Rubric

Chấm 4 tiêu chí, mỗi tiêu chí 1–5 (riêng answer correctness là `correct | partial | wrong`):

| Tiêu chí | Câu hỏi cho annotator | 1 | 5 |
| --- | --- | --- | --- |
| Grammaticality | Câu có tự nhiên, đúng ngữ pháp? | sai rõ | tự nhiên |
| Visual grounding | Chỉ nhìn ảnh có trả lời được? | không thể | chắc chắn |
| Level alignment | Câu đúng phạm vi L1/L2/L3? | sai level | đúng hoàn toàn |
| Answer correctness | `answer` có đúng với ảnh/lịch sử? | sai | đúng |

Quy ước:

- **L1:** câu chỉ hỏi về control được đánh dấu `*`, không hỏi cả trang.
- **L2:** câu hỏi về quan hệ/nội dung trong container, không hỏi một element ngoài container.
- **L3:** câu hỏi về tiến độ/lịch sử; đáp án phải suy ra từ `history`, không chỉ từ ảnh.
- Nếu `answer` không nhìn thấy trên ảnh (L1/L2) → `Visual grounding ≤ 2` và
  `Answer correctness = wrong`, kể cả câu hỏi nghe hợp lý.

Viết rubric này thành `docs/treevqg/annotation-guideline.md` kèm 5 ví dụ mỗi level
(2 tốt, 2 xấu, 1 borderline). Đây là tài liệu cho annotator và cho phụ lục báo cáo.

---

## 3. Pilot và calibration

1. Chọn 20 mẫu (7/7/6), 2 annotator chấm độc lập.
2. So sánh; chỗ lệch ≥ 2 điểm phải thảo luận và viết lại quy tắc.
3. Chỉ khi hiểu nhau mới chấm tập chính.

Ghi lại các quyết định vào guideline, không để trong đầu.

---

## 4. Chấm và tính agreement

- 2 annotator độc lập, không thấy nhãn của nhau.
- Với thang 1–5: dùng **ICC(2,k)** hoặc weighted Cohen's kappa.
- Với answer correctness (3 lớp): Cohen's kappa.
- Mục tiêu tối thiểu: **kappa ≥ 0.6** (substantial). Nếu thấp hơn, rubric còn mơ hồ.

Báo cáo:

| Tiêu chí | Agreement | Ghi chú |
| --- | --- | --- |
| Grammaticality | | |
| Visual grounding | | |
| Level alignment | | |
| Answer correctness | | |

Nếu một tiêu chí có agreement thấp, **đừng công bố điểm trung bình** của tiêu chí đó như
sự thật; sửa rubric rồi chấm lại một phần.

---

## 5. Tổng hợp pass rate

Định nghĩa “đạt” (điều chỉnh nếu cần, nhưng phải cố định trước khi xem kết quả):

- Grammaticality ≥ 4
- Visual grounding ≥ 4
- Level alignment ≥ 4
- Answer correctness = `correct`

Báo cáo theo level:

| Level | n | Pass | Grammar | Grounding | Level | Answer |
| --- | --- | --- | --- | --- | --- | --- |
| L1 | | | | | | |
| L2 | | | | | | |
| L3 | | | | | | |
| Tổng | | | | | | |

Ngưỡng release gợi ý: **≥ 80% pass mỗi level**. Nếu L3 thấp hơn, xem lại cách sinh câu hỏi
workflow trước khi tăng số lượng.

---

## 6. Phân loại lỗi để sửa dữ liệu

| Mã | Lỗi | Hành động |
| --- | --- | --- |
| H1 | câu hỏi không trả lời được bằng ảnh | sửa template/prompt, thêm kiểm tra answer |
| H2 | answer sai/không tồn tại | bỏ mẫu hoặc sửa answer từ DOM |
| H3 | sai level | sửa anchor hoặc câu hỏi |
| H4 | câu tối nghĩa/ngữ pháp kém | lọc hoặc viết lại |
| H5 | trùng ý với mẫu khác | dedupe (Ngày 6) |

Lưu danh sách `id` lỗi để chạy lại filter và build v1 nếu cần.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/validate.py` | mới: sample stratified, merge annotation, tính pass/agreement |
| `docs/treevqg/annotation-guideline.md` | mới: rubric + ví dụ |
| `data/annotations/v0/` | sample + kết quả chấm (không commit dữ liệu người) |
| `docs/treevqg/audit.md` | nhận phần pass rate (Ngày 9) |

---

## Lệnh kiểm tra

```bash
uv run python -m mind2web_vqg.treevqg.validate sample --help
uv run python -m mind2web_vqg.treevqg.validate report \
  --sample data/annotations/v0/sample.jsonl \
  --annotator-a data/annotations/v0/a.jsonl \
  --annotator-b data/annotations/v0/b.jsonl
uv run pytest tests/test_treevqg.py -q
```

---

## Tiêu chí xong

- [ ] Có guideline với rubric + 15 ví dụ.
- [ ] Có ít nhất 2 annotator chấm độc lập trên ≥ 200 mẫu.
- [ ] Có agreement cho cả 4 tiêu chí.
- [ ] Có pass rate theo L1/L2/L3.
- [ ] Có danh sách `id` lỗi H1–H5 để sửa dữ liệu.

---

## Cạm bẫy

- **Đừng để người tạo dữ liệu tự chấm mà không có rubric.** Họ sẽ thấy câu mình sinh ra là
  đúng.
- **Đừng ẩn nguồn (rule vs LLM) nếu chấm công bằng.** Annotator nên chấm mù nguồn.
- **Đừng báo “trung bình 4.2” khi L3 chỉ 2.8.** Luôn tách level.
- **Đừng chấm trên ảnh đã resize quá nhỏ** nếu chữ không đọc được; dùng ảnh gốc trong
  `data/processed/multimodal/`.
- **Đừng đổi rubric giữa chừng** mà không chấm lại phần đã làm.
