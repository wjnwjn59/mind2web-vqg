# Ngày 14 — Viết báo cáo benchmark & dataset

**Mục tiêu:** đóng gói toàn bộ thành một bài **dataset/benchmark paper** (hoặc báo cáo đồ
án): câu chuyện rõ, số liệu đủ, tái lập được. Không cần method mới.

**Input:** dataset v0 + audit + splits/leakage + human validation + baseline results.
**Output:** outline → draft có bảng/hình thật; checklist tái lập; limitations.

---

## 1. Câu chuyện (3 đóng góp)

1. **Task/dataset**: VQG có điều kiện cấu trúc ở 3 mức Element/Container/Workflow, xây từ
   Mind2Web.
2. **Pipeline**: parse DOM → anchor 3 mức → sinh câu hỏi (rule + LMM) → lọc → human
   validation.
3. **Benchmark**: split theo task/website/domain, protocol + metric (answerability, level
   alignment, diversity), baseline zero-shot.

Không tuyên bố “method mới”. Nếu có model huấn luyện, để phần appendix/future work.

---

## 2. Cấu trúc bài

```text
1. Introduction
   - VQG phẳng bỏ qua cấu trúc UI
   - 3 mức là gì, vì sao cần
   - đóng góp

2. Related work
   - VQG (VQAG, WebQA, DiagramQG...)
   - UI understanding datasets (Mind2Web, Multimodal-Mind2Web)
   - hierarchical/structured generation

3. Problem formulation
   - S = (I, T, H), level L
   - P(Q | I, T, H, L)
   - định nghĩa L1/L2/L3

4. Dataset construction
   4.1 Nguồn & tiền xử lý
   4.2 Parse DOM -> UiTree
   4.3 Chọn anchor 3 mức (depth band, rescale)
   4.4 Sinh câu hỏi (rule/LMM) + answer
   4.5 Lọc & human validation
   4.6 Thống kê dataset

5. Benchmark
   5.1 Splits (task/website/domain)
   5.2 Protocol (input/output, text vs multimodal)
   5.3 Metrics (answerability, level alignment, BLEU/ROUGE...)
   5.4 Baselines

6. Results
   6.1 Baseline theo level/split
   6.2 Answerability + ceiling
   6.3 Ablation dữ liệu (rule vs LMM, filter on/off, bbox)
   6.4 Human agreement

7. Analysis
   7.1 Lỗi theo level
   7.2 Ảnh hưởng tree size / bbox / depth
   7.3 Ví dụ định tính

8. Limitations & ethics
9. Conclusion
Appendix: prompts, annotation guideline, commands, manifest, checksums
```

---

## 3. Bảng/hình bắt buộc

| # | Bảng/hình | Nguồn |
| --- | --- | --- |
| T1 | Thống kê dataset theo split/level | `stats.json` |
| T2 | Ví dụ 1 mẫu mỗi level (question/answer/tree snippet) | JSONL |
| T3 | Human validation: agreement + pass rate | Ngày 8 |
| T4 | Baseline theo L1/L2/L3 + macro | Ngày 11 |
| T5 | Answerability prediction/ceiling | `metrics.json` |
| T6 | Data ablation (rule vs LMM, filter, bbox) | Ngày 6/9 |
| T7 | Split overlap/leakage | Ngày 12 |
| F1 | Phân bố độ sâu anchor theo level | audit |
| F2 | Phân bố độ dài câu hỏi/đáp án | audit |
| F3 | Ví dụ thành công/thất bại của baseline | predictions |

Mỗi bảng phải có `n`; không có `n` thì không công bố.

---

## 4. Claim ↔ bằng chứng

Viết trước các claim, rồi kiểm tra có số liệu:

| Claim | Bằng chứng cần |
| --- | --- |
| 3 mức phân biệt được bằng cấu trúc | phân bố depth/anchor + human level alignment |
| Dataset sạch hơn template thô | pass rate trước/sau filter + audit |
| L2/L3 khó hơn L1 | baseline theo level |
| Ảnh giúp ích | text-only vs multimodal |
| LMM đa dạng hơn rule | unique/self-BLEU + human rating |
| Benchmark không rò rỉ | leakage report |

Nếu một claim không có số, bỏ hoặc hạ xuống “qualitative observation”.

---

## 5. Data ablation (không cần model mới)

Đây là phần thay thế cho “method experiments”:

| Cấu hình | So sánh |
| --- | --- |
| Rule vs LMM synthesis | diversity, human pass rate, cost |
| Filter off vs on | duplicate rate, unique ratio, pass rate |
| Bbox metadata vs Playwright | coverage, region-question accuracy |
| Depth band gốc vs rescale | L1/L2 yield, human level alignment |
| 1 reference vs nhiều reference (nếu có) | metric ổn định hơn không |

Chạy trên cùng split; báo cáo cả **chất lượng** và **chi phí** (thời gian, tiền API).

---

## 6. Human evaluation trong paper

- Mô tả annotator: số người, kinh nghiệm, trả công.
- Rubric + ví dụ trong appendix.
- Agreement (kappa/ICC).
- Pass rate theo level.
- Nếu chỉ 2 annotator nội bộ, ghi rõ; không giả vờ là AMT.

---

## 7. Limitations & ethics

Bắt buộc:

- `test_task` vẫn thấy website.
- Bbox coverage thấp; region questions ít.
- L3 phụ thuộc history, không chỉ ảnh.
- Screenshot có thể chứa PII; dataset gốc đã public nhưng vẫn cần cảnh báo.
- Contamination của API model không kiểm soát được.
- Template/LMM bias theo website/domain.
- Chưa có method mới; benchmark chỉ đo khả năng hiện tại.

---

## 8. Reproducibility checklist

- [ ] `manifest.json` (git commit, params, sha256).
- [ ] Lệnh build từ raw → JSONL trong README.
- [ ] Version dataset + checksums.
- [ ] Prompt sinh câu hỏi + prompt baseline trong appendix.
- [ ] Decoding settings + model version/date.
- [ ] Sample IDs của benchmark con.
- [ ] Human guideline + annotation file (ẩn danh).
- [ ] Mã audit/leakage chạy được.

---

## 9. Viết theo thứ tự nào

1. Bảng T1–T7 trước (số liệu chốt).
2. Method/dataset section (mô tả pipeline đã làm).
3. Results + analysis.
4. Introduction/abstract sau cùng.
5. Limitations/ethics.
6. Appendix.

Đừng viết Introduction trước khi có số; sẽ phải sửa lại.

---

## 10. Nếu thiếu thời gian

Ưu tiên:

1. T1 + T4 + T5 (dataset + baseline + answerability).
2. T3 (human validation) — tối thiểu 100 mẫu.
3. T7 (leakage).
4. Data ablation (rule vs LMM).
5. Hình định tính.

Cắt phần nào cũng ghi vào Limitations.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `docs/treevqg/paper-outline.md` | mới: outline + claim/bằng chứng |
| `docs/treevqg/paper-draft.md` | bản nháp |
| `outputs/treevqg_paper/` | bảng CSV, hình PNG |

---

## Tiêu chí xong

- [ ] Có outline với 3 đóng góp rõ, không lẫn method.
- [ ] T1–T7 có số thật, mỗi bảng có `n`.
- [ ] Có human agreement + pass rate.
- [ ] Có leakage report.
- [ ] Có reproducibility checklist.
- [ ] Limitations trung thực, không giấu split seen website.

---

## Cạm bẫy

- **Đừng viết “state-of-the-art”** khi chỉ chạy baseline zero-shot.
- **Đừng gọi `test_task` là unseen website.**
- **Đừng báo BLEU mà không báo answerability**; reference là template.
- **Đừng mô tả method encoder/loss** nếu không triển khai; để future work.
- **Đừng bỏ human validation** — benchmark không có kiểm chứng người khó được chấp nhận.
- **Đừng che lỗi dataset.** Audit + limitations là điểm mạnh, không phải điểm yếu.
