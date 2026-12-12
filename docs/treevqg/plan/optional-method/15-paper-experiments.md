# Ngày 15 — Ma trận thí nghiệm và báo cáo

**Mục tiêu:** từ “model chạy được” chuyển thành “kết quả bảo vệ được”: đủ baseline, đủ split,
đủ metric, đủ phân tích lỗi, tái lập được.

**Input:** checkpoint + dataset v0 + eval từ Ngày 14.
**Output:** bảng kết quả cuối, human eval, error analysis, khung báo cáo.

---

## 1. Ma trận thí nghiệm

### 1.1 Model

| # | Model | Vai trò |
| --- | --- | --- |
| M0 | Template rule (reference) | trần dữ liệu, không phải model |
| M1 | `api/gpt-4o-mini` | baseline mạnh, zero-shot |
| M2 | `vlm/Qwen/Qwen3.5-9B` (base) | baseline local chưa fine-tune |
| M3 | TreeVQG-SFT | model chính |
| M4 | TreeVQG + `L_CL` | ablation |
| M5 | TreeVQG + `L_center` | ablation |
| M6 | TreeVQG bỏ tree condition | ablation |

### 1.2 Split

| Split | Câu hỏi |
| --- | --- |
| `val` (carve từ train) | chọn hyperparameter / checkpoint |
| `test_task` | seen website, task mới |
| `test_website` | website mới |
| `test_domain` | domain mới |

Không báo cáo số trên `val` như kết quả chính.

### 1.3 Bảng cần có

```
Model × Split × Level -> {BLEU-4, METEOR, ROUGE-L, CIDEr, well-formed, round-trip}
```

Tối thiểu:

- Bảng 1: so sánh model trên `test_task`, tách L1/L2/L3.
- Bảng 2: TreeVQG trên 3 test split.
- Bảng 3: ablation.
- Bảng 4: chi phí (params, VRAM, giây/mẫu).

---

## 2. Thêm metric còn thiếu

`metrics.py` đã có BLEU-4, ROUGE-L, chrF, exact/containment/F1.

Cần thêm:

| Metric | Cách làm |
| --- | --- |
| METEOR | `nltk.translate.meteor_score` (extra `metrics`) |
| CIDEr | `pycocoevalcap` hoặc implement CIDEr-D |
| DEHN | theo DiagramQG; nếu không có code, mô tả và dùng proxy |
| Human | AMT hoặc 2 annotator nội bộ |

DEHN (structural relevance) nên tính trên **cặp (câu hỏi, level, anchor)** chứ không chỉ
text. Nếu không tái lập được công thức, ghi rõ “không so sánh trực tiếp với DiagramQG”.

---

## 3. Human evaluation

### 3.1 Tiêu chí (theo paper)

| Tiêu chí | Câu hỏi cho annotator | Thang |
| --- | --- | --- |
| Grammaticality | Câu có đúng ngữ pháp, tự nhiên không? | 1–5 |
| Visual Grounding | Trả lời được chỉ bằng ảnh không? | 1–5 |
| Level Alignment | Câu có đúng phạm vi L1/L2/L3 không? | 1–5 |

### 3.2 Quy trình

1. Sample 100 câu: 33 L1, 33 L2, 34 L3, từ model tốt nhất.
2. Trộn với 30 câu template làm neo.
3. 2 annotator độc lập; tính Cohen's kappa hoặc ICC.
4. Nếu lệch > 1 điểm, thảo luận và chốt quy tắc.
5. Báo cáo mean ± std, không chỉ mean.

Không cần AMT thật nếu ngân sách hạn chế; 2 người trong lab + ghi rõ.

---

## 4. Error analysis

Dùng mã E1–E5 từ Ngày 14, mở rộng:

| Mã | Lỗi | Cách đếm |
| --- | --- | --- |
| E1 | template lặp | so khớp cụm mở đầu |
| E2 | nhầm level | annotator gán |
| E3 | bịa chi tiết | annotator |
| E4 | bỏ qua container | annotator |
| E5 | ngữ pháp | annotator |
| E6 | đáp án không có trên ảnh | đối chiếu answer |

Báo cáo: tỉ lệ theo level + 3 ví dụ mỗi mã.

---

## 5. Phân tích định lượng bổ sung

- **Ảnh hưởng của tree size:** ROUGE-L theo `mean_nodes` (bucket nhỏ/vừa/lớn).
- **Ảnh hưởng của bbox:** có box vs không box.
- **Ảnh hưởng của độ sâu anchor:** L1 ở depth thấp vs cao.
- **Độ nhạy level:** cùng ảnh, đổi level prompt, câu hỏi có đổi không? (đo % khác).
- **Latency:** giây/mẫu trên card 1; so API vs local.

---

## 6. Khung báo cáo

```markdown
1. Introduction
2. Related Work          (VQG, GUI structural understanding, benchmarks)
3. Problem Formulation   (S = (I,T,H), P(Q|I,T,H,L))
4. Method
   4.1 Structural encoder
   4.2 Vision encoder
   4.3 Anchor controller
   4.4 Losses
5. Dataset
   5.1 Mind2Web pipeline
   5.2 3-level partitioning
   5.3 Statistics + examples
6. Experiments
   6.1 Setup (splits, metrics, baselines)
   6.2 Main results
   6.3 Ablation
   6.4 Human evaluation
   6.5 Error analysis
7. Limitations
8. Conclusion
Appendix: commands, manifest, hyperparameters
```

---

## 7. Checklist tái lập

- [ ] `manifest.json` của dataset v0 (git commit + sha256).
- [ ] `train_meta.json` của mỗi run (config + seed + VRAM).
- [ ] Lệnh build/eval/train copy-paste được.
- [ ] Cùng seed cho mọi ablation.
- [ ] Chọn checkpoint trên `val`, báo cáo trên test.
- [ ] Không chỉnh metric sau khi đã xem kết quả.

---

## 8. Việc có thể cắt nếu thiếu thời gian

Thứ tự ưu tiên:

1. Bảng 1 (test_task, 3 level) + ablation 3 cấu hình.
2. Error analysis 20 mẫu.
3. Cross-split `test_website`.
4. Human eval 50 mẫu.
5. METEOR/CIDEr/DEHN.
6. Cross-domain + latency chi tiết.

Cắt mục nào cũng phải ghi rõ trong Limitations.

---

## Cạm bẫy

- **Đừng so với paper khác trên metric khác.** DiagramQG dùng DEHN; nếu mình không tái lập
  được, chỉ so trong nội bộ.
- **Đừng báo một con số duy nhất.** Luôn tách L1/L2/L3; trung bình che mất level yếu.
- **Đừng bỏ qua baseline yếu.** Nếu API zero-shot thắng model fine-tune, đó là kết quả
  quan trọng, không phải thất bại.
- **Đừng human-eval trên câu do chính mình viết template.** Trộn nguồn và ẩn nhãn.
