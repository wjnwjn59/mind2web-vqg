# Optional — Method track (ngoài phạm vi)

Thư mục này giữ các tài liệu **triển khai method** của TreeVQG: structural encoder, vision
encoder, anchor controller, các loss và trainer.

Chúng **không nằm trong kế hoạch chính** của repo. Kế hoạch chính chỉ tập trung vào:

1. **Dataset**: xây tập câu hỏi 3 mức từ Mind2Web.
2. **Benchmark**: định nghĩa split, metric, baseline, quy trình đánh giá và đóng gói phát hành.

Chỉ mở các file dưới đây nếu sau này muốn dựng model học (ví dụ khi viết phần method của
một bài báo khác, hoặc khi benchmark đã xong và muốn thử một baseline huấn luyện).

| File | Nội dung | Trạng thái |
| --- | --- | --- |
| `08-torch-dataset.md` | Torch dataset + collator | chưa triển khai |
| `09-structural-encoder.md` | Structural Transformer Encoder | chưa triển khai |
| `10-vision-encoder.md` | Vision encoder + fusion | chưa triển khai |
| `11-anchor-controller.md` | Hierarchical anchor controller | chưa triển khai |
| `12-losses.md` | CE + dual contrastive + center loss | chưa triển khai |
| `13-trainer.md` | Trainer + checkpoint | chưa triển khai |
| `14-eval-ablation.md` | Eval model + ablation | chưa triển khai |
| `15-paper-experiments.md` | Ma trận thí nghiệm method | chưa triển khai |

> Các file này dùng số ngày cũ (8–15) và có thể tham chiếu lẫn nhau. Khi dùng lại, đọc như
> một chuỗi riêng, không đối chiếu với số ngày trong [`../../plan.md`](../../plan.md).
