# Kế hoạch TreeVQG — dataset & benchmark

Mục tiêu của repo này là tạo **dataset + benchmark** cho TreeVQG, **không** triển khai
method học (structural encoder, vision encoder, loss, training). Mỗi ngày là một file nhỏ,
đọc độc lập; file này chỉ giữ thứ tự, trạng thái và nhật ký.

> **Phạm vi đã chốt (A):** dataset + benchmark. Không huấn luyện model trong repo này;
> tài liệu method chỉ để tham khảo ở [`plan/optional-method/`](plan/optional-method/).

## Nguyên tắc

1. Mỗi ngày kết thúc bằng một lệnh chạy được (`pytest`, build data, audit, hoặc eval).
2. Dataset là trung tâm: không có baseline/model nào trước khi dữ liệu được freeze.
3. Mọi thay đổi schema `tree` phải tạo version mới (`v1`), không sửa `v0`.
4. Benchmark phải có **human validation**, **leakage report** và **baseline zero-shot**.
5. Số liệu phải được ghi lại, không chỉ “thấy chạy được”.
6. Method là **optional**: xem [`plan/optional-method/`](plan/optional-method/) nếu sau này
   muốn làm; không nằm trong tiến độ dưới đây.

## Bảng tiến độ

| Ngày | File hướng dẫn | Output chính | Xong |
| --- | --- | --- | --- |
| 1 | [`01-mvp-run.md`](plan/01-mvp-run.md) | Chạy MVP, biết dữ liệu sai ở đâu | [ ] |
| 2 | [`02-parser.md`](plan/02-parser.md) | Parser ổn trên 50–200 action | [ ] |
| 3 | [`03-levels.md`](plan/03-levels.md) | Anchor L1/L2/L3 đúng phần lớn mẫu | [ ] |
| 4 | [`04-llm-synthesis.md`](plan/04-llm-synthesis.md) | Sinh câu hỏi bằng LMM, cùng schema | [ ] |
| 5 | [`05-bbox-a11y.md`](plan/05-bbox-a11y.md) | Bbox/A11y thật hoặc quyết định bỏ | [ ] |
| 6 | [`06-filter.md`](plan/06-filter.md) | Lọc câu trùng/generic | [ ] |
| 7 | [`07-freeze-dataset.md`](plan/07-freeze-dataset.md) | Dataset v0 + manifest + baseline | [ ] |
| 8 | [`08-human-validation.md`](plan/08-human-validation.md) | Human rubric, agreement, pass rate | [ ] |
| 9 | [`09-dataset-audit.md`](plan/09-dataset-audit.md) | Audit lỗi, rò rỉ, mất cân bằng | [ ] |
| 10 | [`10-eval-protocol.md`](plan/10-eval-protocol.md) | Protocol + metric + mẫu benchmark cố định | [ ] |
| 11 | [`11-baselines.md`](plan/11-baselines.md) | Baseline text-only + multimodal | [ ] |
| 12 | [`12-splits-leakage.md`](plan/12-splits-leakage.md) | Split + kiểm tra rò rỉ | [ ] |
| 13 | [`13-release-package.md`](plan/13-release-package.md) | Dataset card, datasheet, loader | [ ] |
| 14 | [`14-paper-writing.md`](plan/14-paper-writing.md) | Bảng/hình + draft báo cáo benchmark | [ ] |

## Cách đọc mỗi file

Mỗi file có cùng cấu trúc:

```
Mục tiêu -> Input/Output -> Các bước -> File chạm vào
-> Lệnh kiểm tra -> Tiêu chí xong -> Cạm bẫy
```

## Nhật ký hằng ngày

Sao chép mẫu này vào cuối ngày đang làm (hoặc tạo `docs/treevqg/log/YYYY-MM-DD.md`):

```markdown
### Ngày N — <việc>
- Đã làm:
- Lệnh chạy:
- Kết quả (số liệu):
- Lỗi gặp:
- Quyết định:
- Ngày mai:
```

### Ngày 1
- Đã làm:
- Lệnh chạy:
- Kết quả:
- Lỗi gặp:
- Quyết định:
- Ngày mai:
