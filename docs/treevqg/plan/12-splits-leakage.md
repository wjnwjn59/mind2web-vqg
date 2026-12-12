# Ngày 12 — Chia split, kiểm tra rò rỉ & contamination

**Mục tiêu:** đảm bảo benchmark đo đúng thứ nó tuyên bố đo: task mới, website mới, domain
mới. Đồng thời chứng minh test không bị rò rỉ từ train.

**Input:** dataset v0 cho `train`, `test_task`, `test_website`, `test_domain`.
**Output:** `docs/treevqg/splits.md` + script kiểm tra + bảng overlap.

---

## 1. Ý nghĩa từng split (theo Mind2Web)

| Split | Điều kiện | Benchmark đo gì |
| --- | --- | --- |
| `test_task` | website đã thấy, task mới | tổng quát hoá trong site |
| `test_website` | website chưa thấy | tổng quát hoá sang site mới |
| `test_domain` | domain chưa thấy | tổng quát hoá sang lĩnh vực mới |

`test_task` **không** phải zero-shot website. Khi báo cáo phải nói rõ, tránh gọi chung là
“unseen”.

---

## 2. Build đủ split

```bash
uv run m2w-mm-export --split test_website --limit 0
uv run m2w-mm-export --split test_domain --limit 0

uv run m2w-build-treevqg --split test_website --limit 0
uv run m2w-build-treevqg --split test_domain --limit 0
```

Kiểm tra `matched_actions` và `skipped` từng split. Nếu một split thiếu ảnh nhiều, ghi rõ
trong dataset card; đừng lặng lẽ bỏ.

---

## 3. Kiểm tra rò rỉ

Viết `treevqg/leakage.py`, so từng cặp `(train, test_*)`:

### 3.1 Theo task/website/domain

- `annotation_id`: có task nào xuất hiện ở cả hai split?
- `meta.website` / `meta.domain`: đếm overlap.
- `action_uid`: trùng tuyệt đối?

Kỳ vọng:

| Cặp | Task overlap | Website overlap | Domain overlap |
| --- | --- | --- | --- |
| train ↔ test_task | 0 | cao (đúng thiết kế) | cao |
| train ↔ test_website | 0 | 0 | có thể có |
| train ↔ test_domain | 0 | 0 | 0 |

### 3.2 Theo nội dung câu hỏi

- exact duplicate `(level, normalized target)` giữa train và test;
- near-duplicate: TF-IDF/embedding cosine > 0.9;
- cùng `(image hash, answer)` ở hai split.

Ngưỡng chấp nhận: **< 1%** near-duplicate. Nếu cao, xem có phải do template generic
(“What is this button?”) — lọc hoặc chấp nhận và ghi rõ.

### 3.3 Ảnh

- hash ảnh trùng giữa train/test;
- cùng ảnh nhưng khác action: có thể hợp lệ (nhiều bước trên một trang), nhưng nếu quá
  nhiều thì test không còn “trang mới”.

---

## 4. Contamination với dữ liệu tiền huấn luyện

Không thể kiểm tra đầy đủ nếu không biết model. Làm tối thiểu:

- Liệt kê model baseline + ngày cắt dữ liệu (nếu biết);
- Với API, ghi rõ “không kiểm soát được contamination” trong Limitations;
- Nếu dùng model open, kiểm tra dataset card của model có nhắc Mind2Web không;
- Không tuyên bố “zero-shot” nếu chưa kiểm chứng.

Đây là phần **bắt buộc** trong paper benchmark; đừng bỏ qua.

---

## 5. Định nghĩa benchmark con (nếu muốn)

Có thể báo cáo thêm các subset:

| Subset | Điều kiện | Câu hỏi |
| --- | --- | --- |
| `L1-easy` | L1, answer nằm trong label | model có đọc label không? |
| `L2-form` | container là form | có hiểu form không? |
| `L3-long` | ≥ 4 bước | có theo dõi workflow không? |
| `no-bbox` | anchor không có bbox | có phụ thuộc bbox không? |

Chỉ thêm nếu mỗi subset có ≥ 100 mẫu; nếu ít, báo cáo như case study, không như benchmark
chính.

---

## 6. Bảng trong paper

| Split | n L1 | n L2 | n L3 | Website | Domain | Task |
| --- | --- | --- | --- | --- | --- | --- |
| test_task | | | | seen | seen | unseen |
| test_website | | | | unseen | seen | unseen |
| test_domain | | | | unseen | unseen | unseen |

Kèm ghi chú: `test_task` vẫn thấy website; đừng gọi là “unseen website”.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/leakage.py` | mới: overlap task/site/domain + near-duplicate |
| `docs/treevqg/splits.md` | mới: bảng + kết luận |
| `docs/treevqg/dataset-card.md` | cập nhật mô tả split (Ngày 13) |

---

## Lệnh kiểm tra

```bash
uv run python -m mind2web_vqg.treevqg.leakage \
  --train data/processed/treevqg/v0/train/examples.jsonl \
  --test data/processed/treevqg/v0/test_website/examples.jsonl \
  --out outputs/treevqg_leakage/train-vs-test_website.json
uv run pytest tests/test_treevqg.py -q
```

---

## Tiêu chí xong

- [ ] Có đủ 3 test split (hoặc ghi rõ split nào chưa làm).
- [ ] Có bảng overlap task/website/domain.
- [ ] Có % near-duplicate câu hỏi train↔test.
- [ ] Có tuyên bố rõ về contamination của từng baseline.
- [ ] `splits.md` nói đúng `test_task` là seen website.

---

## Cạm bẫy

- **Đừng gọi `test_task` là “unseen website”.** Sai bản chất, dễ bị phản biện.
- **Đừng bỏ test_domain vì nặng.** Đây là split thể hiện đóng góp benchmark mạnh nhất.
- **Đừng dedupe train/test bằng tay.** Viết script, chạy lại được.
- **Đừng tuyên bố zero-shot** khi chưa kiểm tra dữ liệu huấn luyện của model.
- **Đừng giấu việc thiếu ảnh ở một split.** Ghi vào dataset card + limitations.
