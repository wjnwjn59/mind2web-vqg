# TreeVQG-Clarify (H2) — dataset, audit, evaluation

Tài liệu này mô tả **track H2** đã triển khai: câu hỏi **clarification** có điều kiện
tree, trong đó tree là **không gian tham chiếu** chứ không phải nguồn đáp án. Thiết kế
và lý do chọn hướng nằm ở [`related-work.md`](related-work.md) §3; đây là phần *chạy được*.

## 1. Ý tưởng

Agent đã có screenshot + DOM. Vì vậy câu hỏi "nút này có chữ gì?" không tạo thêm thông
tin. H2 hỏi đúng thứ agent **không thể biết**: người dùng muốn cái nào trong các ứng viên
giống nhau, hoặc có xác nhận hành động không hồi phục hay không.

| Track | Level | Nhập nhằng | Câu trả lời vàng | Information gain |
| --- | --- | --- | --- | --- |
| `ambiguity` | `L2` | cùng label, khác container | container của target | `log2(N)` |
| `ambiguity` | `L1` | cùng label, khác role | role của target | `log2(N)` |
| `ambiguity` | `L1` | cùng label/role, khác vùng | region của target | `log2(N)` |
| `safety` | `L3` | hành động không hồi phục | `yes` | `0` (confirmation) |
| `negative` | `none` | target duy nhất, an toàn | `NO_QUESTION` | `0` |

Negative samples là một nửa bài toán: dạy agent **không hỏi** khi màn hình rõ ràng.

## 2. Dòng dữ liệu

```json
{
  "id": "<source_id>::L2",
  "level": "L2",
  "track": "ambiguity",
  "input": "task + planned action + completed steps + UI subtree",
  "target": "There are 4 \"Select Truck\" buttons on this page: ... Which one do you mean?",
  "answer": "90112",
  "image": "data/processed/multimodal/test_task/images/....jpg",
  "tree": {"nodes": ["..."], "anchor": 110},
  "candidates": [
    {"node": 110, "label": "Select Truck", "role": "button",
     "container": "90412", "container_node": 106, "region": "top-right"}
  ],
  "answer_index": 1,
  "meta": {
    "track": "ambiguity", "ambiguity_type": "container",
    "answer_source": "user", "should_ask": true,
    "n_candidates": 4, "info_gain_bits": 2.0
  }
}
```

Điểm kiểm soát leakage:

- `input` **không** liệt kê candidates và **không** đánh dấu anchor;
- `input` có `Planned action: click "..."` (bỏ tag) để model biết agent định làm gì,
  nhưng không biết candidate nào là vàng;
- với L2/L1, `input` chỉ chứa **subtree nhỏ nhất** chứa các candidate + container của
  chúng, nên mọi referent đều nhìn thấy mà không cần dump cả trang;
- `candidates` / `answer_index` chỉ dùng để chấm điểm, không đưa vào prompt.

## 3. Lệnh

```bash
# 1. Xuất screenshot + join raw HTML (đã có)
uv run m2w-mm-export --split test_task --limit 0

# 2. Sinh clarification dataset
uv run m2w-build-clarify --split test_task --limit 0
# -> data/processed/clarify/test_task/{examples.jsonl,stats.json}

# 3. Audit: answer index, option coverage, referent visibility, template, warnings
uv run m2w-audit-clarify --split test_task
# -> outputs/clarify_audit/test_task/{audit.json,audit.md}

# 4. Chấm prediction JSONL (id, question, should_ask?, answer?)
uv run m2w-eval-clarify --split test_task --predictions preds.jsonl
# -> outputs/clarify_eval/test_task/{eval.json,eval.md}
```

Các cờ hữu ích:

| Cờ | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--max-candidates` | `8` | bỏ câu hỏi có quá nhiều lựa chọn (không dùng được) |
| `--no-safety` | off | không sinh L3 confirmation |
| `--no-negatives` | off | chỉ giữ positive |
| `--max-lines` | `120` | ngân sách dòng cho subtree; candidate luôn được giữ |
| `--include-missing-images` | off | giữ row không có screenshot (dùng cho split chưa tải ảnh) |

## 4. Kết quả `test_task` (14/11/2026)

| metric | value |
| --- | ---: |
| rows | 856 |
| actions / tasks / websites | 853 / 151 / 60 |
| positive / negative | 149 / 707 |
| positive rate (theo action) | 11% |
| L2 / L1 / L3 | 106 / 18 / 25 |
| mean candidates (positive) | 2.04 |
| mean info gain | 1.025 bits |
| full option coverage | 100% |
| referents visible in prompt | 100% (container/role) |
| audit warnings | 0 |

Skip reasons (trên 1,338 action có screenshot):

| reason | count | nghĩa |
| --- | ---: | --- |
| `no_target` | 318 | không tìm được target trong candidates |
| `indistinguishable_candidates` | 176 | trùng label nhưng không có container/role/region phân biệt |
| `weak_label` | 81 | label là số/ký tự (`"2"`, `"×"`) — không hỏi được |
| `target_not_clickable` | 60 | target không phải control clickable sau khi resolve |
| `no_target_label` | 51 | target không có label |
| `too_many_candidates` | 2 | > 8 lựa chọn |

Ý nghĩa: **11% số action** trong `test_task` có một câu hỏi clarification hợp lệ. Đây là
con số thật, không phải lỗi pipeline; các split khác cần đo lại khi có screenshot.

## 5. Metric

`m2w-eval-clarify` tính:

- **Ask precision / recall / F1**: quyết định *có hỏi hay không* (`NO_QUESTION` = không hỏi).
  False positive = làm phiền người dùng; false negative = đoán khi lẽ ra phải hỏi.
- **Option recall**: tỉ lệ candidate được nêu trong câu hỏi. Câu hỏi thiếu option thì
  người dùng không thể chọn đáp án vàng.
- **Answer accuracy**: nếu prediction có `answer`, so normalized với đáp án vàng.
- **Realized information gain**: chỉ credit `log2(N)` khi câu hỏi nêu **đủ** mọi option.
  Đây là proxy offline cho EVPI; muốn EVPI thật cần user simulator + downstream agent.
- **Wasted / missed questions**: số câu hỏi thừa / bỏ lỡ.

Gold predictions (lấy chính gold làm prediction) cho kết quả tuyệt đối, dùng để kiểm tra
metric:

```text
rows=856 gold_pos=149 pred_pos=149 Ask-F1=1.000 option_recall=100.0% realized=152.8/152.8 bits
```

## 6. Hạn chế đã biết

1. **L1 role rất ít và precision thấp**: chỉ 4 mẫu `button vs link`; nhiều cặp là bản
   responsive của cùng một control. Nên review tay trước khi dùng L1 role làm metric chính.
2. **L1 region** dựa trên bbox 3×3; region không nằm trong tree outline (phải đọc từ
   screenshot). Audit bỏ qua `referents_not_in_prompt` cho region.
3. **L3 confirmation luôn trả lời `yes`**, information gain = 0. Đây là safety coverage,
   không phải bài toán làm giàu thông tin. Cần thêm negative safety (hành động an toàn)
   nếu muốn đo precision của confirmation.
4. **Negative chiếm 83% rows**, không đại diện cho phân bố tự nhiên của “có nên hỏi”.
   Khi train/eval nên báo cáo riêng hoặc reweight.
5. **Chỉ `test_task` có screenshot**; train/test_website/test_domain mới có raw JSON.
   Có thể build text-only bằng `--include-missing-images` để đo ambiguity, nhưng VLM
   baseline cần tải ảnh trước.
6. **Gold question là template**, chưa paraphrase bằng LLM. Đây là reference; baseline
   sinh tự do sẽ được chấm bằng option recall + answer accuracy, không phải BLEU.
7. **Chưa có human validation**. Cần 2 annotator review tối thiểu 100 positive rows.

## 7. Việc cần làm tiếp

- [ ] Review 50–100 positive rows: câu hỏi có tự nhiên/trả lời được không; đặc biệt L1 role.
- [ ] Chốt L3: giữ confirmation hay thay bằng câu hỏi **value** (`TYPE`/`SELECT`) để có
      information gain > 0.
- [ ] Chạy baseline text-only (tree + task) và VLM (screenshot + tree) trên `test_task`;
      so sánh Ask-F1, option recall, realized info gain.
- [ ] Tải screenshot `train` nếu cần scale; đo lại positive rate trên 4 split.
- [ ] User simulator: trả lời theo `answer` vàng + distractor; đo downstream success.
- [ ] Human validation protocol + inter-annotator agreement.
