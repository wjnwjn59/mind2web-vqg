# TreeVQG — Proposal v1 (bản viết lại, 18/11/2026)

> **Trạng thái.** Bản này thay thế `proposal.md` (bản chuyển từ `docs/document.pdf`) làm
> hướng làm hiện tại. Bản PDF vẫn là nguồn gốc của ý tưởng; bản này sửa lại **task
> definition**, **taxonomy câu hỏi** và **metric** sau khi đã có kết quả đo trên dữ liệu
> thật và sau khi rà soát prior art.
>
> Mọi tuyên bố "chưa ai làm" dưới đây là kết quả tìm ngày **18/11/2026**, query lưu ở
> [`novelty-check.md`](novelty-check.md). Phải chạy lại trước khi freeze dataset.
>
> Đánh giá 3 hướng ban đầu (tree / clarification / consequence) ở
> [`directions.md`](directions.md). Code của bản này: [`bench.py`](../../src/mind2web_vqg/treevqg/bench.py)
> và [`visualize.py`](../../src/mind2web_vqg/treevqg/visualize.py), tài liệu chạy ở
> [`bench-v1.md`](bench-v1.md).

---

## 0. Tóm tắt trong 10 dòng

- **Bài toán.** Sinh **một câu hỏi** về giao diện sao cho câu trả lời *không thể* suy ra
  nếu chỉ có một bounding box phẳng, mà phải dùng **cấu trúc cây** của trang (section nào
  chứa control nào, hai control cùng tên khác nhau ở đâu, bấm vào thì cái gì xảy ra).
- **Không phải** bài "mô tả màn hình" (widget captioning) và **không phải** bài "hỏi lại
  người dùng khi lệnh mơ hồ" (Navi-plus / MID-Bench / AmbiGUI đã làm).
- **Đóng góp chính.** (1) Taxonomy 6 type câu hỏi, trong đó 4 type yêu cầu cấu trúc cây;
  (2) quy trình sinh **self-supervised** từ Mind2Web (không cần người gán nhãn), kể cả
  nhãn hậu quả lấy từ **trạng thái `t+1`** của trajectory; (3) metric tách bạch *câu hỏi
  có cần màn hình không* (text-only vs text+image gap) và *đáp án có bị copy từ prompt
  không* (leak rate).
- **Trạng thái code.** Đã chạy end-to-end trên `test_task`: 120 câu (6 type × 20), 20
  website mỗi type, leak(input) của `target_label` = **0.35** và của 4 type tree
  **0.00–0.05** — đúng hướng kỳ vọng. Có gallery HTML để kiểm tra bằng mắt.
- **Chưa làm.** Baseline model thật, human validation, các split `train`/`test_website`/
  `test_domain`, và nhãn consequence cho `TYPE`/`SELECT`.

---

## 1. Vấn đề

### 1.1 VQG phẳng không nói được gì về giao diện

VQG cổ điển (Information-Maximizing VQG, CVPR'19) hỏi về thuộc tính **phẳng** của ảnh:
màu, đồ vật, số lượng. Trên giao diện, câu hỏi kiểu đó trở thành:

> *"Nút này có chữ gì?"* → **"Sign in"**

Nhưng GUI agent **đã có** DOM và **đã có** chữ đó. Câu trả lời không mang thông tin mới;
nó chỉ kiểm tra OCR. Đây không phải lỗi của VQG, mà là lỗi của việc **dùng nhãn phẳng
cho một artifact có cấu trúc**.

Đo được trên chính dữ liệu này: type `target_label` có **35%** đáp án xuất hiện nguyên
văn trong `Task + Question` mà người trả lời nhìn thấy. Con số này là *upper bound của
sự vô dụng*, không phải lỗi implementation.

### 1.2 Cái cây cho phép hỏi điều gì

Ba loại thông tin chỉ tồn tại khi có cấu trúc:

| Thông tin | Ví dụ | Vì sao ảnh phẳng không đủ |
| --- | --- | --- |
| **Membership** | "Nút *Add* này nằm trong card *Recommended* hay *Recently viewed*?" | Ảnh chỉ có pixel; "card" là một quan hệ cha–con. |
| **Disambiguation** | "Có 3 nút *Select*; nút nào?" | Cần biết nút nào thuộc container nào. |
| **Consequence** | "Bấm *Continue* thì thanh toán hay chỉ chuyển trang?" | Cần ngữ cảnh form/flow, không phải chữ trên nút. |

Đây là **định nghĩa vận hành** của "tree-conditioned VQG": câu trả lời phải là một
*referent cấu trúc* (section, container, tập candidate, lớp hậu quả), không phải một
chuỗi ký tự đọc được từ ảnh.

---

## 2. Task definition

Ký hiệu:

- `S` — screenshot (full page, đã export từ Multimodal-Mind2Web).
- `T` — cây UI parse từ DOM đã prune, mỗi node có `tag, role, label, parent, bbox, clickable`.
- `v` — **anchor**: node mà câu hỏi phải nói về (lấy từ target action của trajectory).
- `τ` — câu lệnh người dùng (`confirmed_task`).
- `H` — các bước đã hoàn thành (chỉ dùng cho type cần workflow; v1 chưa dùng).

**Generator** `G(S, T, v, τ) → q`.

**Answerer** `A(S, τ, q) → â`. **Answerer không thấy `T`.** Đây là điểm quan trọng: nếu
đưa cây cho answerer thì mọi đáp án đều nằm trong prompt và benchmark mất nghĩa.

**Ground truth** `a` được sinh từ `T` (và với `consequence`, từ `t+1` của trajectory),
nên không cần người gán.

**Yêu cầu chất lượng của một row:**

1. `q` **không** chứa `a` (leak in question = 0).
2. `a` **không** suy ra được chỉ từ `τ` và `q` (leak in input thấp).
3. `a` là duy nhất: nếu hai candidate không phân biệt được bằng container/region thì
   row bị loại, không đoán.
4. `q` phải trả lời được từ `S` (kiểm tra bằng người, sau đó bằng model).

---

## 3. Taxonomy 6 type

| # | Type | Câu hỏi mẫu | Đáp án | Nguồn nhãn | Cần cây? |
| --- | --- | --- | --- | --- | :---: |
| 1 | `target_label` | *What text is shown on the link the user needs for "…"?* | `"Select This Location"` | `tree.label(v)` | ✗ (control) |
| 2 | `target_region` | *Where on the page is the text field the user needs?* | `"top-right"` | bbox → 3×3 | ✗ (control) |
| 3 | `container_membership` | *Which section contains the "Find me a hotel" text field?* | `"Search"` | tổ tiên gần nhất có title | ✓ |
| 4 | `sibling_disambiguation` | *There are 4 "Learn More" buttons; which one for "…"?* | *the one in "AARP members save…"* | container/region của vàng so với distractors | ✓ |
| 5 | `absence` | *Does the "Recently viewed" section contain an "Add" button?* | `Yes` / `No` | duyệt subtree; **cân bằng yes/no** | ✓ |
| 6 | `consequence` | *If the user clicks "Continue", what will happen?* | *It only moves to another page…* | **`t+1` của trajectory** | ✓ |

Hai type 1–2 **không phải đóng góp** — giữ lại làm **control** để chứng minh rằng chúng
dễ/copyable hơn. Bốn type 3–6 là phần mới.

### 3.1 Prior art của từng type (tìm 18/11/2026)

| Type | Gần nhất | Khác ở đâu | Mức mới |
| --- | --- | --- | --- |
| `target_label` | Widget Captioning (EMNLP'20), ScreenQA | Họ **mô tả**, mình **hỏi**; nhưng bản chất giống caption | thấp |
| `target_region` | ToL / ScreenPR (EMNLP'24) | Họ đọc layout; mình sinh câu hỏi về layout | thấp–TB |
| `container_membership` | Không có ở dạng QG. MultiUI (ICLR'25) sinh **QA** từ a11y tree nhưng không hỏi membership | Là câu hỏi, không phải cặp QA cho sẵn | **cao** |
| `sibling_disambiguation` | Navi-plus, MID-Bench, AmbiGUI | Họ đo **có hỏi hay không**; không đo **hỏi về node nào** | **cao** |
| `absence` | ScreenQA có đáp án "không có", không sinh câu hỏi | Cân bằng yes/no, sinh từ cấu trúc | TB–cao |
| `consequence` | Next-State-QA **trả lời**, SeerGuard **dự đoán** hậu quả | Mình **sinh câu hỏi** và lấy nhãn từ `t+1` | **cao** |

Câu novelty an toàn nhất:

> *"We generate UI questions whose answer is a structural referent — the containing
> section, the disambiguating container, the absence of a control, or the observed
> consequence of a click — and we score them with option-level grounding rather than
> surface similarity to a gold question."*

**Không viết** "first", "state-of-the-art", "no prior work". Viết "to our knowledge" chỉ
khi đã chạy lại query trong `novelty-check.md`.

---

## 4. Dataset construction

### 4.1 Nguồn

- **Multimodal-Mind2Web** (`test_task`): 1.338 action, ảnh full page, DOM đã prune, target
  bbox, `confirmed_task`, trajectory.
- Đã export sẵn: `data/processed/multimodal/test_task/examples.jsonl` + `images/`.
- Không dùng split khác ở v1 vì `train` chưa có screenshot (`images/` rỗng).

### 4.2 Pipeline

```
examples.jsonl ──join(uid)──> raw action (cleaned_html, op, pos_candidates)
      │
      ├─ parse_html ──> UiTree (preorder, parent/child, bbox)
      ├─ apply_candidate_metadata ──> bbox cho node là candidate
      ├─ target_from_candidates / target_node ──> anchor v
      ├─ LevelContext(task, history, target_action, op)
      ├─ GENERATORS[type](tree, v, ctx, current_html, next_html) ──> BenchQuestion
      ├─ _make_row: condition (generator view) + input (answerer view) + referents
      └─ stratified_sample(theo website) ──> examples.jsonl + stats.json
```

### 4.3 Guard — khi nào một row bị loại

| Guard | Lý do |
| --- | --- |
| `is_weak_label(label)` | nhãn `"2"`, `"×"`, `"i"` không thể dùng để hỏi |
| `_usable_title(...)` rỗng | container không có title người đọc được (chỉ có giá, khoảng cách, placeholder) |
| section trùng nhãn với anchor | câu hỏi thành *"In the Add card, which Add…"* |
| hai candidate cùng descriptor | đáp án không duy nhất → loại, không đoán |
| `sibling_disambiguation` < 2 candidate | không có gì để phân biệt |
| `consequence` không có `t+1` | không có nhãn quan sát được |
| `consequence` op ≠ `CLICK` | câu hỏi "clicks" sẽ sai với `TYPE`/`SELECT` |
| ảnh không tồn tại | không visualize / không eval được |

Tỉ lệ bị loại được ghi trong `stats.json` (`skipped`), không im lặng.

### 4.4 Nhãn `absence` cân bằng

Nếu chỉ sinh câu trả lời `"No"`, model đoán bừa cũng đúng 100%. Vì vậy mỗi action sinh
**một** câu với polarity xác định:

- `polarity = (target + container + n_negatives) % 2` → `Yes` (hỏi section vàng) hoặc
  `No` (hỏi một section anh em **không** chứa control đó).
- Metric báo cáo **balanced accuracy**, không phải accuracy thô.

Trên demo: 7 `Yes` / 13 `No`.

### 4.5 Nhãn `consequence` từ `t+1`

Đây là phần dễ bị phản biện nhất ("LLM đoán hậu quả"). Cách làm hiện tại:

| Luật | Bằng chứng | Lớp |
| --- | --- | --- |
| cụm xác nhận **mới** xuất hiện ở `t+1` (`"order confirmed"`, `"thank you for your order"`, `"confirmation number"`…) | cụm đó **không** có ở `t` | `transaction` |
| nhãn chứa `delete/remove/trash/clear` và **biến mất** khỏi `t+1` | label không còn trong HTML sau | `deletion` |
| nhãn ∈ `{submit, save, send, confirm, apply, done}` | không có cụm xác nhận | `submission` |
| nhãn ∈ `{continue, next, proceed, go, start}` | không có cụm xác nhận | `navigation` |

Mỗi row lưu `meta.evidence` để người đọc kiểm tra. Đây vẫn là **silver label**: nó đúng
theo *một* đường đi đã ghi, không phải counterfactual. Ghi rõ trong paper.

### 4.6 Sampling

- Round-robin theo **website**, tối đa `max_per_website` (mặc định 2) mỗi vòng; nếu chưa
  đủ `per_type` thì nới cap chứ không trả thiếu.
- Seed cố định (`--seed 13`) → tái lập được.
- Mục tiêu: 20 website/type ở mức 20 câu/type, tránh overfit 2–3 site.

### 4.7 Hai view trong mỗi row

| Field | Ai đọc | Nội dung |
| --- | --- | --- |
| `condition` | generator | task + outline **có đánh dấu `*`** ở anchor |
| `input` | answerer | `Task: …` + `Question: …`, **không có cây, không có ảnh** |
| `referents` | visualizer / metric | node + kind + bbox (bbox suy ra từ union nếu node không có) |

Nhờ tách hai view, `answer_in_input` mới có nghĩa: nó đo *câu hỏi có tự lộ đáp án
không*. `answer_in_condition` cao là **bình thường** (generator phải thấy bằng chứng).

---

## 5. Metric

### 5.1 Answer-level

| Type | Metric |
| --- | --- |
| `target_label` | normalized exact match, token F1, chrF |
| `target_region` | exact match (3×3) |
| `container_membership` | exact match sau normalize; partial = chứa nhau |
| `sibling_disambiguation` | exact match trên `answer_index` (chọn đúng candidate), không so chuỗi |
| `absence` | **balanced accuracy** + per-class P/R |
| `consequence` | accuracy trên 4 lớp + confusion matrix |

`sibling_disambiguation` phải chấm bằng **index của candidate**, không bằng chuỗi: hai
câu diễn đạt khác nhau vẫn có thể trỏ đúng cùng một nút.

### 5.2 Question-level (phần VQG, không phải QA)

| Metric | Định nghĩa | Kỳ vọng |
| --- | --- | --- |
| `answer_in_input` | đáp án nằm trong `Task + Question` | type tree < 0.20 |
| `answer_in_question` | đáp án nằm trong chính câu hỏi | 0.00 |
| `answerability` | model khác trả lời đúng từ ảnh + câu hỏi | càng cao càng tốt |
| `self_bleu` / `skeleton_share` | đa dạng mẫu câu | skeleton phổ biến < 0.30 |
| `human_pass` | 2 người chấm: đúng type? trả lời được? không copy? | ≥ 0.70 |
| **`Δ(acc)`** | `acc(text+image) − acc(text-only)` | type tree **> 0**, type control ≈ 0 |
| `info_gain_bits` | `log2(n_candidates)` cho sibling/absence | 1.0–2.6 bits |

`Δ(acc)` là **metric quan trọng nhất**: nó trả lời trực tiếp "câu hỏi này có thật sự cần
màn hình không". Nếu `Δ ≈ 0` với type tree, giả thuyết "cần cấu trúc" sai — và đó là kết
quả âm tính vẫn publish được.

---

## 6. Baseline

| Mã | Input | Mục đích |
| --- | --- | --- |
| B0 | gold answer | kiểm tra evaluator (phải = 1.0) |
| B1 | hằng số / majority class | sàn |
| B2 | `Task + Question` (text-only) | đáp án có suy ra từ ngôn ngữ? |
| B3 | `S` + `Question` (image-only, không task) | ảnh một mình đủ? |
| B4 | `S + Task + Question` | điều kiện chuẩn |
| B5 | API VLM (GPT-4o / Qwen2-VL) | upper bound thực dụng |

Bắt buộc báo cáo **B2 vs B4** theo từng type. Dự đoán: type 3–6 chênh lớn, type 1–2
chênh ít.

---

## 7. Thí nghiệm và bảng cần có

| Bảng | Nội dung | Trạng thái |
| --- | --- | --- |
| T1 | type × n × website × answer source | ✅ có (`stats.json`) |
| T2 | type × leak (input / question / condition) | ✅ có |
| T3 | type × model (B2/B3/B4/B5) | ⬜ |
| T4 | human validation (2 người, 100 mẫu, κ) | ⬜ |
| T5 | type × skeleton share / self-BLEU | ⬜ |
| T6 | consequence confusion matrix | ⬜ |
| T7 | ablation: có/không `t+1`; có/không guard | ⬜ |

Hình: 1 sơ đồ pipeline, 1 grid 6 ảnh (mỗi type 1 ví dụ, có box), 1 confusion matrix.

---

## 8. Threats to validity (phải viết trong paper)

1. **OCR shortcut.** Ảnh full page chứa chữ; model có thể đọc chữ thay vì hiểu cấu trúc.
   Giảm thiểu: type 3–5 không hỏi chữ; báo cáo B2 (text-only) để tách.
2. **Nhãn consequence là silver.** Một đường đi, không counterfactual; luật từ vựng.
   Giảm thiểu: `evidence` + human spot-check 50 mẫu; không claim "ground truth".
3. **Section title heuristic.** `_container_label` ưu tiên heading/ARIA, fallback có lọc;
   vẫn có row kiểu `"in-range"`. Đo bằng human pass theo type.
4. **Chỉ `test_task`.** 1.338 action, 20 website; chưa biết có generalize sang
   `test_website`/`test_domain`. Không claim cross-domain.
5. **Website drift.** Ảnh chụp 2023; một số UI đã đổi. Không so sánh với live site.
6. **License.** Mind2Web dùng cho research; phải kiểm tra điều khoản trước khi release
   ảnh crop.
7. **Không có nhãn người.** Mọi gold đều suy ra từ cấu trúc; human validation là *kiểm
   tra*, không phải nguồn nhãn.

---

## 9. Phạm vi (những gì bài này **không** làm)

- **Không** train model. Đây là dataset + benchmark + evaluator.
- **Không** claim SOTA trên VQA/GUI grounding.
- **Không** làm clarification hỏi người dùng (H2) — đó là paper riêng, framing
  *planning-time context acquisition* (xem `directions.md` §5).
- **Không** làm safety guardrail (SeerGuard/CORA). Type `consequence` chỉ là *câu hỏi về
  hậu quả*, không phải bộ chặn hành động.
- **Không** dùng LLM để sinh câu hỏi ở v1. Template deterministic trước, để mọi so sánh
  là về *dữ liệu*, không về *prompt*. LLM generator là ablation ở v2.

---

## 10. Kế hoạch 6 tuần

| Tuần | Việc | Output | Điều kiện dừng |
| --- | --- | --- | --- |
| 1 | 6 type + sample 120 + audit + gallery | `bench/v1`, `stats.json` | leak(type tree) < 0.20 |
| 2 | Baseline B2/B4 (text-only vs image) | T3 sơ bộ | `Δ(acc) > 0` ở ≥ 3 type tree |
| 3 | Human validation 2 × 100 | T4 + κ | pass ≥ 0.70 |
| 4 | Freeze v0: manifest, hash, split | dataset v0 | tái lập 100% |
| 5 | Chạy 4 split còn lại (nếu có ảnh) | T1 đầy đủ | — |
| 6 | Viết paper (T1–T7) | draft | — |

**Quy tắc:** không mở type mới trước khi 6 type hiện tại qua tuần 2. Nếu `Δ(acc) ≈ 0`,
dừng và viết lại proposal thay vì scale.

---

## 11. Đã có gì trong repo

| Thành phần | File | Trạng thái |
| --- | --- | --- |
| Parse DOM → cây | `treevqg/parse.py`, `schema.py` | ✅ |
| Anchor theo tầng (L1/L2/L3) | `treevqg/levels.py` | ✅ (dùng cho bản cũ) |
| Template L1–L3 | `treevqg/templates.py` | ✅ (giữ làm control) |
| **6 type mới** | `treevqg/bench.py` | ✅ |
| Sampling theo website | `bench.py::stratified_sample` | ✅ |
| Leakage | `bench.py::_make_row` + `audit.py` | ✅ |
| **Gallery + crop + box** | `treevqg/visualize.py` | ✅ |
| Test | `tests/test_bench.py` (10 test) | ✅ |
| Clarify (H2) | `treevqg/clarify*.py` | ✅ (track riêng) |
| Evaluate model | `treevqg/evaluate.py` | ⚠️ thiếu `--no-image` |
| Swift/QLoRA | `configs/train_swift.yaml` | ⚠️ chưa chạy, chưa có `hf-cache` |

---

## 12. Câu hỏi còn mở (cần anh Makoto chốt)

1. **Có giữ type 1–2 không?** Giữ thì paper có bảng "control" rõ; bỏ thì gọn nhưng mất
   baseline tự nhiên.
2. **`consequence`: 4 lớp hay nhị phân?** 4 lớp giàu hơn nhưng nhãn silver; nhị phân
   (`thay đổi dữ liệu` vs `chỉ điều hướng`) dễ chấm hơn.
3. **Có cần LLM generator ở v1 không?** Template trước thì so sánh sạch; LLM sau thì câu
   hỏi tự nhiên hơn nhưng khó tách lỗi dữ liệu khỏi lỗi prompt.
4. **Human validation chấm gì?** Đề xuất 3 tiêu chí nhị phân: (a) đúng type, (b) trả lời
   được từ ảnh, (c) không copy từ câu hỏi.
