# Review `bench_eval_demo_3` — Qwen2.5-VL-7B-Instruct sinh câu hỏi

**Ngày review:** 02/12/2026  
**Artifact:** `outputs/bench_eval_demo_3/` (30 card, 60 ảnh crop/full, `summary.md`)  
**Model:** `vlm/Qwen/Qwen2.5-VL-7B-Instruct`  
**Phạm vi:** 30 câu = 6 type × 5, 13 website, 20/30 câu tree-dependent.

> **Tóm tắt nhanh:** Nhận xét của bạn đúng, nhưng vấn đề nặng hơn "chung chung".
> `container_membership` **0/5 dùng được**, `sibling_disambiguation` **0/5 sạch**
> (1 câu còn lộ đáp án), `absence` **0/5 đúng nghĩa** (1 câu gần đúng),
> `target_label` **0/5 self-contained**, `target_region` **1/5**.
> `consequence` là type tốt nhất: **4/5** nêu đúng control và hỏi đúng hậu quả.
> Có **15/30 câu chứa "marked \*" / "\*"**, và **5/5 câu container lặp gần nguyên văn
> câu "Bad (forbidden)" đang nằm trong prompt**. Bảng metric hiện tại
> (`asks 1.00`, `shape 0.87`, `leak 0.00`) đang **khen câu hỏi tồi**, vì nó chỉ kiểm tra
> hình thức chứ không kiểm tra câu có nêu đúng control / có trả lời được không.

---

## 1. Artifact có gì và thiếu gì

```text
outputs/bench_eval_demo_3/
├── gallery.html      # 30 card, có gold Q/A + câu model sinh
├── summary.md        # thống kê DATASET (không phải điểm model)
└── images/           # 60 ảnh crop/full, đã burn box + nhãn referent
```

- `summary.md` chỉ là thống kê **dataset**: số câu theo type, tree-dependent, leak của
  **gold**. Các cột `leak: in input 0.07` / `leak: in question 0.03` **không phải** điểm
  của model. Điểm model phải đọc từ `predictions.jsonl` + `metrics.json`, nhưng demo
  **không có hai file này**.
- Vì thiếu `predictions.jsonl` / `metrics.json`, mình chấm lại 30 câu trong gallery bằng
  chính `bench_eval.score_predictions` và audit tay từng câu.
- **13/30 id trong gallery không còn trong `data/processed/bench/v1/test_task/examples.jsonl`
  hiện tại**; 17/30 id còn lại khớp gold. Nghĩa là demo được sinh trên một snapshot khác
  (hoặc file đã bị rebuild), nên **không tái lập được** bằng file hiện tại. Muốn so sánh
  prompt/model công bằng, phải freeze `examples.jsonl` + `predictions.jsonl` + `metrics.json`
  của đúng lần chạy.
- Gallery không lưu cờ `with_image`, nên không xác nhận được lần chạy này có truyền ảnh hay
  không. Nếu có truyền ảnh thì ảnh eval phải là **ảnh raw**; ảnh trong `images/` đã burn
  box + nhãn kiểu `container: Customer ID`, dùng cho review bằng mắt thì được, nhưng
  **không được dùng làm input cho answerer/generator** vì nhãn đã lộ đáp án.

---

## 2. Chấm lại 30 câu

Quy ước **"dùng được"** ở đây chặt hơn `shape`: câu phải (1) self-contained, (2) nêu đúng
anchor bằng label/role, (3) đúng intent của type, (4) không lộ đáp án. Một câu có dấu `?`
và đúng template vẫn có thể bị tính là **không dùng được**.

| type | n | asks | shape | referent | leak | token F1 | ROUGE-L | dùng được | lỗi chính |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `container_membership` | 5 | 1.00 | 1.00 | n/a → 0/5 | 0.00 | 0.30 | 0.30 | **0/5** | lặp "control marked \*", không nêu anchor |
| `sibling_disambiguation` | 5 | 1.00 | 0.20 | 0.40 | 0.00 | 0.25 | 0.22 | **0/5** | không nêu "có N control cùng label", 1 câu lộ đáp án |
| `absence` | 5 | 1.00 | 1.00 | 0.50 | 0.00 | 0.57 | 0.48 | **0/5** (1 gần) | mất section, dùng reference làm section |
| `consequence` | 5 | 1.00 | 1.00 | 0.80 | 0.00 | 0.65 | 0.55 | **4/5** | 1 câu generic; 1 câu sai role |
| `target_label` | 5 | 1.00 | 1.00 | n/a | 0.00 | 0.24 | 0.24 | **0/5** | 5/5 giống hệt, "marked \*" |
| `target_region` | 5 | 1.00 | 1.00 | n/a | 0.00 | 0.35 | 0.24 | **1/5** | 4/5 "marked \*", không nêu anchor |
| **tổng** | **30** | **1.00** | **0.87** | **0.50** | **0.00** | **0.39** | **0.34** | **5/30** |  |

Điểm đáng chú ý: `shape = 0.87` và `leak = 0.00` **không có nghĩa là câu hỏi tốt**. Ví dụ
`container_membership` đạt `shape = 1.00` chỉ vì câu có cụm "which section"; nó không hề
nêu control nào. `leak = 0.00` vì câu không nhắc đúng nguyên văn đáp án, nhưng vẫn có câu
lộ đáp án bằng descriptor (xem §3.2, row 8).

---

## 3. Nhận xét từng type

### 3.1 `container_membership` — 0/5 dùng được

Cả 5 câu **giống hệt nhau**:

> `Which section of the page contains the control marked *?`

| # | website | anchor vàng | đáp án vàng | kết luận |
| ---: | --- | --- | --- | --- |
| 1 | budget | text field `"Enter your pick-up location or zip code"` | `Customer ID` | ✗ không nêu anchor |
| 2 | ryanair | text field `"Search event name or location"` | `Terms of use` | ✗ không nêu anchor |
| 3 | rentalcars | label `"Airport (rental car center)"` | `Location (Liverpool Airport, GB (LPL))` | ✗ không nêu anchor |
| 4 | sixflags | link `"Tickets & Passes"` | `Search` | ✗ không nêu anchor |
| 5 | amtrak | checkbox `"on"` | `Plus Icon` | ✗ không nêu anchor |

Đây gần như là **bản sao của câu "Bad (forbidden)" trong `bench_eval.py`**:

```python
# src/mind2web_vqg/treevqg/bench_eval.py, _RULES
"- Bad (forbidden): Which section contains the control marked *?\n"
"- Good: Which section of the page contains the \"Checkout\" button?\n"
```

Câu model sinh chỉ thêm "of the page" — đúng kiểu **prompt contamination**: prompt đưa
một câu cấm vào để dạy, nhưng model 7B lại copy chính câu đó. Ngoài ra `TYPE_PROMPTS`
cũng nhắc "(marked \* in the tree)" trong mọi type, càng làm mô hình bám vào placeholder.

**Hệ quả:** người trả lời nhìn ảnh raw không biết "control marked \*" là control nào. Câu
không trả lời được, dù `shape = 1.00`.

**Lưu ý về gold:** 3/5 đáp án container trông đáng ngờ (`Terms of use`, `Search`,
`Plus Icon`). Rất có thể đây là lỗi heuristic `_section` của benchmark, không phải lỗi
model; cần audit gold trước khi dùng 5 row này để kết luận về model.

### 3.2 `sibling_disambiguation` — 0/5 sạch, 1 câu lộ đáp án

Gold luôn có dạng: *"There are N controls labelled X. Which one should the user choose for
<task>?"* — câu tốt **buộc phải** nêu (a) có nhiều control cùng label, (b) label dùng chung,
(c) hỏi "which one". Không câu nào làm đủ.

| # | website | gold (label / N / đáp án) | câu model | kết luận |
| ---: | --- | --- | --- | --- |
| 6 | budget | `mm/dd/yyyy` / 2 / top-center | Which input field should I use to enter my pick-up location or zip code? | ✗ sai referent (hỏi ô pick-up, không phải ô ngày) |
| 7 | rentalcars | `00:00` / 2 / top-center | Which time slot dropdown should I select for the pick-up time? ? | △ đúng ý pick-up time, nhưng không nêu `00:00`, không nói có 2 |
| 8 | carnival | `Select` / 3 / "Full amount due today," | Which button labeled "Select" under the "Full amount due today," section should I click to book the interior room? ? | ✗ **lộ đáp án**: câu đã nói luôn section đáp án |
| 9 | eventbrite | `Las Vegas` / 2 / "Popular in" | Which input field should I use to search for free fashion conventions in San Francisco? | ✗ sai role (input vs dropdown), không nêu `Las Vegas` |
| 10 | united | `Check-in` / 2 / `Dates*` | Which input field should I use to enter the check-in date for my hotel search? | △ đúng concept `Check-in`, nhưng không nói có 2, không hỏi "which one" |

- Row 8 là ví dụ rõ nhất cho **metric leak bị hụt**: đáp án là `"the one in 'Full amount
  due today,'"`, câu hỏi đã nêu `"Full amount due today,"` → lộ đáp án, nhưng
  `answer_mentioned()` trả `False` vì nó so khớp nguyên chuỗi / toàn bộ token của đáp án.
- Row 6 hỏi sai control hẳn (ô pick-up thay vì ô `mm/dd/yyyy`), cho thấy model không đọc
  candidate set trong tree.
- Không câu nào nói "There are 2/3 ...", nên **không phải câu disambiguation**, chỉ là câu
  "which input field..." chung chung.

### 3.3 `absence` — 0/5 đúng nghĩa, 1 câu gần đúng

Gold có dạng: *"Does the `<section>` contain a `<control>` that the user could use for
<task>?"* — phải giữ **cả section lẫn control**, và trả lời Yes/No.

| # | website | gold (section → control / đáp án) | câu model | kết luận |
| ---: | --- | --- | --- | --- |
| 11 | amtrak | `"Book Trip"` → `"FIND TRAINS"` / No | Does the page contain a button labeled "FIND TRAINS"? ? | ✗ bỏ section, đổi thành "the page" → đổi nghĩa Yes/No |
| 12 | budget | `"Hi,"` → `"Cars & Services"` / No | Does the "Cars & Services" section contain a control the user could use for booking a Standard SUV? ? | ✗ dùng reference làm section, hỏi sai anchor |
| 13 | sixflags | `"Skip to Content"` → `"Search"` / No | Does the page contain a control that allows users to add a meal dining plan to a diamond pass? ? | ✗ hỏi task-level, không phải absence của section/control |
| 14 | foxsports | `"Cancel"` → `"Formula 1"` / Yes | Does the section under the "Formula 1" heading contain a control the user could use for adding Formula 1 to their followed sports? ? | ✗ dùng reference làm heading, sai anchor |
| 15 | kbb | `"Condition"` → `"on"` / Yes | Does the section labeled "Condition" in the "Price Range" sidebar contain a control the user could use to filter used Mercedes cars made between 2004 to 2012? ? | △ gần đúng section `Condition`, nhưng mất reference `"on"` |

Điểm chung: model **giữ được form yes/no** nên `shape = 1.00`, nhưng **đổi anchor/section**
hoặc hỏi ở mức cả trang. Với absence, đổi section là đổi đáp án — đây là lỗi semantic, không
phải lỗi diễn đạt.

Gold của absence cũng có vấn đề: `"Hi,"`, `"Cancel"`, `"Skip to Content"`, `"on"` là những
section/label rất yếu, có row trông như sai (ví dụ `"on"` chỉ là label của checkbox). Cần
audit trước khi dùng làm metric chính.

### 3.4 `consequence` — 4/5, type tốt nhất

| # | website | anchor | câu model | kết luận |
| ---: | --- | --- | --- | --- |
| 16 | budget | link `"Continue"` | What happens after the user clicks the "Continue" link? ? | ✓ |
| 17 | airbnb | button `"Save"` | What happens after the user activates the control marked *? | ✗ placeholder |
| 18 | carnival | button `"Continue"` | What happens after the user clicks the "Continue" button? | ✓ |
| 19 | ryanair | button `"Done"` | What happens after the user clicks the "Done" button? | ✓ |
| 20 | amazon | container `"Go"` | What happens after the user clicks the "Go" button? | ✓ (role hơi lệch: container → button) |

Đây là type duy nhất mà đa số câu **nêu đúng anchor + đúng intent**. Lý do: template
"What happens after the user clicks the X?" dễ, và anchor thường có label rõ. Tuy nhiên
câu vẫn lặp một template, và đáp án consequence là nhãn silver (navigation/submission/
transaction) khá thô; cần kiểm tra answerability chứ không chỉ `shape`.

### 3.5 `target_label` — 0/5 self-contained

Cả 5 câu giống hệt:

> `What text is written on the control marked *?`

Gold dạng: *"What text is shown on the `<role>` that the user needs for <task>?"*

Đây là type control/legacy (không tree-dependent), nên việc model làm câu dễ là bình thường.
Nhưng câu hiện tại **không nêu role, không nêu task, chỉ có "marked \*"**, nên người trả lời
không có tree/annotation sẽ không biết hỏi control nào. Nếu chấp nhận cho answerer nhìn tree
thì câu này "answerable", nhưng như vậy không còn là VQG self-contained. Nên giữ nó làm
control, nhưng vẫn phải viết lại cho self-contained.

### 3.6 `target_region` — 1/5

| # | website | anchor | câu model | kết luận |
| ---: | --- | --- | --- | --- |
| 26 | budget | text field (không label) | WHERE is the control marked * located on the page? | ✗ placeholder; anchor không label nên càng khó |
| 27 | ryanair | button `"Ireland"` | WHERE is the button marked * located on the page? | ✗ placeholder |
| 28 | rentalcars | checkbox `"17"` | Where is the control marked * located on the page? | ✗ placeholder |
| 29 | marriott | button `"Find & Reserve"` | Where is the button labeled "Find & Reserve" located on the page? | ✓ nêu đúng anchor |
| 30 | amtrak | button `"SAVE AND CONTINUE"` | WHERE is the button marked * located on the page? | ✗ placeholder |

Chỉ row 29 là câu hoàn chỉnh. 4/5 còn lại lặp placeholder; row 26 còn khó vì anchor không có
label, cần dùng role + text xung quanh (hoặc mô tả vị trí tương đối) thay vì "\*".

---

## 4. Vì sao metric hiện tại "xanh" mà câu vẫn tệ

| metric | code kiểm tra gì | vì sao bị lệch | ví dụ |
| --- | --- | --- | --- |
| `asks` | chỉ cần có `?` | câu placeholder vẫn có `?` | 30/30 = 1.00 |
| `shape` | substring hints (`which section`, `what happens`, `what text`...) | không kiểm tra có nêu anchor; câu "which section ... marked \*" vẫn pass | container `1.00` dù 0/5 dùng được |
| `referent` | các span trong ngoặc kép của gold, bỏ span trùng task | 3/5 container trả `n/a` vì anchor trùng task; câu generic không bị phạt | container `n/a`, không phải 0 |
| `leak` | đáp án gold xuất hiện nguyên chuỗi / đủ token | bỏ sót leak bằng descriptor; đáp án dài nên khó match | row 8 nêu "Full amount due today," mà `leak = False` |
| `token F1` / `ROUGE-L` | trùng từ với một gold template | thấp là bình thường zero-shot; không đo đúng/sai | trung bình 0.39 nhưng không nói câu nào dùng được |
| `warnings` | ngưỡng trung bình | các mean đều "đẹp" nên không cảnh báo gì | không warning nào cho 15 câu có `*` |

**Kết luận:** bộ metric hiện tại phù hợp để bắt lỗi run hỏng (model không sinh câu, leak
nguyên văn), **không phù hợp để đánh giá chất lượng câu hỏi**. Cần thêm metric nội dung:
anchor mention, self-contained, descriptor leak, answerability, human pass.

---

## 5. Nguyên nhân gốc (xếp theo tác động)

1. **Prompt contamination (lớn nhất).** `_RULES` đưa nguyên văn câu cấm
   `"Which section contains the control marked *?"`, và `TYPE_PROMPTS` lặp "(marked \* in
   the tree)" ở cả 6 type. Model 7B copy placeholder thay vì thay bằng label. 5/5 câu
   container và 5/5 câu target_label là bằng chứng.
2. **Không có anchor context rõ ràng.** Tree dài 66–88 dòng, dấu `*` nằm ở dòng cuối;
   prompt không có block kiểu `Anchor: text field "..."` ở đầu. Model phải tự quét cây và
   thường bỏ cuộc bằng câu generic. Nó cũng có xu hướng bám entity nổi bật trong task
   (pick-up location, check-in, Formula 1...) hơn là node được đánh dấu `*` — đúng kiểu lỗi
   ở sibling/absence.
3. **Type prompt chỉ tả "hình thức", không tả "nội dung bắt buộc".** Ví dụ container chỉ
   nói "ask which section contains the target control"; không nói "phải nêu label + role
   của anchor". 7B thỏa mãn hình thức là dừng.
4. **Không có validator / repair loop.** Không có bước reject câu chứa `*`, câu không nêu
   anchor, câu lặp, câu lộ đáp án; cũng không regenerate với feedback.
5. **Sibling/absence cần thông tin quan hệ.** Model không được cung cấp tóm tắt kiểu
   "2 text field cùng label `mm/dd/yyyy`" hay "section `Book Trip` + control `FIND
   TRAINS`"; đọc 80 dòng tree để tự suy ra là quá khó với 7B.
6. **Metric không phạt lỗi thật.** `shape`/`leak` đều pass; `referent` `n/a`; không có
   answerability. Vì vậy vòng lặp cải tiến không có tín hiệu đúng.
7. **Decoding & prompt hygiene.** Câu lặp nhiều, 8/30 câu có `"? ?"` (dấu `?` thừa).
   Nếu đang dùng greedy (nhiều khả năng, vì `APIModel` mặc định `temperature=0.0`), nên
   thử temperature 0.3–0.7 và few-shot để tăng diversity. Dấu `?` thừa không sai semantic
   nhưng là dấu hiệu instruction-following yếu.
8. **API backend đang có bug.** `load_model()` truyền `max_new_tokens` vào `APIModel`,
   nhưng `APIModel.__init__` nhận `max_tokens` → chạy `--model api/...` sẽ `TypeError`
   trước khi gọi Groq/OpenAI. Cần sửa trước khi thử API.
9. **Gold/snapshot chưa đáng tin.** 13/30 id không còn trong examples hiện tại; một số
   container/absence gold trông sai; ảnh gallery đã burn nhãn đáp án. Nếu dùng ảnh gallery
   làm input cho human/answerer thì leak trực tiếp.

---

## 6. Phương hướng tốt hơn

### 6.1 Quick win: sửa prompt (1–2 giờ)

Mục tiêu: **không còn ký tự `*` hay cụm `marked *`**; câu nào cũng nêu anchor bằng
label + role.

1. **Bỏ hoàn toàn câu "Bad (forbidden)"** khỏi `_RULES`. Với model nhỏ, ví dụ cấm dễ trở
   thành mẫu để copy. Thay bằng hướng dẫn positive:
   ```text
   - Refer to the target element by its visible label and role, e.g.
     the "Continue" button, the "mm/dd/yyyy" text field, the "Select" link.
   - If the element has no label, describe it by role plus its nearest visible text.
   ```
2. **Bỏ "(marked \* in the tree)" khỏi `TYPE_PROMPTS`.** Dấu `*` chỉ nên tồn tại trong
   tree, không nên xuất hiện trong instruction.
3. **Thêm block anchor trước tree**, ví dụ:
   ```text
   Anchor (the element the question must be about):
   - role: text field
   - label: "Enter your pick-up location or zip code"
   - depth: 17
   - breadcrumb: EXPLORE > Customer ID > Enter your pick-up location or zip code
   ```
   Với `absence`, đưa `Control to ask about` lên trước tree và lặp lại sau tree.
4. **Với sibling, thêm sibling summary** (không lộ đáp án):
   ```text
   Sibling set: 2 text fields share the label "mm/dd/yyyy".
   The target is one of them; do not say which.
   Ask: "There are 2 text fields labelled ... Which one ...?"
   ```
5. **Với target_label, không đưa label của anchor** (vì label là đáp án). Chỉ đưa role +
   task, và yêu cầu hỏi "What text is shown on the <role> the user needs for <task>?"
6. **Output contract + validator**:
   ```text
   Output exactly one self-contained question ending with "?".
   Do not use the words "marked", "star", "*", "this control", "the element" as placeholders.
   Do not answer the question and do not name the answer region/section.
   ```
   Sau đó reject nếu câu chứa `*`, `marked`, `the control`, `the element`, hoặc không chứa
   label/role của anchor; regenerate tối đa 2 lần.

### 6.2 Hướng khuyến nghị: blueprint → verbalizer

Thay vì để model tự đọc tree rồi "nghĩ ra" câu, tách làm 2 bước:

1. **Blueprint (deterministic, từ row/referents):**
   ```python
   plan = {
       "type": "sibling_disambiguation",
       "shared_label": "mm/dd/yyyy",
       "role": "text field",
       "n_candidates": 2,
       "task": "Book a Standard SUV ...",
       "must_include": ["mm/dd/yyyy", "2", "which one"],
       "must_not_include": ["top-center", "top-right", "the answer descriptor"],
   }
   ```
2. **Verbalizer (LLM):** chỉ nhận blueprint + 2–3 few-shot examples, viết lại thành câu tự
   nhiên. Nếu model viết sai, validator bắt và sửa; blueprint đảm bảo **nội dung không thể
   sai** dù model yếu.

Lợi ích: test được từng phần, dễ debug, không phụ thuộc model 7B có "hiểu" tree hay không.
Đây là hướng mình khuyến nghị trước khi scale lên 120 câu hoặc training data.

Bảng slot theo type:

| type | slot bắt buộc | được phép đưa vào prompt | bị cấm |
| --- | --- | --- | --- |
| `container_membership` | anchor role + label, task, "which section" | anchor label/role | container title (đáp án) |
| `sibling_disambiguation` | shared label + role + N, task, "which one" | shared label, role, N | vị trí/section của anchor (đáp án) |
| `absence` | section title + reference role/label, task, yes/no | cả hai | đáp án Yes/No |
| `consequence` | anchor role + label, task, "what happens" | anchor label/role | đáp án consequence |
| `target_label` | anchor role, task, "what text" | role + task | label (đáp án) |
| `target_region` | anchor role + label (nếu có), task, "where" | role/label | region (đáp án) |

### 6.3 Riêng sibling và absence

- **Sibling:** câu phải có đủ 3 phần: `(1) There are N <role> labelled "<label>"`,
  `(2) Which one should the user choose`, `(3) for <task>?`. Không được nêu section/region
  của anchor. Validator kiểm tra `N`, label, role, và kiểm tra câu không chứa descriptor
  đáp án.
- **Absence:** câu phải có đủ `Does the "<section>" section contain a "<control>" <role>...`
  và kết thúc bằng `?`. Không được đổi thành "Does the page...". Validator kiểm tra cả
  section title lẫn reference label; nếu thiếu một trong hai → reject.
- Cả hai type nên lấy thông tin từ `row["referents"]`:
  `kind=anchor`, `kind=container`, `kind=candidate`, `kind=reference` — không nên bắt model
  tự suy ra từ text tree.

### 6.4 Nâng cấp evaluation

Thêm các metric sau (theo thứ tự ưu tiên):

| metric | định nghĩa | mục tiêu |
| --- | --- | --- |
| `placeholder_rate` | câu chứa `*`, `marked`, "the control", "the element" | **0** |
| `anchor_mention_rate` | câu chứa label hoặc role của anchor | **≥ 0.90** |
| `self_contained_rate` | câu trả lời được nếu chỉ có ảnh raw + task, không có tree | **≥ 0.90** |
| `type_intent_rate` | đúng intent type (which section / which one / yes-no / what happens / what text / where) | **≥ 0.90** |
| `descriptor_leak_rate` | câu chứa container title / anchor region / đáp án descriptor | **0** |
| `diversity` | tỉ lệ câu unique / entropy n-gram | **≥ 0.80** nếu làm training data |
| `answer_match` | answerer mạnh (hoặc human) trả lời câu sinh ra, so với gold | **≥ 0.70** |
| `human_pass` | 2 annotator chấm rubric 5 tiêu chí | **≥ 0.75**, báo kappa |

**Answerability là metric quan trọng nhất.** Cách làm: đưa `raw screenshot + câu model
sinh` cho một VLM mạnh (GPT-4o/Gemini/Claude) hoặc human, lấy câu trả lời, so với gold
theo exact/normalized/LLM-judge. Nếu answerer không trả lời được thì câu hỏi sai, bất kể
`shape`/`leak` đẹp thế nào. Đây là cách duy nhất bắt được lỗi "which section ... marked \*".

Sửa `referent_coverage` để dùng `row["referents"]` thay vì chỉ quoted spans trong gold:
- `anchor_mention`: anchor label/role có trong câu?
- `container_mention`: container title có trong câu? (nếu có → leak)
- `candidate_coverage`: câu có nêu candidate label/count?
- `reference_mention`: reference label có trong câu? (cho absence)

Với human eval: 2 annotator, rubric nhị phân:
1. Câu có self-contained không?
2. Có nêu đúng anchor không?
3. Có đúng intent type không?
4. Có lộ đáp án không?
5. Answerer có trả lời được không?

Chấm 20 câu/type (không phải 5), báo pass rate + Cohen's kappa. Ẩn hết box/nhãn trên ảnh.

### 6.5 Thử API miễn phí (Groq) và model lớn hơn

Trước hết sửa bug `load_model()`:

```python
# src/mind2web_vqg/treevqg/bench_eval.py
kwargs = {"max_tokens": max_new_tokens} if resolved.startswith("api/") else {
    "max_new_tokens": max_new_tokens
}
```

Sau đó chạy Groq qua OpenAI-compatible endpoint:

```powershell
uv sync --extra api
$env:OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
$env:OPENAI_API_KEY  = "gsk_..."
uv run m2w-eval-bench --split test_task --per-type 5 `
  --model api/llama-3.3-70b-versatile `
  --out-dir outputs/bench_eval_demo_3_groq
```

Gợi ý thử:
- `api/llama-3.3-70b-versatile` (text-only, follow instruction tốt hơn 7B)
- `api/qwen/qwen3-32b` hoặc model Qwen lớn nếu Groq còn cho
- `api/openai/gpt-oss-120b` nếu tài khoản Groq có
- Sau này có ngân sách: `api/gpt-4o-mini` / `api/gpt-4.1-mini` qua OpenAI

Thiết kế ablation:

| biến | mức |
| --- | --- |
| prompt | v1 (hiện tại) vs v2 (bỏ bad example + anchor block) |
| method | prompt-only vs blueprint → verbalizer |
| model | Qwen 7B local vs 70B API |
| input | text-only vs + raw screenshot |
| decoding | greedy vs temperature 0.3–0.7 |

Đừng so sánh bằng token F1; dùng `placeholder_rate`, `anchor_mention`, `answer_match`,
`human_pass`. Kỳ vọng: model 70B tuân thủ tốt hơn, nhưng **nếu prompt vẫn thiếu anchor
context thì 70B cũng chỉ viết câu generic hay hơn**, không sửa được lỗi nội dung.

### 6.6 Dữ liệu / tree / gold

- Audit 5 row container và 5 row absence: các đáp án `Terms of use`, `Search`, `Plus Icon`,
  `"Hi,"`, `"Cancel"`, `"Skip to Content"`, `"on"` cần kiểm tra lại bằng mắt. Nếu gold sai
  thì metric vô nghĩa.
- Sửa gold bị cắt task (`...pick-u…`) và các câu hỏi mà ngay cả human cũng không trả lời
  được nếu chỉ nhìn ảnh.
- Freeze snapshot: lưu `examples.jsonl` + `predictions.jsonl` + `metrics.json` theo
  `run_id`/ngày; demo hiện tại thiếu 2 file sau và 13/30 id đã lệch.
- Gallery: giữ ảnh annotated cho review, nhưng tạo thêm bản **raw** cho eval/human; đừng
  burn nhãn `container: ...` vào ảnh dùng để trả lời.
- Thêm `referents` vào scoring; đừng dựa vào quoted spans.

---

## 7. Kế hoạch thử tiếp (gợi ý)

| bước | việc | output | tiêu chí qua |
| ---: | --- | --- | --- |
| 0 | Freeze 30 row + predictions + metrics; fix API kwargs | snapshot + baseline | tái lập được |
| 1 | Prompt v2: bỏ bad example, thêm anchor block, validator | 30 câu mới | placeholder 0, anchor ≥ 0.9, human pass ≥ 0.6 |
| 2 | Blueprint → verbalizer cho container/sibling/absence | 30 câu mới | human pass ≥ 0.8, descriptor leak 0 |
| 3 | Groq 70B + prompt v2/blueprint | bảng so sánh | answer_match ≥ 0.7 |
| 4 | Scale 120 row + answerer/judge + 2 annotator | báo cáo cuối | pass ≥ 0.75, kappa ≥ 0.6 |

Nếu chỉ chọn một việc để làm ngay: **bỏ câu "Bad (forbidden)" và thêm anchor block**.
Đây là thay đổi nhỏ nhưng sửa đúng cơ chế gây ra 5/5 câu container hiện tại.

---

## 8. Kết luận

Nhận xét ban đầu là đúng hướng: `container_membership` và `sibling_disambiguation` là hai
type tệ nhất. Nhưng "các phần còn lại chung chung" cũng là lỗi thật, không chỉ là văn
phong: `absence` đổi section, `target_label`/`target_region` dùng placeholder, nên câu
không trả lời được nếu không có tree. `consequence` là ngoại lệ tốt (4/5).

Vấn đề chính không nằm ở việc 7B "không đủ thông minh", mà ở chỗ **prompt đang dạy model
viết câu tồi và metric đang khen câu tồi**. Sửa prompt + thêm validator + đo answerability
trước; sau đó mới thử 70B/Groq/GPT để so sánh. Nếu làm ngược lại, model lớn hơn có thể chỉ
viết ra câu generic trôi chảy hơn, còn lỗi nội dung vẫn còn.

---

## Phụ lục A — Vị trí code liên quan

| File | Dòng | Nội dung |
| --- | ---: | --- |
| `src/mind2web_vqg/treevqg/bench_eval.py` | 67–92 | `TYPE_PROMPTS` — đang chứa "(marked \* in the tree)" |
| `src/mind2web_vqg/treevqg/bench_eval.py` | 99–109 | `_RULES` — chứa câu "Bad (forbidden)" bị model copy |
| `src/mind2web_vqg/treevqg/bench_eval.py` | 133–145 | `build_prompt()` — nơi nên thêm anchor block |
| `src/mind2web_vqg/treevqg/bench_eval.py` | 321–332 | `referent_coverage()` — nên dùng `row["referents"]` |
| `src/mind2web_vqg/treevqg/bench_eval.py` | 335–350 | `question_shape_ok()` — chỉ kiểm tra hình thức |
| `src/mind2web_vqg/treevqg/bench_eval.py` | 204–216 | `answer_mentioned()` — bỏ sót descriptor leak |
| `src/mind2web_vqg/treevqg/bench_eval.py` | 591–607 | `load_model()` — bug `max_new_tokens` với APIModel |
| `src/mind2web_vqg/models/api.py` | 35–54 | `APIModel.__init__` — nhận `max_tokens`, không nhận `max_new_tokens` |

## Phụ lục B — Prompt v2 gợi ý (rút gọn)

```text
You write ONE self-contained evaluation question about a web page.

Question type: container_membership
Intent: ask which section/card/form/panel of the page contains the target control.

Anchor (the element the question must be about):
- role: text field
- label: "Enter your pick-up location or zip code"
- breadcrumb: EXPLORE > Customer ID > Enter your pick-up location or zip code

User's task: Find cars that can be picked up at SFO on April 20, 2023 and returned on April 27, 2023.

Requirements:
- Name the anchor by its visible label and role, e.g. the "Enter your pick-up location or zip code" text field.
- Ask which section/card/form/panel of the page contains it.
- Do NOT use "marked", "star", "*", "this control", or "the element".
- Do NOT name the section/card/form that contains it (that is the answer).
- Output exactly one question ending with "?".
```

Với sibling, thay phần Intent/Anchor bằng:

```text
Question type: sibling_disambiguation
Sibling set: 2 text fields share the label "mm/dd/yyyy".
The target is one of them; do not say which one.
Intent: ask which of the 2 controls the user should choose for the task.
Requirements:
- Say that there are 2 text fields labelled "mm/dd/yyyy".
- Ask "Which one ...?" and include the task.
- Do NOT name the target's section or region (that is the answer).
```

Với absence:

```text
Question type: absence
Section (anchor): "Book Trip" container
Control to ask about: "FIND TRAINS" button
Intent: ask a YES/NO question: does the section contain that control for the task?
Requirements:
- Include both the section title and the control label.
- Start with Does/Do/Is/Are/Can.
- Do not answer Yes/No.
```
