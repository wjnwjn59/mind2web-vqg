# Kế hoạch benchmark-only — không train

**Ngày:** 03/12/2026  
**Trạng thái:** kế hoạch thực thi  
**Phạm vi:** chỉ xây **dataset + benchmark**; **không train**, không fine-tune, không triển khai
Structural Encoder / Vision Encoder / fusion / loss / trainer.  
**Tài liệu liên quan:** [`start-here.md`](start-here.md) ·
[`bench-demo-3-review.md`](bench-demo-3-review.md) · [`bench-v1.md`](bench-v1.md) ·
[`plan/optional-method/`](plan/optional-method/) (ngoài phạm vi).

---

## 0. Chốt phạm vi

### 0.1 Trong phạm vi

- Audit và freeze dataset benchmark.
- Sửa prompt v1 → v2.
- Thêm validator cho câu hỏi sinh ra.
- Thêm answerer để đo **answerability**.
- Chạy nhiều model có sẵn (local VLM + API) trên cùng condition.
- Đo metric tự động + human eval.
- Viết report, dataset card, manifest, hướng dẫn tái lập.

### 0.2 Ngoài phạm vi

- Train/fine-tune bất kỳ model nào.
- Structural encoder, vision encoder, cross-attention fusion.
- Anchor controller học, contrastive loss, center loss.
- Method track cho paper.
- Mở rộng sang train split để train.

> Nếu sau này làm method/paper, tách thành nhánh riêng. Không trộn vào benchmark vì sẽ làm
> mất tính so sánh công bằng giữa các model.

### 0.3 Nguyên tắc bất biến

1. **Gold answer không bao giờ đi vào prompt của generator.** Chỉ scorer/validator được dùng.
2. **Không dùng ảnh annotated** (ảnh đã burn box/nhãn) làm input cho generator, answerer hoặc
   human eval. Chỉ dùng ảnh raw. Ảnh annotated chỉ để review bằng mắt.
3. **Tách generator và answerer.** Generator thấy `condition`; answerer chỉ thấy
   `input` (task + question) và ảnh raw.
4. **Cùng một input, cùng một prompt, cùng một output contract** cho mọi model trong một
   condition. Nếu tune riêng cho từng model, phải báo cáo thành condition riêng.
5. **Mọi run phải tái lập được:** lưu prompt, config, model version, predictions, metrics,
   snapshot hash.
6. **Không chấm chỉ bằng `shape`/`leak`.** Phải có anchor, self-contained, answerability.
7. **Không scale lên 120/300 câu trước khi prompt v2 + validator qua gate.**
8. **Không gộp oracle blueprint vào bảng model.** Oracle chỉ là upper bound/chẩn đoán.

---

## 1. Mục tiêu và câu hỏi nghiên cứu

Benchmark cần trả lời được 5 câu:

| # | Câu hỏi | Cách đo |
| ---: | --- | --- |
| H1 | Model có thực sự dùng tree, hay chỉ đọc ảnh? | so `text-only` vs `tree+image` |
| H2 | Prompt sạch có sửa được lỗi placeholder? | v1 vs v2, `placeholder_rate` |
| H3 | Structured blueprint có giúp container/sibling/absence? | prompt-only vs blueprint non-oracle |
| H4 | Model lớn có sửa được lỗi nội dung, hay chỉ viết mượt hơn? | 7B vs 70B/API, `answer_match` |
| H5 | Câu hỏi có thực sự trả lời được không? | answerer + human pass |

Điểm quan trọng: **H4 là câu hỏi dễ bị kết luận sai nhất.** Một model 70B có thể viết câu
hay hơn nhưng vẫn không nêu đúng anchor/container. Vì vậy không được lấy token F1/ROUGE-L
làm điểm chính.

---

## 2. Kiến trúc benchmark

```
Bench row
  condition + raw image + gold question/answer/referents
        │
        ├─► Generator ──► prediction
        │                     │
        │                     ├─► Validator ──► flags (placeholder, leak, anchor, ...)
        │                     └─► Scorer ─────► automatic metrics
        │
        ├─► Answerer (prediction + task + raw image) ──► answer
        │                                              │
        │                                              └─► answer_match
        │
        └─► Human judge ──► type_ok / anchor_ok / self_contained / no_leak / answerable
```

### 2.1 Generator

- Input: `row["condition"]` + optional raw screenshot.
- Output: đúng một câu hỏi, kết thúc bằng `?`.
- Không được thấy `row["answer"]`, `row["question"]`, `row["referents"]` (trừ khi đó là
  condition hợp lệ của benchmark).
- Lưu nguyên văn output, kể cả câu lỗi. Không tự sửa output trước khi chấm.

### 2.2 Validator

Validator là lớp kiểm tra **sau khi model sinh**, không phải bước viết lại câu hỏi.

- Chạy trên mọi prediction.
- Trả về danh sách lỗi + cờ `valid`.
- Nếu dùng repair loop: được phép regenerate tối đa 2 lần, nhưng phải lưu cả bản gốc và
  bản regenerate; không được im lặng thay thế.
- Validator không được dùng để “làm đẹp” kết quả của một model mà không báo cáo.

### 2.3 Answerer

- Input chính: `row["input"]` (task + question) + **raw screenshot**.
- Không đưa tree cho answerer trong điều kiện chính, vì mục tiêu là kiểm tra câu hỏi có
  self-contained và trả lời được từ ảnh hay không.
- Có thể chạy thêm điều kiện `tree+question` như chẩn đoán, nhưng phải báo cáo riêng.
- **Ngoại lệ `consequence`:** đáp án lấy từ trạng thái `t+1`, nên answerer chỉ có ảnh hiện
  tại sẽ không trả lời được. Cần một trong hai:
  - đưa thêm ảnh/trạng thái `t+1` (và ghi rõ đây là điều kiện trajectory), hoặc
  - chấm `consequence` bằng human/trajectory judge, không dùng answerer ảnh đơn.
- Với `absence`, answerer phải thấy section + control; ảnh raw là đủ nếu cả hai hiển thị.

### 2.4 Scorer

- Chấm automatic trước, human sau.
- Không dùng một metric chung cho mọi type.
- Báo cáo theo `type`, `requires_tree`, `website`, `condition`, `model`.
- Với 120 row, thêm bootstrap 95% CI; không tuyên bố hơn kém nếu CI chồng lấn.

---

## 3. Các condition chuẩn

| ID | Condition | Input | Mục đích | Có tính là model? |
| --- | --- | --- | --- | --- |
| B0 | Text-only | tree outline | baseline ngôn ngữ | ✅ |
| B1 | VLM tree+image | tree + raw screenshot | baseline đa phương thức | ✅ |
| B2 | VLM + prompt v2 | tree + raw screenshot | sửa prompt contamination | ✅ |
| B3 | VLM + blueprint non-oracle | plan từ tree + raw screenshot | đo structured prompting | ✅ baseline |
| B4 | Oracle blueprint | plan từ gold referents | upper bound/chẩn đoán | ❌ không so sánh |
| G0 | Gold question | — | trần chất lượng | ❌ reference |

### 3.1 Ranh giới leakage của blueprint

| Type | Generator được thấy | Blueprint non-oracle được dùng | Cấm |
| --- | --- | --- | --- |
| `container_membership` | anchor label/role, task, tree | danh sách candidate container (không đánh dấu cái đúng) | container title đúng |
| `sibling_disambiguation` | shared label, role, N, task, tree | toàn bộ candidate + descriptor (không đánh dấu target) | descriptor của target |
| `absence` | section title, control label/role, task | cả hai, nhưng không answer | Yes/No |
| `consequence` | anchor label/role, task | anchor + action | consequence class |
| `target_label` | role + task | role + task | label của anchor |
| `target_region` | anchor label/role + task | anchor label/role | region |

> Nếu blueprint lấy trực tiếp `row["referents"]` và đánh dấu referent đúng, đó là **oracle**.
> Chỉ dùng cho B4, ghi rõ “oracle”, không đưa vào bảng so sánh model.

---

## 4. Prompt v2

### 4.1 Thay đổi bắt buộc so với v1

1. **Bỏ hoàn toàn** ví dụ:
   ```text
   - Bad (forbidden): Which section contains the control marked *?
   - Good: ...
   ```
   Model 7B đã copy nguyên câu “Bad” này.
2. **Bỏ `(marked * in the tree)`** khỏi mọi `TYPE_PROMPTS`. Dấu `*` chỉ tồn tại trong tree,
   không xuất hiện trong instruction.
3. **Thêm anchor block** trước tree:
   ```text
   Anchor (the element the question must be about):
   - role: text field
   - label: "Enter your pick-up location or zip code"
   - breadcrumb: EXPLORE > Customer ID > Enter your pick-up location or zip code
   ```
4. **Thêm sibling summary** cho `sibling_disambiguation`:
   ```text
   Sibling set: 2 text fields share the label "mm/dd/yyyy".
   The target is one of them; do not say which one.
   ```
5. **Thêm section + control** cho `absence`; không đổi thành “the page”.
6. **Output contract rõ ràng:**
   ```text
   Output exactly one self-contained question ending with "?".
   Do not use "marked", "star", "*", "this control", or "the element" as placeholders.
   Do not answer the question and do not name the answer region/section.
   ```
7. **Không đưa gold answer vào prompt** dưới bất kỳ dạng nào, kể cả `must_not_include`.

### 4.2 Anchor block theo type

| Type | Anchor block nên có | Không được có |
| --- | --- | --- |
| `container_membership` | anchor role + label + task | container title |
| `sibling_disambiguation` | shared label + role + N + task | target section/region |
| `absence` | section title + control label/role + task | Yes/No |
| `consequence` | anchor role + label + planned action + task | consequence class |
| `target_label` | anchor role + task | anchor label (đáp án) |
| `target_region` | anchor role + label (nếu có) + task | region |

### 4.3 Prompt v2 — khung gợi ý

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
- Name the anchor by its visible label and role.
- Ask which section/card/form/panel of the page contains it.
- Do NOT use "marked", "star", "*", "this control", or "the element".
- Do NOT name the section/card/form that contains it (that is the answer).
- Output exactly one question ending with "?".
```

Với `sibling_disambiguation`:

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

Với `absence`:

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

### 4.4 Blueprint + verbalizer

Đây là baseline không train, không phải method:

1. **Blueprint** lấy từ tree/condition (không lấy gold answer):
   ```json
   {
     "type": "sibling_disambiguation",
     "shared_label": "mm/dd/yyyy",
     "role": "text field",
     "n_candidates": 2,
     "task": "Book a Standard SUV ...",
     "required_phrases": ["mm/dd/yyyy", "2", "which one"],
     "forbidden_info": ["target section", "target region"]
   }
   ```
2. **Verbalizer** là LLM có sẵn, chỉ nhận blueprint + 2–3 few-shot.
3. **Validator** kiểm tra output với blueprint/final row.
4. Nếu blueprint lấy gold referent để đánh dấu đáp án → đó là B4 oracle, không phải B3.

---

## 5. Validator

### 5.1 Rule chung

Một câu hỏi hợp lệ phải:

- có đúng một dấu `?` ở cuối;
- không chứa `*`, `marked`, `star`, `this control`, `the element` (trừ khi đó là label thật);
- nêu anchor bằng label hoặc role;
- đúng intent của type;
- không lộ đáp án/descriptor;
- self-contained: người chỉ có ảnh raw + task trả lời được;
- không dài quá ~40 từ (cảnh báo, không reject cứng).

### 5.2 Rule theo type

| Type | Bắt buộc | Cấm |
| --- | --- | --- |
| `container_membership` | anchor label/role, “which section/card/form/panel” | container title |
| `sibling_disambiguation` | N, shared label, role, “which one”, task | target section/region |
| `absence` | section title + control label/role, yes/no opener | “the page” thay cho section, Yes/No |
| `consequence` | anchor label/role, “what happens/occurs” | consequence class |
| `target_label` | role + task, “what text/label” | anchor label |
| `target_region` | anchor label/role, “where/which region” | region |

### 5.3 Hành vi khi fail

- Ghi `valid=false`, `errors=[...]`.
- Nếu chạy repair: regenerate tối đa 2 lần, lưu `attempt=0/1/2`.
- Không loại row khỏi metric; báo cáo cả `valid_rate` và chất lượng trên toàn bộ.
- Nếu validator tự sửa câu, phải lưu bản gốc và đánh dấu `rewritten=true`.

---

## 6. Metric

### 6.1 Metric tự động

| Metric | Định nghĩa | Mục tiêu | Ghi chú |
| --- | --- | ---: | --- |
| `asks` | có `?` | ≥ 0.95 | run hỏng nếu thấp |
| `shape` | đúng form của type | ≥ 0.80 | chỉ là hình thức |
| `placeholder_rate` | chứa `*`/`marked`/placeholder | **0** | lỗi nặng nhất |
| `anchor_mention` | câu nêu anchor label hoặc role | ≥ 0.90 | `target_label` dùng role, không dùng label |
| `self_contained` | trả lời được chỉ với ảnh raw + task | ≥ 0.90 | heuristic + LLM judge |
| `descriptor_leak` | câu chứa đáp án/descriptor | **0** | theo type |
| `answer_match` | answerer trả lời đúng gold | ≥ 0.70 | type-specific |
| `human_pass` | 2 annotator chấm rubric | ≥ 0.75 | báo kappa |
| `diversity` | unique/self-BLEU/entropy | ≥ 0.80 | nếu dùng làm data |
| `valid_rate` | qua validator | ≥ 0.90 | không thay thế human |

### 6.2 Chấm `answer_match` theo type

| Type | Cách chấm |
| --- | --- |
| `target_label` | normalized exact match + token F1 |
| `target_region` | exact match |
| `container_membership` | exact match sau normalize; partial = chứa nhau |
| `sibling_disambiguation` | chọn đúng **candidate index**, không so chuỗi |
| `absence` | balanced accuracy + per-class P/R |
| `consequence` | accuracy 4 lớp + confusion matrix; cần next-state/human |

### 6.3 Metric từ `row["referents"]`

Thay vì chỉ dựa vào quoted spans trong gold:

- `anchor_mention`: anchor label/role có trong câu?
- `container_mention`: container title có trong câu? (nếu có → leak)
- `candidate_coverage`: câu có nêu candidate label/count?
- `reference_mention`: reference label có trong câu? (cho `absence`)

Với `target_label`, **không** dùng anchor label để chấm `anchor_mention` vì label là đáp án;
dùng role + task.

### 6.4 Human rubric

Mỗi row 5 câu nhị phân:

1. `type_ok`: đúng loại?
2. `anchor_ok`: đúng anchor/container/sibling set?
3. `self_contained`: chỉ cần ảnh raw + task trả lời được?
4. `no_leak`: không lộ đáp án/descriptor?
5. `answerable`: answerer/human trả lời đúng gold?

Chấm 100–120 row, stratified theo type; 2 annotator độc lập; báo Cohen's κ.

---

## 7. Data audit trước khi chạy

### 7.1 Freeze snapshot

- Chọn một `examples.jsonl` cố định; tính `sha256`.
- Lưu `git commit`, ngày, tham số build (`per_type`, `seed`, guard version).
- Demo hiện tại có **13/30 id không còn trong snapshot** → phải freeze lại trước khi so sánh.
- Không rebuild giữa các run nếu chưa đổi version.

### 7.2 Audit gold

- Kiểm tra 5 row `container_membership` và 5 row `absence` bị nghi sai:
  `Terms of use`, `Search`, `Plus Icon`, `"Hi,"`, `"Cancel"`, `"Skip to Content"`, `"on"`.
- Nếu gold sai, sửa hoặc loại row; không giữ lại để “đủ 20/type”.
- Kiểm tra `answer_in_input`, `answer_in_question`, `answer_in_condition`; nhớ rằng cột leak
  trong `summary.md` là leak của **gold**, không phải điểm model.

### 7.3 Ảnh

- Tạo hai bản:
  - `raw/`: ảnh gốc, dùng cho generator/answerer/human.
  - `annotated/`: ảnh burn box/nhãn, chỉ dùng để review.
- Không đưa `annotated/` vào bất kỳ input eval nào.

### 7.4 Quy mô

- 120 row `test_task` hiện tại là **pilot**, đủ để debug pipeline, chưa đủ để kết luận mạnh.
- Nếu mở rộng, ưu tiên `test_website` và `test_domain` (không cần train split).
- Mục tiêu release: 300–500 câu, cân bằng 6 type, ít nhất 10–15 website/type.
- Luôn báo cáo CI; không so sánh model chỉ dựa trên chênh lệch 1–2 câu.

---

## 8. Model matrix

| Model | Backend | Condition | Ghi chú |
| --- | --- | --- | --- |
| Qwen2.5-VL-7B | local VLM | B1/B2/B3 | baseline hiện tại |
| Qwen2.5-VL-72B | API/local lớn | B1/B2 | nếu có |
| GPT-4o-mini | API | B1/B2 | rẻ, ổn định |
| Gemini Flash | API | B1/B2 | nếu còn free tier |
| Llama 3.3 70B | Groq | B0 only | text-only, không so trực tiếp VLM |
| Human gold | — | G0 | reference |

Quy tắc:

- Cùng prompt, cùng output contract, cùng `temperature=0` cho run chính.
- Chạy thêm `temperature=0.5` cho 30 row để đo diversity/robustness (báo cáo riêng).
- Ghi `provider`, `model_version`, `date`, `cost`, `latency`.
- Không tune prompt riêng cho từng model trong bảng chính. Nếu có, tạo condition `B2-model-tuned`.
- Sửa bug `load_model()` (`max_new_tokens` → `max_tokens` cho `APIModel`) trước khi chạy API.

---

## 9. Tái lập và lưu artifact

Mỗi run lưu:

```text
outputs/bench_eval/<snapshot>/<condition>/<model>/<run_id>/
├── predictions.jsonl
├── metrics.json
├── report.md
├── config.json
├── prompt.txt
└── stdout.log
```

`config.json` tối thiểu:

```json
{
  "snapshot": "bench-v1-test_task-2026-12-03",
  "examples_sha256": "...",
  "git_commit": "...",
  "model": "vlm/Qwen/Qwen2.5-VL-7B-Instruct",
  "condition": "B2-tree-image-prompt-v2",
  "with_image": true,
  "temperature": 0.0,
  "max_tokens": 96,
  "prompt_version": "v2",
  "validator_version": "v1"
}
```

`predictions.jsonl` giữ tối thiểu:

```json
{
  "id": "...",
  "type": "...",
  "website": "...",
  "prediction": "...",
  "gold_question": "...",
  "gold_answer": "...",
  "image": "...",
  "model": "...",
  "condition": "B2",
  "valid": false,
  "errors": ["placeholder"],
  "attempt": 0
}
```

---

## 10. Phases và gate

| Phase | Việc | Output | Thời gian | Gate |
| ---: | --- | --- | ---: | --- |
| 0 | Freeze snapshot, audit gold, sửa API kwargs | snapshot + baseline sạch | 0.5–1 ngày | 30/30 row tái lập, 0 id mismatch |
| 1 | Prompt v2 + validator + test | prompt mới, flags | 1–2 ngày | `placeholder=0`, `anchor≥0.90`, `asks≥0.95` |
| 2 | Answerer + metric mới | `bench_answer.py`, metrics | 2–3 ngày | chạy 120 row, consequence có protocol |
| 3 | Blueprint non-oracle cho container/sibling/absence | condition B3 | 2–4 ngày | human pass ≥ 0.70 ở 3 type khó |
| 4 | Model matrix 30 → 120 | bảng model × condition | 2–3 ngày | ≥ 3 model × 2 condition đủ row |
| 5 | Human eval | CSV + kappa | 3–5 ngày | κ ≥ 0.60; pass ≥ 0.70 hoặc ghi rõ giới hạn |
| 6 | Report + freeze release | report, dataset card | 2 ngày | tái lập từ manifest |

Tổng: khoảng **2–3 tuần** nếu làm tuần tự; có thể rút ngắn nếu chỉ chạy 30 row.

---

## 11. Task breakdown theo file

| File | Việc cần làm | Test |
| --- | --- | --- |
| `src/mind2web_vqg/treevqg/bench_eval.py` | prompt v2, anchor block, bỏ bad example | `tests/test_bench_eval.py` |
| `src/mind2web_vqg/treevqg/bench_eval.py` | `validate_question`, `placeholder_rate`, `anchor_mention`, `self_contained`, `descriptor_leak` | test từng metric |
| `src/mind2web_vqg/treevqg/bench_answer.py` | module answerer mới, chạy text-only/with-image | `tests/test_bench_answer.py` |
| `src/mind2web_vqg/treevqg/bench_eval.py` | merge `answer_match` từ file answer | test join theo `id` |
| `src/mind2web_vqg/treevqg/visualize.py` | hiển thị metric mới + validator flags | `tests/test_visualize.py` |
| `src/mind2web_vqg/models/api.py` | kiểm tra `max_tokens`; không đổi interface | test fake API |
| `docs/treevqg/benchmark-only-plan.md` | tài liệu này | — |
| `docs/treevqg/start-here.md` | cập nhật scope + link | — |

Không cần sửa `metrics.py`, `treevqg/evaluate.py` hay `src/evaluate.py` cho bench.

---

## 12. Rủi ro và cách giảm

| Rủi ro | Hậu quả | Giảm |
| --- | --- | --- |
| Gold container/absence sai | metric vô nghĩa | audit 10 row nghi ngờ; loại row xấu |
| Prompt overfit 30 row | kết luận sai | freeze, chạy 120; báo CI |
| Ảnh annotated lọt vào eval | leak | tách `raw/` và `annotated/` |
| Blueprint dùng gold referents | leak | chỉ B4 oracle; B3 dùng tree |
| Answerer yếu | `answer_match` thấp giả tạo | dùng 2 answerer + human spot-check |
| Consequence cần t+1 | answerer không trả lời được | protocol riêng |
| API đổi version | không tái lập | ghi version/ngày/cost |
| Mẫu nhỏ | CI rộng | bootstrap CI; không overclaim |
| So sánh khác condition | kết luận sai | cùng prompt/input; báo condition |

---

## 13. Definition of done

- [ ] Snapshot benchmark được freeze, có `sha256` + manifest.
- [ ] Gold container/absence nghi ngờ đã audit.
- [ ] Prompt v2 + validator được lưu, có test.
- [ ] Ảnh raw và annotated tách riêng.
- [ ] Answerer chạy được, kể cả protocol `consequence`.
- [ ] ≥ 3 model × 2 condition, đủ predictions/metrics.
- [ ] Có `answer_match`, `human_pass`, `placeholder_rate`, `anchor_mention`.
- [ ] Human eval 2 annotator + κ.
- [ ] Report có bảng theo type, error analysis, CI.
- [ ] Không có claim nào dựa trên training/method.
- [ ] Tất cả artifact tái lập được từ `config.json` + `prompt.txt`.

---

## Phụ lục A — Plan JSON cho validator (không đưa gold answer)

```json
{
  "type": "container_membership",
  "anchor": {
    "role": "text field",
    "label": "Enter your pick-up location or zip code"
  },
  "task": "Find cars ...",
  "required": ["which section", "anchor label/role"],
  "forbidden": ["container title", "marked", "*"]
}
```

Plan này chỉ dùng để kiểm tra output. Không đưa `forbidden` chứa đáp án vào prompt generator.

## Phụ lục B — Lệnh chạy gợi ý

```bash
# 1) xem prompt trước
uv run --no-sync python -m mind2web_vqg.treevqg.bench_eval \
  --split test_task --types container_membership --per-type 1 --dry-run

# 2) chạy generator
uv run --no-sync python -m mind2web_vqg.treevqg.bench_eval \
  --split test_task --per-type 20 --with-image \
  --model vlm/Qwen/Qwen2.5-VL-7B-Instruct

# 3) answerer (sau khi có module)
uv run --no-sync python -m mind2web_vqg.treevqg.bench_answer \
  --split test_task --model api/gpt-4o-mini --with-image

# 4) visualize
uv run --no-sync python -m mind2web_vqg.treevqg.visualize \
  --examples data/processed/bench/v1/test_task/examples.jsonl \
  --predictions outputs/bench_eval/test_task/vlm_Qwen_Qwen2.5-VL-7B-Instruct/predictions.jsonl \
  --out-dir outputs/bench_eval_demo --per-type 5

# 5) test
uv run --no-sync pytest -q
```

## Phụ lục C — Việc nên làm ngay

Nếu chỉ chọn một việc:

1. **Bỏ câu “Bad (forbidden)”** khỏi `_RULES`.
2. **Bỏ `(marked *)`** khỏi `TYPE_PROMPTS`.
3. **Thêm anchor block** vào `build_prompt`.
4. **Thêm validator** cho `*`/`marked`/thiếu anchor.

Đây là thay đổi nhỏ nhưng sửa đúng nguyên nhân của 5/5 câu `container_membership` hiện tại.
