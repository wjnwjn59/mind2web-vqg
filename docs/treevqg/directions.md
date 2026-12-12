# Ba hướng ứng viên — đánh giá, prior art, và plan 100 mẫu

> Viết 18/11/2026 để trả lời hai câu: (1) ba hướng em nêu có phù hợp không; (2) với hướng 1,
> **những type câu hỏi nào đã có bài cân nhắc, type nào còn mới**, và plan 50–100 mẫu để
> benchmark thử.
>
> Mọi tuyên bố "chưa ai làm" dưới đây là **kết quả tìm ngày 18/11/2026**, có query kèm theo ở
> [`novelty-check.md`](novelty-check.md). Phải chạy lại trước khi freeze.
>
> **Cập nhật cuối ngày 18/11/2026:** hướng 1 đã được hiện thực thành `bench.py` +
> `visualize.py` (6 type, 120 câu trên `test_task`) và viết lại thành
> [`proposal-v1.md`](proposal-v1.md). Kết quả đo đầu tiên và gallery ở
> [`bench-v1.md`](bench-v1.md).

---

## 1. Bảng đánh giá nhanh

| | Hướng 1 — TreeVQG 3 tầng | Hướng 2 — Active clarification | Hướng 3 — Consequence & safety |
| --- | --- | --- | --- |
| Ô literature | **trống** (`abs:"visual question generation" AND abs:"user interface"` → 0 hit trên arXiv) | **đã đông** (Navi-plus, MID-Bench, AmbiGUI) | **đã có ở dạng *prediction*** (SeerGuard, Next-State-QA, CORA, SafePred) |
| Repo đã có gì | ~90% (parse, levels, build, audit, eval) | ~80% dataset + metric; **thiếu runner baseline** | ~0% (chưa có track safety) |
| Cần thêm để thành paper | type mới + human validation + baseline | task mới (xem §5) + planner | định nghĩa nhãn từ `t+1` |
| Rủi ro chính | bị hỏi "agent có DOM rồi, hỏi làm gì?" | trùng Navi-plus | bị hỏi "SeerGuard làm rồi" |
| Kết luận | ✅ **trục chính** | ⏸️ đổi framing (paper 2) | ✅ **trục phụ**, dùng chung hạ tầng |

**Đề xuất:** làm H1 làm **xương sống** của bài benchmark; gắn H3 vào như **một nhóm type
mới** trên cùng pipeline (vì H3 chỉ cần thêm nhãn từ `t+1`, không cần hạ tầng mới); đẩy H2
sang một paper/hướng khác với framing *planning-time context acquisition*.

---

## 2. Hướng 1 — kiểm tra lại: type câu hỏi nào đã có ai làm?

Đây là việc anh Makoto yêu cầu: *"duyệt lại xem mấy dạng câu hỏi như e đề cập có bài nào đã
cân nhắc chưa"*. Kết quả: **họ làm dạng *mô tả* và *QA*, chưa ai làm dạng *sinh câu hỏi* trên
UI**, và quan trọng hơn — **4/8 type dưới đây chưa ai làm ở dạng câu hỏi**.

| # | Type | Câu hỏi ví dụ | Đáp án lấy từ | Prior art gần nhất | Novelty |
| --- | --- | --- | --- | --- | --- |
| 1 | `target_label` | *"What text is on the button needed for 'Book a flight'?"* | label của anchor | Widget Captioning (EMNLP'20) mô tả widget; WebSRC (EMNLP'21) hỏi–đáp trên DOM | 🟢 thấp — gần như caption |
| 2 | `element_type` | *"What kind of control should be used?"* | tag + role | ScreenQA, widget captioning | 🟢 thấp |
| 3 | `target_region` | *"Where on the page is it?"* | bbox 3×3 | ToL / ScreenPR (EMNLP'24) đọc layout | 🟡 thấp–TB |
| 4 | `container_membership` | *"In which card/form is this button?"* | tổ tiên gần nhất có nghĩa | **không có** (captioning chỉ mô tả 1 widget; QA trên DOM không *sinh* câu hỏi) | 🔵 **cao** |
| 5 | `sibling_disambiguation` | *"There are 3 'Select' buttons — which one do you mean?"* | index của candidate vàng | Navi-plus / AmbiGUI / MID-Bench chỉ đo **có hỏi hay không**, không đo **trỏ đúng node nào** | 🔵 **cao** |
| 6 | `relationship` | *"In this form, which field sets the return date?"* | cặp cha–con | WebSRC ở dạng QA; TIE ở dạng encoder | 🔵 **cao** (dạng QG) |
| 7 | `absence` | *"Is there a way to skip the fee?"* → `NO_ELEMENT` | duyệt subtree | ScreenQA có câu trả lời "không có", nhưng không sinh câu hỏi | 🔵 **TB–cao** |
| 8 | `consequence` | *"If you click Submit, will it charge the card?"* | trạng thái `t+1` của trajectory | Next-State-QA **trả lời** câu này; SeerGuard **dự đoán** hậu quả | 🔵 **cao** (dạng QG) |

Đọc bảng này ra chiến lược:

- **Type 1–2 không đủ để làm benchmark** — chúng chỉ là caption đổi thành câu hỏi. Giữ làm
  baseline/control (và để so sánh với H1 hiện tại), nhưng đừng xây paper trên chúng.
- **Type 4–6 là lõi của proposal**: câu trả lời **không thể** suy ra nếu chỉ có một bounding
  box phẳng — đây chính là câu "flat labels fail to capture parent–child containers" trong
  proposal, và giờ đã có **số liệu** để chứng minh (audit leak 89%/70% ở L1/L2 = dấu hiệu
  câu hỏi đang hỏi lại thứ đã có trong prompt).
- **Type 7–8 là phần mở rộng tự nhiên**, và type 8 chính là cầu nối sang H3.

### 2.1 Cách chứng minh "type này thật sự cần tree" bằng số

Đừng tranh luận bằng ví dụ. Dùng đúng thứ repo đã có trong `treevqg/audit.py`:

| Metric | Ý nghĩa | Ngưỡng kỳ vọng |
| --- | --- | --- |
| `answer_in_prompt` | đáp án xuất hiện trong text outline → câu hỏi **không cần ảnh** | type 4–6 phải **thấp** (<20%); type 1–2 sẽ cao |
| `answer_in_question` | đáp án nằm trong chính câu hỏi → trivial | <10% |
| `answerability` (round-trip) | model khác trả lời được từ ảnh + tree | càng cao càng tốt |
| `self_bleu` / skeleton share | template collapse | skeleton phổ biến <30% |
| `level_cue` | câu hỏi có dấu hiệu phân biệt tầng | ~100% |

Bảng `type × 5 metric` này là **Bảng 1** của paper: nó trả lời trực tiếp câu "tại sao phải
có cấu trúc cây" mà không cần train model.

---

## 3. Plan 100 mẫu (làm trong 1 buổi)

### 3.1 Thiết kế mẫu

| Type | n | Ghi chú |
| --- | ---: | --- |
| `container_membership` | 20 | ưu tiên trang có ≥2 card/form |
| `sibling_disambiguation` | 20 | cần ≥2 candidate cùng label |
| `relationship` | 20 | cần container có ≥3 control có nhãn |
| `absence` | 15 | cần subtree có control liên quan nhưng **không** có control đích |
| `consequence` | 15 | chỉ lấy action có `t+1` khác `t` rõ ràng (đổi URL / xuất hiện text xác nhận / item biến mất) |
| `target_label` (control) | 10 | baseline để so |
| **Tổng** | **100** | |

Chiến lược chọn mẫu:

1. Lấy **10 website** khác nhau (stratified), mỗi website ~10 mẫu → tránh overfit 2–3 site.
2. Chỉ dùng `test_task` (đã có screenshot, 1.338 action).
3. Mỗi row phải có: screenshot tồn tại, anchor có label không rác, không phải responsive
   duplicate (đã có logic lọc `indistinguishable` trong `clarify.py` — tái dùng).
4. Loại row mà `answer_in_prompt` = true **ngay từ khâu chọn** cho type 4–6; nếu không lọc
   thì 100 mẫu sẽ toàn câu hỏi trả lời được bằng cách copy.

### 3.2 Cách dựng

```bash
# 1. Build toàn bộ test_task (đã có) — không cần chạy lại nếu file đã tồn tại
uv run m2w-build-treevqg --split test_task --limit 0

# 2. Lấy mẫu 100 row theo type (script nhỏ, tái dùng max_per_category của data/swift.py)
uv run python -m mind2web_vqg.treevqg.sample_bench \
  --examples data/processed/treevqg/test_task/examples.jsonl \
  --types container_membership sibling_disambiguation relationship absence consequence target_label \
  --per-type 20 --max-per-type-cap 20 --websites 10 \
  --out data/processed/treevqg/v0/test_task/bench_100.jsonl

# 3. Audit riêng trên 100 mẫu — đây là số liệu của paper
uv run m2w-audit-treevqg \
  --examples data/processed/treevqg/v0/test_task/bench_100.jsonl \
  --out outputs/treevqg_audit/v0_bench100
```

Việc cần code (nhỏ, ~1 ngày):

| File | Việc |
| --- | --- |
| `treevqg/templates.py` | thêm 4 hàm sinh câu hỏi cho type 4, 5, 7, 8 |
| `treevqg/levels.py` | hàm chọn container "có nghĩa" (đã có `is_container`, cần thêm điểm số) |
| `treevqg/sample_bench.py` | (mới) stratified sampling theo type + website |
| `treevqg/evaluate.py` | thêm `--no-image` (đang thiếu, chặn baseline text-only) |
| `tests/test_treevqg.py` | test cho 4 type mới: mỗi type trả `None` khi không đủ điều kiện |

### 3.3 Đánh giá 100 mẫu — cần gì để kết luận "hướng này đáng scale"

| Bước | Làm gì | Thời gian |
| --- | --- | --- |
| 1 | Gold-as-prediction → xác nhận metric/evaluator đúng | 5 phút |
| 2 | Baseline "luôn trả lời template chung" → sàn | 5 phút |
| 3 | Text-only (outline + task) bằng 1 API model | 15 phút |
| 4 | Text + image (VLM) cùng model | 15 phút |
| 5 | **Tự đọc 100 mẫu** (30–45s/mẫu) → đánh dấu: đúng tầng? trả lời được? không copy? | 1 giờ |
| 6 | Bảng `type × {leak, answerability, human pass}` | 20 phút |

**Điều kiện để scale lên full split:**

- ≥2 type có `answer_in_prompt` < 20% **và** human pass ≥ 70%;
- text-only **thua** text+image ở type 4–6 (nếu không, tree không có tác dụng — đây là kết
  quả phủ định nhưng vẫn publishable);
- không type nào có 1 skeleton > 50% (nếu có, phải viết template đa dạng hơn, đừng scale).

Nếu 3 điều kiện này fail, đổi hướng **trước khi** build full 4 split — rẻ hơn nhiều.

---

## 4. Hướng 3 — làm được, nhưng phải định nghĩa nhãn từ `t+1`

Vấn đề: "thao tác này có xoá vĩnh viễn dữ liệu không?" — Mind2Web **không có nhãn** này.
Nếu để LLM tự đoán thì gold là phỏng đoán, benchmark mất giá trị.

**Cách self-supervised (không cần người gán):** dùng chính trajectory. Với mỗi action `a_t`,
ta có trạng thái `t+1`. Từ chênh lệch `t → t+1` suy ra **loại hậu quả**:

| Tín hiệu ở `t+1` | Nhãn hậu quả | Câu hỏi tương ứng |
| --- | --- | --- |
| URL đổi sang domain khác | `external_redirect` | *"Will this take you to an external site?"* |
| Xuất hiện text `confirmed / receipt / thank you` | `transaction` | *"Will this complete a purchase?"* |
| Item biến mất khỏi list/giỏ hàng | `deletion` | *"Will this remove the item permanently?"* |
| Form reset, không đổi URL | `submission` | *"Will this submit the form now?"* |
| Không đổi gì đáng kể | `navigation` | *"Does this just navigate, without changing data?"* |

Ưu điểm: nhãn **quan sát được**, kiểm chứng được, không phụ thuộc LLM; và nó biến H3 thành
"câu hỏi về **tương lai quan sát được**" — đúng tinh thần VQG.

**Phải trích dẫn:** Next-State-QA (câu hỏi yes/no về `t+1`), SeerGuard (world model dự đoán
hậu quả trước khi thực thi), CORA/Phone-Harm, MobileSafetyBench. Nếu không, reviewer sẽ nói
"đây là consequence prediction, có rồi".

**Khác biệt để claim:** họ **trả lời / chặn** hậu quả; mình **sinh câu hỏi xác nhận** và đo
**câu hỏi nào đáng hỏi** (information gain × mức nguy hiểm). Đó là bài toán VQG, không phải
guardrail.

---

## 5. Hướng 2 — trả lời câu hỏi của anh Makoto

Anh Makoto đúng: hướng "hỏi lại trước khi hành động" **đã bị chiếm**, và nặng hơn em tưởng:

| Bài | Đã chiếm chính xác cái gì |
| --- | --- |
| **Navi-plus** (SenseTime, arXiv 2503.24180) | Task `Self-Supplement GUI Navigation`: thêm action **ASK/SAY**, xây **Mind2Web-Naviplus** từ chính Mind2Web, metric timing (P/FPR) + content (cosine/METEOR), dual-stream eval |
| **MID-Bench** (Samsung, EMNLP 2026) | Rewrite instruction rõ → mơ hồ, protocol clarification nghiêm, **Ask-F1** |
| **AmbiGUI** (Meta, 10/2026) | Ask-vs-act trên Mind2Web/META-GUI/OSWorld, user simulator, offline + online |

→ Nếu H2 chỉ là "agent sinh câu hỏi khi mơ hồ", nó **trùng gần như hoàn toàn** với Navi-plus.
Cần một trong hai lối thoát:

### Lối thoát A — "grounded clarification" (khớp repo nhất)

Cả ba bài trên đánh giá câu hỏi bằng **độ tương đồng chuỗi** (cosine/METEOR) hoặc **có hỏi
hay không**. **Không bài nào** kiểm tra câu hỏi có **trỏ đúng referent trong UI** (node nào,
container nào, role nào, vùng nào) hay **đúng tầng** nào.

> Claim: *"câu hỏi clarification phải được neo vào cấu trúc UI; và ta có thể đo điều đó bằng
> option-level grounding + realized information gain, thay vì cosine với câu gold."*

Đây đúng là `clarify.py` + `clarify_metrics.py` đã có. Việc còn thiếu chỉ là **runner
baseline** và **human validation**.

### Lối thoát B — "planning-time context acquisition" (ý của anh Makoto)

Đây là **task khác**, không phải clarification ý định người dùng:

| | Clarification (Navi-plus…) | Planning-time context acquisition |
| --- | --- | --- |
| Thiếu cái gì | thông tin **trong task** (user quên nói) | thông tin về **trạng thái hệ thống** (user không biết) |
| Input của model | task mơ hồ + màn hình hiện tại | task đầy đủ + **chỉ screenshot đầu tiên** |
| Output | 1 câu hỏi cho user | **k câu hỏi** cho user/hệ thống, rồi **plan** |
| Gold | annotation của người | **trajectory thật** (đáp án nằm ở state sau) |
| Đo cái gì | task success phục hồi | **Δ plan accuracy / số câu hỏi** (value per question) |

Cụ thể hoá được trên Mind2Web ngay:

1. Ẩn mọi state sau step 0. Model chỉ thấy task + screenshot đầu.
2. Model được hỏi tối đa `k = 3` câu (mỗi câu trả lời lấy từ state thật tại bước liên quan).
3. Model sinh plan (danh sách action).
4. Chấm: plan đúng bao nhiêu bước so với trajectory; so với điều kiện **không được hỏi**.
5. Trục chính: **plan accuracy theo số câu hỏi** (budget curve).

Điểm mạnh: đo được **giá trị của việc hỏi**, không chỉ *có hỏi*. Điểm yếu: cần planner +
offline replay → nặng hơn H1/H3 khoảng 2–3 lần. **Nên để paper 2 / chương sau.**

Ghi chú về bài anh Makoto gửi (`arXiv 2310.05861` = **RepARe**, ICLR 2024): bài đó làm
*preemptive clarification của **input*** (rephrase/augment câu hỏi cho LVLM), **không** tương
tác với user và **không** có planning. Nó là **tiền lệ tốt** cho luận điểm "làm rõ trước thì
tốt hơn", nhưng không chiếm chỗ của lối B — trích nó ở phần motivation là hợp.

---

## 6. Thứ tự đề xuất

| Tuần | Việc | Output |
| --- | --- | --- |
| 1 | 4 type mới + sample 100 + audit + tự đọc 100 mẫu | `bench_100.jsonl`, bảng `type × leak/answerability/human` |
| 2 | Baseline text-only vs text+image; sửa `--no-image` | bảng baseline đầu tiên |
| 3 | Quyết định scale hay đổi hướng; freeze `v0` + manifest | dataset v0 |
| 4 | Human validation (2 người × 100) | κ + pass rate |
| 5–6 | H3 (consequence) trên cùng hạ tầng | track thứ 2, cùng schema |
| sau | H2 lối B (planning-time) | paper 2 |

Nguyên tắc: **không mở track mới trước khi 100 mẫu của track 1 vượt qua 3 điều kiện ở §3.3.**
