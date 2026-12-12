# TreeVQG — literature map, gaps, and the recommended direction

Tài liệu này trả lời ba câu:

1. **TreeVQG đứng ở đâu** trong literature VQG / UI understanding / GUI agents?
2. **Formulation hiện tại có lỗ hổng gì** (đo được, không phải cảm tính)?
3. **Hướng nào tối ưu nhất** để vừa làm được trong scope thesis, vừa có novelty?

Số liệu trong §3 lấy từ split `test_task` (252 task, 2,094 action, 1,338 ảnh) sau khi
chạy pipeline trong repo; file gốc ở `outputs/treevqg_audit/test_task/audit.json`.

---

## 1. Literature map

### 1.1 Constrained / controllable VQG

| Paper | Ý tưởng chính | Cho TreeVQG mượn gì | Thiếu gì |
| --- | --- | --- | --- |
| **Krishna et al., Information Maximizing VQG**, CVPR 2019 ([arXiv](https://arxiv.org/abs/1903.11207)) | Học sinh câu hỏi sao cho câu trả lời **giảm bất định** về ảnh; tối đa hoá mutual information `I(image; question, answer)`. | Định nghĩa "câu hỏi tốt" = có **information gain**, không phải khớp reference. | Ảnh tự nhiên, nhãn phẳng; không có cấu trúc UI. |
| **Uppal et al., C3VQG**, ACM MM Asia 2021 ([arXiv](https://arxiv.org/abs/2005.07771)) | Ràng buộc câu hỏi theo **category**; cyclic VAE + center loss để giữ category nhất quán. | Ý tưởng **level center loss**: mỗi tầng có cụm biểu diễn riêng. | Category là nhãn phẳng (màu, đếm, vật), không phải quan hệ cha–con. |
| **Mi et al., ConVQG**, AAAI 2024 ([arXiv](https://arxiv.org/abs/2402.12846)) | Dual contrastive: câu hỏi multimodal phải gần reference và **xa** câu hỏi chỉ từ text / chỉ từ ảnh. | Công thức contrastive trong proposal; cách chứng minh câu hỏi **thực sự cần ảnh**. | Không có điều kiện cấu trúc; không có khái niệm container/workflow. |
| **DiagramQG**, EMNLP 2025 ([arXiv](https://arxiv.org/abs/2411.17771)) | Câu hỏi tập trung vào **concept + multi-scale patch** của diagram. | Bằng chứng rằng ràng buộc vùng/mức (multi-scale) tạo câu hỏi khác biệt. | Diagram là ảnh phẳng, không có DOM/A11y tree, không có action trajectory. |

**Kết luận nhóm 1:** đã có "answer-aware", "category-aware", "region/multi-scale-aware",
nhưng **chưa có "tree-aware"** — nơi ràng buộc là quan hệ cha–con nhiều tầng. Đây là gap
thật, và proposal đang đứng đúng chỗ.

### 1.2 UI structural understanding & captioning

| Paper | Ý tưởng chính | Liên quan đến tầng nào |
| --- | --- | --- |
| **Li et al., Widget Captioning**, EMNLP 2020 ([PDF](https://aclanthology.org/2020.emnlp-main.443.pdf)) | Sinh mô tả cho **một widget** từ ảnh + view hierarchy. | Gần nhất với **L1**. Nhưng là caption, không phải câu hỏi; không có "người hỏi". |
| **Wang et al., Screen2Words**, MobileHCI 2021 ([arXiv](https://arxiv.org/abs/2108.03353)) | Tóm tắt **cả màn hình** từ ảnh + view hierarchy. | Gần với **L3** nhưng là summary, không phải kiểm tra tiến trình/an toàn. |
| **Chen et al., WebSRC**, EMNLP 2021 ([arXiv](https://arxiv.org/abs/2101.09465)) | 400K câu hỏi–đáp án trên web, cần đọc **cấu trúc DOM**. | Bằng chứng: topology DOM giúp trả lời câu hỏi cần ngữ cảnh. Nhưng là **QA**, không phải **QG**. |
| **Zhao et al., TIE**, NAACL 2022 ([PDF](https://aclanthology.org/2022.naacl-main.132.pdf)) | Graph Attention trên **logical + spatial structure** của DOM. | Kiến trúc encoder để học cấu trúc; có thể tái dùng cho structural encoder. |
| **Hsiao et al., ScreenQA**, NAACL 2025 ([PDF](https://aclanthology.org/2025.naacl-long.477.pdf)) | QA trên UI chỉ từ **pixel**, bỏ DOM. | Đối trọng: chứng minh pixel đủ cho nhiều câu hỏi, nên TreeVQG phải chứng minh **khi nào cần tree**. |

**Kết luận nhóm 2:** captioning/QA đã dùng hierarchy, nhưng **chưa ai dùng hierarchy để
*sinh câu hỏi***. Khoảng trống nằm ở giao điểm QG × UI structure.

### 1.3 GUI agents, ambiguity, clarification

| Paper | Ý tưởng chính | Liên quan |
| --- | --- | --- |
| **Cho et al., Why Act Without Asking?**, EMNLP 2026 ([ACL](https://aclanthology.org/2026.emnlp-main.1236/)) | Đặt tên failure **Act-without-Asking**: agent chỉ hỏi lại **0.1%** số bước. Đề xuất MID-Bench + user simulator + scoring "vừa hỏi đúng vừa làm đúng". | Động lực mạnh nhất cho TreeVQG. Chứng minh hỏi đúng giúp tăng success dưới ambiguity. |
| **HiL-Bench**, 2026 ([arXiv](https://arxiv.org/html/2604.09408v1)) | Đo **selective escalation**: khi nào nên hỏi. Metric **Ask-F1** = harmonic mean của question precision và blocker recall. | Chuẩn để tránh "hỏi bừa": câu hỏi phải nhắm đúng chỗ thiếu thông tin, không spam. |
| **AmbiBench / MID-Bench / Mobile Instruction Disambiguation** | Các benchmark tạo ambiguity bằng cách viết lại instruction rõ thành mơ hồ. | Protocol để tạo **Intent track** từ Mind2Web. |
| **Rao & Daumé III**, ACL 2018 ([ACL](https://aclanthology.org/P18-1255/)) | Xếp hạng câu hỏi làm rõ bằng **Expected Value of Perfect Information (EVPI)**. | Công thức utility để chấm câu hỏi, thay cho BLEU. |

**Kết luận nhóm 3:** cộng đồng đã nhận ra agent không hỏi, và đã có metric cho *khi nào
hỏi*. Nhưng **câu hỏi trong các benchmark đó không được ràng buộc bởi cấu trúc UI**; chúng
thường là câu hỏi tự do. Đây là chỗ TreeVQG có thể đóng góp: **hỏi đúng tầng, đúng
container, đúng referent**.

### 1.4 Benchmarks / datasets để so sánh

| Dataset | Quy mô | Dùng làm gì |
| --- | --- | --- |
| **Mind2Web** (Deng et al., NeurIPS 2023, [arXiv](https://arxiv.org/abs/2306.06070)) | 2,350 task, 137 website, 31 domain; HTML + action trajectory | Nguồn chính: task, action, candidate, DOM. |
| **Multimodal-Mind2Web** | ~1,338 ảnh cho `test_task` (64% số action của split) | Ảnh full-page cho grounding. **Coverage không đủ 100%** — phải báo cáo. |
| **Rico** (Deka et al., UIST 2017, [ACM](https://dl.acm.org/doi/10.1145/3126594.3126651)) | 66K màn hình, 3M element, view hierarchy có bounds | Mở rộng cross-platform (mobile) và bù bbox. |
| **Mind2Web 2** (NeurIPS 2025 D&B, [arXiv](https://arxiv.org/abs/2506.21506)) | 130 task dài hạn, agentic search | Không dùng cho QG, nhưng là xu hướng evaluation. |
| **QGEval** (Fu et al., EMNLP 2024, [ACL](https://aclanthology.org/2024.emnlp-main.658/)) | 7 chiều human eval cho QG | Chuẩn human evaluation: fluency, clarity, conciseness, relevance, consistency, answerability, answer consistency. |

---

## 2. Formulation hiện tại: ba lỗ hổng đo được

Pipeline MVP sinh câu hỏi bằng luật, dùng `S = (I, T, H)` và 3 tầng. Đây là bước chạy
được, nhưng khi audit thì lộ ra ba vấn đề **không phải lỗi code, mà là lỗi formulation**.

### 2.1 Answer leakage: người sinh câu hỏi đã biết đáp án

`input` chứa **text outline của tree**, gồm cả label của anchor. Vì vậy với L1/L2, đáp án
nằm sẵn trong prompt:

| Level | answer xuất hiện trong `input` | answer nằm trong chính câu hỏi |
| --- | ---: | ---: |
| L1 | **89%** | 18% |
| L2 | **70%** | 66% |
| L3 | 0% (đáp án là số bước) | 2% |

Hệ quả: mô hình có thể "sinh câu hỏi" bằng cách copy label từ outline, không cần nhìn ảnh.
Câu hỏi sinh ra **không có information gain** — người hỏi đã biết câu trả lời. Đây là nghịch
lý của VQG: nếu `P(Q | I, T, H, L)` mà `T` đã chứa đáp án, thì bài toán trở thành
**paraphrase template**, không phải hỏi để hiểu.

### 2.2 L1/L2 hỏi về thứ agent đã đọc được từ DOM

Với GUI agent, agent có cả screenshot **và** DOM. Hỏi "Nút này có chữ gì?" là hỏi thông tin
agent đã có. Câu hỏi chỉ có nghĩa khi:

- thông tin **không có trong DOM** (ý định người dùng, preference, xác nhận hậu quả), hoặc
- thông tin có nhưng **không chắc** (hai nút giống nhau, hai container giống nhau).

Hiện tại L3 là tầng duy nhất hỏi thứ ngoài ảnh, nhưng nó lại hỏi **số bước đã làm** —
đếm từ `action_history`, 100% đáp án từ trajectory, **không cần nhìn màn hình**:

| Level | answer source | nhận xét |
| --- | --- | --- |
| L1 | screenshot 100% | đáp án có trong tree outline |
| L2 | screenshot 100% | đáp án có trong tree outline |
| L3 | **trajectory 100%** | không phải visual question |

### 2.3 Template collapse + metric thưởng copy

- L1: 45 skeleton cho 1,337 câu; **89%** bắt đầu bằng `"what text is shown"`.
- L2: 110 skeleton; **66%** câu có đáp án nằm ngay trong câu hỏi.
- L3: **8 skeleton**, một skeleton chiếm **98%**.

Nếu chấm bằng BLEU/ROUGE-L so với reference template, mô hình học thuộc template sẽ thắng.
Đây là lý do QGEval (EMNLP 2024) kết luận metric tự động truyền thống **không tương quan
tốt với con người** ở các chiều answerability/answer consistency.

### 2.4 Các lỗi dữ liệu nhỏ nhưng cần biết

- **Bbox:** nối `backend_node_id` giữa `cleaned_html` và `pos/neg_candidates` đã nâng
  target match từ ~46% lên **86–90%** và bbox anchor lên **60%** — không cần Playwright.
  Nhưng pipeline hiện **không sinh câu hỏi region nào** (`region_question_count = 0`) vì
  template L1 luôn ưu tiên label; region chỉ là fallback.
- **Ảnh:** 1,338 ảnh cho 2,094 action (64%); 1 row screenshot `None` (đã skip).
- **Pruning:** L3 giữ trung bình 1,293 node dù `--max-tree-nodes 800`, vì anchor = root
  kéo theo toàn bộ subtree. Cần cap riêng cho L3.
- **History leakage (đã sửa):** bản đầu tiên lưu **toàn bộ** `action_reprs` vào
  `action_history`, tức là prompt chứa cả các bước **tương lai**, và L3 luôn trả lời bằng
  tổng số bước của task (ví dụ 14) cho mọi action. Bây giờ `from_row` cắt theo
  `target_action_index` (0-based), nên history chỉ còn các bước đã xong và L3 trả lời
  0..n-1. Đây là ví dụ điển hình của lỗi *leakage do pipeline*, không phải do model.
- **Depth bands:** paper dùng A11y depth 8–12 / 4–8; DOM đã prune của Mind2Web có depth
  khác, nên `resolve_bands` phải rescale. Đây là hack hợp lý nhưng phải khai báo rõ.
- **Kích thước file:** 3,755 row → **675 MB** `examples.jsonl`, vì mỗi row lưu lại toàn bộ
  tree (600–1,300 node) và 3 tầng của cùng một action lặp tree 3 lần. Khi freeze dataset
  nên tách `trees.jsonl` (1 tree/action) và để row chỉ giữ `tree_id` + `anchor`.

---

## 3. Hướng tối ưu: TreeVQG-Clarify (tree-conditioned clarification)

### 3.1 Ý tưởng một câu

Giữ nguyên 3 tầng, nhưng đổi **mục đích** của câu hỏi:

> Không hỏi "màn hình này có gì?" (agent đã biết), mà hỏi **"ý định của người dùng là gì?"**
> — và dùng tree để câu hỏi **không nhập nhằng**.

Tree không còn là "nguồn đáp án"; tree là **không gian tham chiếu** để tạo câu hỏi phân
biệt được các ứng viên. Đây là điểm khác biệt với proposal hiện tại và với mọi VQG trước.

### 3.2 Cách sinh dữ liệu (3 tầng, 3 kiểu nhập nhằng)

Với mỗi action trong Mind2Web, lấy target + candidate set từ `pos_candidates` /
`neg_candidates` và tree:

1. **L1 — Element ambiguity.** Nếu target có ≥2 node cùng `role + label` (ví dụ hai nút
   `"Add to cart"`), câu hỏi: *"Bạn muốn thêm sản phẩm nào — sản phẩm ở thẻ thứ nhất hay
   thẻ thứ hai?"* Đáp án: chỉ số/label của target. **Information gain = log₂ N**, đo được.
2. **L2 — Container ambiguity.** Nếu các node trùng label nằm trong các container khác
   nhau, câu hỏi: *"Trong mục 'Recommended' hay 'Recently viewed', sản phẩm bạn muốn thêm
   là mục nào?"* Đáp án: container của target. Đây là câu hỏi **bắt buộc phải có tree** —
   ảnh có thể không phân biệt được hai container giống hệt nhau.
3. **L3 — Workflow / safety.** Nếu thao tác có hậu quả không hồi phục (`DELETE`, `PAY`,
   `TYPE` số tiền/ngày), câu hỏi xác nhận: *"Bạn sắp huỷ đơn #1234; xác nhận không?"* Đáp
   án: yes/no + lý do, lấy từ `operation.value` + `action_history`.

**Negative samples rất quan trọng:** nếu target không nhập nhằng và thao tác an toàn, nhãn
là **"không hỏi"**. Điều này dạy agent *selective asking*, đúng với Ask-F1 của HiL-Bench và
tránh failure "hỏi mọi bước".

### 3.3 Metric (thay BLEU)

| Nhóm | Metric | Cách đo |
| --- | --- | --- |
| Grounding | **anchor recoverability** | Cho câu hỏi + tree, mô hình trả về node; so với anchor. |
| Grounding | **answerability** | VLM trả lời câu hỏi trên ảnh; so đáp án (round-trip). |
| Control | **level controllability** | Classifier dự đoán L1/L2/L3 từ câu hỏi; accuracy cao = điều kiện tầng có tác dụng. |
| Utility | **information gain** | `log₂(N_candidates_before / after)`; trung bình theo mẫu. |
| Utility | **EVPI** | Kỳ vọng giảm loss của action distribution sau khi nhận câu trả lời. |
| Utility | **Ask-F1 / success** | User simulator (MID-Bench style): chỉ credit khi hỏi đúng **và** làm đúng. |
| Quality | **QGEval 7 chiều** | Human/LLM judge: fluency, clarity, conciseness, relevance, consistency, answerability, answer consistency. |

### 3.4 Vì sao hướng này tối ưu

- **Novelty rõ:** chưa có ai làm tree-conditioned clarification; gap nằm giữa VQG và
  GUI-agent ambiguity.
- **Đo được utility**, không chỉ similarity: trả lời được câu hỏi "hỏi có giúp agent không?"
  — đúng câu hỏi mà MID-Bench đặt ra.
- **Tận dụng đúng thế mạnh của tree:** container là thứ ảnh khó phân biệt nhưng DOM biết.
  Đây là ablation tự nhiên: bỏ tree → câu hỏi nhập nhằng; có tree → câu hỏi phân biệt được.
- **Vẫn giữ 3 tầng** như proposal, nên không phải làm lại từ đầu; code hiện tại tái dùng
  được `schema`, `parse`, `levels`, `audit`.

### 3.5 Rủi ro và cách giảm

| Rủi ro | Cách giảm |
| --- | --- |
| Nhập nhằng trong Mind2Web ít, không đủ mẫu | Đo trước (xem §4); nếu thiếu, bổ sung Rico / mobile view hierarchy, hoặc tạo ambiguity bằng masking có kiểm soát. |
| User simulator không đáng tin | Dùng protocol chặt: simulator chỉ trả lời đúng câu hỏi, không giải thích; human spot-check 100 mẫu. |
| Câu hỏi do luật sinh vẫn đơn điệu | Dùng LMM paraphrase + contrastive filter (Ngày 4–6 trong plan), giữ reference làm gold. |
| Reviewer nói "chỉ là benchmark" | Đóng gói thành dataset + protocol + baseline + analysis; method (structural encoder) là optional, không phải điều kiện. |

### 3.6 Trạng thái triển khai H2 (v0)

Đã chạy end-to-end trên `test_task`:

- builder: `m2w-build-clarify` -> `data/processed/clarify/<split>/examples.jsonl`;
- audit: `m2w-audit-clarify` -> option coverage, answer-index consistency, referent
  visibility, template/skew warnings;
- evaluator: `m2w-eval-clarify` -> Ask-F1, option recall, answer accuracy, realized
  information gain.

Kết quả `test_task` (1,338 action có screenshot): **856 rows**, 149 positive / 707
negative; L2 = 106, L1 = 18, L3 = 25; mean info gain **1.025 bits**; option coverage
**100%**; audit **0 warning**. Chi tiết schema, lệnh, skip reasons và hạn chế ở
[`clarify.md`](clarify.md).

Điểm khác so với đề xuất ban đầu: L1 role bị thu hẹp còn `button vs link` (các cặp
`dropdown vs list box` là cùng một control); L2 chỉ nhận container có nhãn đọc được
(không nhận URL / số một chữ số); negative là `NO_QUESTION` và được chấm bằng Ask-F1.
L3 hiện là **safety confirmation** nên information gain = 0; nếu muốn L3 có utility đo
được, phải đổi sang câu hỏi về **value** của `TYPE`/`SELECT`.

---

## 4. Đo nhanh trên dữ liệu thật

**Toàn bộ Mind2Web đã tải (2,350 task / 17,153 step):**

| Split | Task | Step | CLICK | TYPE | SELECT | Có value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 1,009 | 7,775 | 6,513 | 936 | 326 | 1,262 |
| test_task | 252 | 2,094 | 1,788 | 227 | 79 | 306 |
| test_website | 177 | 1,373 | 1,126 | 156 | 91 | 247 |
| test_domain | 912 | 5,911 | 4,982 | 796 | 133 | 929 |
| **total** | **2,350** | **17,153** | **14,409** | **2,115** | **629** | **2,744** |

**Corpus test_task (EDA, 252 task / 2,094 step):**

- 1,913 element / step; `<text>` 32.5%, `<div>` 16.0%, `<a>` 15.8%, `<button>` 2.5%.
- Trong pool có thể hỏi: `<a>` 41.1%, `<li>` 12.8%, `<input>` 8.2%, `<option>` 7.8%,
  `<button>` 6.5%.
- Target thực tế lệch mạnh so với tree: `<button>` lift **9.9×**, `<select>` **26.7×**,
  `<input>` 5.4× → dữ liệu sinh theo tree sẽ thiên lệch nếu không sample theo target.
- 94.3% step có bbox trong candidate metadata (EDA cũ chưa join; pipeline hiện tại join
  được nên anchor bbox = **63%**).

**Target & ambiguity (script đo trên 2,094 step):**

| Số đo | Giá trị | Diễn giải |
| --- | ---: | --- |
| target tìm được trong tree | 1,721 / 2,094 (**82%**) | 570 step không có `is_original_target`, 373 target không nằm trong DOM đã prune |
| target có ≥2 node cùng label (sau khi bỏ node lồng nhau) | **575 / 1,721 (33%)** | đủ lớn để làm **L1 ambiguity** |
| trong đó cùng tag/role | **403 / 1,721 (23%)** | nhập nhằng "thật": cùng loại control, cùng chữ |
| phân biệt được bằng container khác nhau | **128 / 1,721 (7.4%)** | vàng cho **L2 clarification**; 22% của nhóm nhập nhằng |
| target không có label | 130 / 1,721 (7.6%) | nên hỏi role/region thay vì label |

Ví dụ thật của L2 (hai container phân biệt được):

- label `"Wicked"` xuất hiện ở container `"Wicked"` và `"Hamilton"`;
- label `"Select Truck"` xuất hiện ở 4 container là các zip code `"90412"`, `"90112"`,
  `"90115"`, `"90426"`.

Đây là bằng chứng định lượng rằng **Intent track khả thi ngay trên Mind2Web**, không cần
tạo ambiguity nhân tạo. Nếu mở rộng sang `train` + 3 test split, số mẫu L2 ước tính
~1,000–1,500, đủ cho một benchmark nhỏ.

**Vấn đề coverage cần khai báo:**

- 1,338 ảnh cho 2,094 action (**64%**); 1 row screenshot `None` (đã skip).
- 3,755 example: L1 1,337 / L2 1,257 / L3 1,161 (L3 hụt 177 vì action đầu chưa có bước
  nào hoàn thành và không có heading để hỏi).
- Target khớp bằng `backend_node_id`: **86–90%** trên các row đã build (so với ~46% nếu chỉ
  so label) — cải thiện nhờ join `backend_node_id`.
- Anchor có bbox: **63%**; region question chỉ **16** (0.4%) vì template L1 luôn ưu tiên
  label — cần tách region thành category riêng.
- L3 giữ trung bình 1,293 node dù `--max-tree-nodes 800` (anchor = root kéo cả subtree).

---

## 5. Việc nên làm tiếp (theo thứ tự)

1. **Chốt formulation**: grounded track vs intent track (2 track, 2 bộ metric).
2. **Sửa leakage**: bỏ/mask label của anchor khỏi `input`; audit lại `answer_in_input`.
3. **Sinh region question như một category riêng** (không phải fallback), dùng bbox đã join.
4. **Đo ambiguity** trên cả 4 split; nếu đủ, dựng prototype L1/L2 clarification.
5. **Thêm metric utility** (information gain, Ask-F1) và một small human study.
6. **LMM synthesis + filter** thay template cho một subset; so sánh chất lượng.
7. Chỉ sau đó mới cân nhắc structural encoder / contrastive / center loss.

---

## 6. Tài liệu tham khảo (BibTeX-ready)

```bibtex
@inproceedings{krishna2019imvqg,
  title={Information Maximizing Visual Question Generation},
  author={Krishna, Ranjay and Bernstein, Michael and Fei-Fei, Li},
  booktitle={CVPR}, year={2019}
}
@inproceedings{deng2023mind2web,
  title={Mind2Web: Towards a Generalist Agent for the Web},
  author={Deng, Xiang and Gu, Yu and Zheng, Boyuan and Chen, Shijie and Stevens, Samuel and Wang, Boshi and Sun, Huan and Su, Yu},
  booktitle={NeurIPS}, year={2023}
}
@inproceedings{deka2017rico,
  title={Rico: A Mobile App Dataset for Building Data-Driven Design Applications},
  author={Deka, Biplab and Huang, Zifeng and Franzen, Chad and Hibschman, Joshua and Afergan, Daniel and Li, Yang and Nichols, Jeffrey and Kumar, Ranjitha},
  booktitle={UIST}, year={2017}
}
@inproceedings{li2020widget,
  title={Widget Captioning: Generating Natural Language Description for Mobile User Interface Elements},
  author={Li, Yang and He, Gang and Zhu, Yelong and Wang, Li and others},
  booktitle={EMNLP}, year={2020}
}
@inproceedings{wang2021screen2words,
  title={Screen2Words: Automatic Mobile UI Summarization with Multimodal Learning},
  author={Wang, Bryan and Li, Gang and Zhou, Xia and Chen, Zhourong and Grossman, Tovi and Li, Yang},
  booktitle={MobileHCI}, year={2021}
}
@inproceedings{chen2021websrc,
  title={WebSRC: A Dataset for Web-Based Structural Reading Comprehension},
  author={Chen, Xingyu and Zhao, Zihan and Chen, Lu and Ji, Jiaao and Zhang, Danyang and Luo, Ao and Xiong, Ying and Yu, Kai},
  booktitle={EMNLP}, year={2021}
}
@inproceedings{mi2024convqg,
  title={ConVQG: Contrastive Visual Question Generation with Multimodal Guidance},
  author={Mi, Li and Montariol, Syrielle and others},
  booktitle={AAAI}, year={2024}
}
@inproceedings{uppal2021c3vqg,
  title={C3VQG: Category Consistent Cyclic Visual Question Generation},
  author={Uppal, Shagun and others},
  booktitle={ACM Multimedia Asia}, year={2021}
}
@inproceedings{fu2024qgeval,
  title={QGEval: Benchmarking Multi-dimensional Evaluation for Question Generation},
  author={Fu, Weiping and Wei, Bifan and Hu, Jianxiang and Cai, Zhongmin and Liu, Jun},
  booktitle={EMNLP}, year={2024}
}
@inproceedings{cho2026actwithoutasking,
  title={Why Act Without Asking? Evaluating Mobile GUI Agents under Ambiguous Instructions},
  author={Cho, Yeongjae and Park, Jungwuk and Choi, Tae-Min and Park, Chiyoun and Kim, Mincheol and Kim, Kookhoi},
  booktitle={EMNLP}, year={2026}
}
@inproceedings{rao2018evpi,
  title={Learning to Ask Good Questions: Ranking Clarification Questions using Neural Expected Value of Perfect Information},
  author={Rao, Sudha and Daum{\'e} III, Hal},
  booktitle={ACL}, year={2018}
}
```
