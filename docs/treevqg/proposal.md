# TreeVQG — bản markdown của proposal

> **Nguồn gốc:** `docs/document.pdf` / `docs/document.txt`
> *TreeVQG: Tree-Conditioned Visual Question Generation across Hierarchical UI Contexts
> for Multimodal GUI Agents — A Research Proposal and Methodology Specification*,
> Research Team / Multimodal GUI Intelligence Lab, 06/11/2026.
>
> File này là **bản md hoá** của proposal (giữ nguyên nội dung, sửa lại công thức bị vỡ khi
> trích PDF) cộng thêm hai mục do repo viết: §8 đối chiếu proposal ↔ code, và §9 ghi chú
> khi viết paper. Khi có gì mâu thuẫn, **PDF gốc là bản đúng**.

Mục lục: [1. Tóm tắt](#1-tóm-tắt) · [2. Động lực](#2-động-lực--research-motivation) ·
[3. Related work](#3-related-work) · [4. Formulation](#4-problem-formulation) ·
[5. Method](#5-treevqg-methodology) · [6. Dataset & metric](#6-dataset-synthesis--experiments) ·
[7. Kết luận](#7-conclusion) · [8. Đối chiếu repo](#8-đối-chiếu-proposal--code-trong-repo) ·
[9. Ghi chú viết paper](#9-ghi-chú-khi-viết-paper) · [10. References](#10-references)

---

## 1. Tóm tắt

Multimodal GUI Agents đã trở thành một hướng triển vọng để tự động hoá workflow số trên
mobile, web và desktop. Tuy nhiên paradigm **Screen-to-Action** hiện tại mắc một khuyết
điểm cố hữu — **"Act-without-Asking"**: agent cứ thế thực thi, thường chọn sai hoặc thực
hiện hành động **không thể hoàn tác**, khi instruction của người dùng mơ hồ hoặc layout
phức tạp.

Visual Question Generation (VQG) là cơ chế tự nhiên để **hỏi lại cho rõ** và **xác nhận an
toàn**. Nhưng VQG có ràng buộc (constrained VQG) trong literature gần như chỉ dùng nhãn
phẳng trên ảnh tự nhiên (màu, vật thể, số lượng) và **bỏ qua hoàn toàn cấu trúc topo / phân
cấp** của giao diện số.

Proposal đề xuất **TreeVQG**: dùng **A11y Tree / DOM hierarchy** làm **điều kiện cấu trúc**
để sinh câu hỏi ở **3 mức**:

| Mức | Tên | Anchor | Phạm vi câu hỏi |
| --- | --- | --- | --- |
| `L1` | Element-level | node lá (depth 8–12) | widget đơn lẻ ("button", "input") |
| `L2` | Container-level | subtree (depth 4–8) | form / card / toolbar, quan hệ giữa các phần tử |
| `L3` | Workflow-level | root + action trajectory | toàn màn hình + tiến trình, an toàn |

Kèm theo: pipeline **tổng hợp dataset tự động** trên Mind2Web, và **Dual Contrastive Loss
+ Center Loss** để bảo đảm câu hỏi vừa *visual-grounded*, vừa *structure-aligned*, vừa
*level-consistent*.

**Ba đóng góp được tuyên bố:**

1. **TreeVQG** — framework đầu tiên điều kiện hoá VQG bằng cấu trúc cây phân cấp của UI,
   ở 3 mức ngữ nghĩa.
2. **Dataset synthesis pipeline** tự động trên Mind2Web (parse tree → chia 3 mức → LMM sinh
   câu hỏi → lọc contrastive).
3. **Loss thiết kế riêng** cho bài toán: CE + Dual Contrastive (chống câu hỏi chỉ-text /
   chỉ-image) + Level Center (tách cụm đặc trưng theo level).

---

## 2. Động lực & Research Motivation

### 2.1 Nút thắt "Act-without-Asking"

Instruction của người dùng thường **không đủ cụ thể**:

- *"Cancel my flight"* — khi có nhiều booking;
- *"Buy a coffee"* — không nói size hay nhiệt độ.

Agent Screen-to-Action hiện tại **greedily** dự đoán click/type từ một phân phối xác suất
**chưa được kiểm chứng**, dẫn tới **lỗi lan truyền** (cascading navigation errors). VQG chủ
động đóng vai trò **clarification mechanism** (Human-in-the-Loop) để giải quyết nhập nhằng
**trước khi** thực thi.

### 2.2 Kiểm tra an toàn cho hành động không hoàn tác

Tương tác GUI gồm các thay đổi trạng thái **không thể đảo ngược**: giao dịch tài chính, xoá
tài khoản, sửa dữ liệu. Một câu hỏi xác nhận chủ động (*"This action will permanently charge
$500 to your card, confirm?"*) là **cổng an toàn** chống lại hành vi ngoài ý muốn.

### 2.3 Khoảng trống của constrained VQG

Các phương pháp constrained VQG điều kiện hoá câu hỏi bằng **category phẳng** hoặc
**bounding box của một vật thể**. Nhưng UI **vốn là cây bán cấu trúc**: nhãn phẳng không
biểu diễn được quan hệ **cha–con / container**, nên agent không biết một button thuộc form
hay card nào.

> TreeVQG nối **structural reading comprehension** với **active question generation**.

---

## 3. Related work

### 3.1 Constrained Visual Question Generation

- VQG ban đầu: sinh câu hỏi tự do từ ảnh tự nhiên.
- Constrained VQG thêm ràng buộc: **target answer**, **answer category**, **knowledge
  triplet**, **contrastive visual–text alignment**.
- DiagramQG gần đây thêm ràng buộc **multi-scale diagram patch**.

**Kết luận:** chưa có công trình nào dùng **biểu diễn cây phân cấp (DOM / A11y tree)** làm
điều kiện cấu trúc cho VQG. Đây là gap proposal khai thác.

### 3.2 GUI Structural Understanding & Captioning

| Công trình | Bài học cho TreeVQG |
| --- | --- |
| **Widget Captioning** (Google) | Ghép **pixel features** với **View Hierarchy** qua Transformer structural encoder → mô tả chức năng của widget tốt hơn. |
| **TIE** | Topology của DOM + spatial graph (NPR Graph) **cần thiết** cho structural reading comprehension. |
| **WebSRC** | Câu hỏi web cần đọc **cấu trúc DOM**, không chỉ pixel. |

TreeVQG mở rộng **static widget captioning** thành **dynamic, goal-driven VQG**.

### 3.3 Multimodal GUI benchmarks & trajectories

Rico, Mind2Web, WebArena, AMEX, Explorer cung cấp trajectory phong phú: screenshot,
Playwright/Android action, Accessibility Tree. Proposal chọn **Multimodal-Mind2Web** làm
nguồn dữ liệu chính cho trajectory extraction và VQG benchmarking.

---

## 4. Problem formulation

Trạng thái màn hình quan sát được:

$$
S = (I,\; T,\; H)
$$

| Ký hiệu | Ý nghĩa |
| --- | --- |
| $I \in \mathbb{R}^{H \times W \times 3}$ | ảnh screenshot thô |
| $T = (V, E)$ | A11y Tree rút gọn: node UI $V$, cạnh cấu trúc $E$ |
| $H = \{a_1, a_2, \dots, a_{t-1}\}$ | lịch sử hành động đã thực hiện |
| $L \in \{L_1, L_2, L_3\}$ | mức cấu trúc mong muốn (Element / Container / Workflow) |
| $Q = (w_1, \dots, w_M)$ | câu hỏi sinh ra |

Mục tiêu: học phân phối có điều kiện

$$
P(Q \mid I, T, H, L)
$$

và decode ra $Q$ thoả **ba ràng buộc đồng thời**:

1. **visually grounded** — trả lời được từ ảnh;
2. **structurally constrained by $T$** — bám đúng phần của cây;
3. **contextually tailored to level $L$** — đúng độ chi tiết của mức.

---

## 5. TreeVQG Methodology

Kiến trúc gồm **4 thành phần**.

### 5.1 Structural Transformer Encoder

Mỗi node $v_i \in V$ được mã hoá thành vector tổng hợp:

$$
e_i = W_E \,[\, e_{C,i} \,;\, e_{P,i} \,]
$$

- $e_{C,i}$ — **content embedding**: text của widget, role/class của element, cờ
  interactability (`clickable`);
- $e_{P,i}$ — **positional/hierarchical embedding**: bounding box $[x_1, y_1, x_2, y_2]$ và
  các metric topo (**depth, preorder, postorder**).

Chuỗi $\{e_1, \dots, e_N\}$ đi qua **Transformer Encoder 6 lớp** → biểu diễn node có ngữ
cảnh $H_{tree} = \{h_1, \dots, h_N\}$.

> Điểm cốt lõi: **preorder/postorder** mã hoá *vị trí trong cây*, thứ mà một encoder trên
> chuỗi phẳng không có.

### 5.2 Vision Encoder

Screenshot $I$ và các **ROI crop** quanh subtree mục tiêu được mã hoá bằng ViT:

$$
E_I = \mathrm{ViT}(I)
$$

### 5.3 3-Level Hierarchical Anchor Controller

Controller trích **anchor representation** $Z_L$ theo level:

| Level | Anchor | Công thức |
| --- | --- | --- |
| $L_1$ | node lá ở depth **8–12** | $Z_{L_1} = h_{leaf}$ |
| $L_2$ | container trung gian, depth **4–8** | $Z_{L_2} = \mathrm{meanpool}(\{h_j : j \in \text{subtree}(container)\})$ |
| $L_3$ | root + lịch sử | $Z_{L_3} = \mathrm{fuse}(h_{root},\; E_H)$ với $E_H = \mathrm{LSTM}(H)$ |

### 5.4 Multi-Objective Loss

$$
\mathcal{L}_{total} = \mathcal{L}_{CE} + \lambda_1 \mathcal{L}_{CL} + \lambda_2 \mathcal{L}_{center}
$$

**Cross-Entropy** $\mathcal{L}_{CE}$ — maximum likelihood giữa token sinh ra và câu hỏi gold.

**Dual Contrastive Loss** $\mathcal{L}_{CL}$ (từ ConVQG) — kéo câu hỏi multimodal $Q_{mm}$ lại
gần gold $Q_{gt}$, đồng thời đẩy xa câu hỏi **chỉ text** $Q_{text}$ và **chỉ image**
$Q_{image}$ với margin $m$:

$$
\mathcal{L}_{CL} =
\beta \max\!\big(0,\; \|Q_{mm}-Q_{gt}\|^2 - \|Q_{mm}-Q_{text}\|^2 + m\big)
+ (1-\beta)\max\!\big(0,\; \|Q_{mm}-Q_{gt}\|^2 - \|Q_{mm}-Q_{image}\|^2 + m\big)
$$

Ý nghĩa: **câu hỏi phải thật sự cần cả ảnh lẫn text**, không thể sinh từ một modality.

**Level Center Loss** $\mathcal{L}_{center}$ (từ C3VQG) — phạt khoảng cách giữa biểu diễn
controller $Z_L$ và centroid học được $\{C_{L_1}, C_{L_2}, C_{L_3}\}$:

$$
\mathcal{L}_{center} = \sum_{L} \| Z_L - C_L \|^2
$$

Ý nghĩa: ba mức **phải nằm ở ba cụm đặc trưng riêng**, tránh "level confusion".

### 5.5 Taxonomy 3 mức (Figure 1 trong proposal)

| Level | Anchor | Ví dụ câu hỏi |
| --- | --- | --- |
| **L1 — Element** (leaf, depth 8–12) | widget tương tác đơn lẻ (`button`, `input`) | *"Does this `+` icon add a song to the current queue or create a new playlist?"* |
| **L2 — Container** (subtree, depth 4–8) | nhóm (`form`, `div class="card"`) | *"In this `Flight Search` card, which input field specifies Departure Date versus Return Date?"* |
| **L3 — Workflow** (root + $H$) | full-screen state + step history | *"Has the shipping address step been completed, or is the agent still on the checkout page?"* |

---

## 6. Dataset Synthesis & Experiments

### 6.1 Pipeline tự động trên Mind2Web

Ba bước:

1. **Tree Parsing** — HTML snapshot được parse thành **Accessibility Tree** sạch, dùng
   metadata của Playwright.
2. **3-Level Partitioning** — sample node theo depth: leaf, subtree container, root/trajectory.
3. **LMM Generation & Contrastive Filtering** — prompt **GPT-4o / Qwen2-VL** sinh câu hỏi
   ứng viên, rồi lọc bằng **Sentence-BERT similarity** để loại câu hỏi generic.

### 6.2 Evaluation Metrics

| Nhóm | Metric |
| --- | --- |
| NLP chuẩn | BLEU-4, METEOR, ROUGE-L, CIDEr |
| Structural relevance | **DEHN** score (từ DiagramQG) |
| Human rating (AMT) | **Grammaticality**, **Visual Grounding**, **Level Alignment** |

---

## 7. Conclusion

TreeVQG là framework **tree-conditioned VQG đầu tiên** thiết kế riêng cho GUI agents. Bằng
cách điều kiện hoá sinh câu hỏi trên **3 mức phân cấp của Accessibility Tree**, TreeVQG nối
structural reading comprehension với active ambiguity resolution — hướng tới một paradigm
**an toàn hơn và "biết hỏi" hơn** cho tương tác người–agent.

---

## 8. Đối chiếu proposal ↔ code trong repo

Đây là phần **do repo thêm**, không có trong proposal. Bảng dưới nói rõ phần nào của
proposal đã có code, phần nào cố tình bỏ khỏi scope.

### 8.1 Phần *method* — ngoài scope repo

`docs/treevqg/README.md` chốt scope: repo làm **dataset + benchmark**, không train model.
Vì vậy các mục sau của proposal **chưa và sẽ không** triển khai (xem
`docs/treevqg/plan/optional-method/`):

| Proposal | Trạng thái |
| --- | --- |
| §4.1 Structural Transformer Encoder | ⏸️ optional |
| §4.2 Vision Encoder | ⏸️ optional |
| §4.3 Hierarchical Anchor Controller | ⏸️ optional |
| §4.4 CE + Dual Contrastive + Center loss | ⏸️ optional |
| Training / fine-tune | ⏸️ optional (chỉ có pipeline ms-swift, chưa chạy) |

### 8.2 Phần *data* — đã có code

| Proposal | Module | Trạng thái |
| --- | --- | --- |
| §3 formulation $S=(I,T,H)$, $P(Q\mid I,T,H,L)$ | `treevqg/schema.py` (`UiTree`), `treevqg/templates.py` (`LevelContext`) | ✅ |
| §5.1 bước 1 — parse HTML → tree | `treevqg/parse.py` | ✅ **DOM** đã prune, *chưa* phải A11y/Playwright như proposal |
| §5.1 bước 2 — chia 3 mức | `treevqg/levels.py` | ✅ theo depth + interactive descendants, **rescale band** khi cây nông |
| §5.1 bước 3 — LMM + contrastive filter | `treevqg/templates.py` | ⚠️ hiện dùng **luật** (deterministic, miễn phí), LMM là việc của Ngày 4–6 |
| Dataset JSONL | `treevqg/build.py` | ✅ `examples.jsonl` + `stats.json` |
| §5.2 metric | `metrics.py` | ⚠️ có BLEU-4, ROUGE-L, chrF, answerability; **chưa** METEOR/CIDEr/DEHN |
| Human rating (AMT) | `plan/08-human-validation.md` | 🔜 chưa có |

### 8.3 Khác biệt cần nhớ khi viết paper

1. **Depth band.** Proposal ghi leaf 8–12, container 4–8 — đó là depth của **A11y tree**.
   Mind2Web chỉ có **DOM đã prune**, depth nông và khác nhau theo site. Repo dùng band
   tuyệt đối trước, **rescale theo `max_depth`** nếu band rỗng (`levels.resolve_bands`).
   → Trong paper phải mô tả đúng cái đã làm, không chép nguyên depth của proposal.
2. **A11y tree.** Repo hiện suy ra `role` từ tag + ARIA, **không** có A11y tree thật. Nếu
   paper nói "A11y Tree" thì phải nói rõ đây là xấp xỉ từ DOM.
3. **BBox.** `cleaned_html` không chứa toạ độ → chỉ 63% anchor có bbox; câu hỏi `region`
   gần như không sinh được (16 mẫu). Đây là hạn chế bắt buộc khai trong Limitations.
4. **Track H2 (Clarify) không có trong proposal.** Repo thêm hướng
   **TreeVQG-Clarify** (hỏi *ý định người dùng*, có `NO_QUESTION`, Ask-F1) vì audit cho
   thấy H1 bị **answer leakage** (L1 89%, L2 70% đáp án nằm trong prompt). Nếu paper đi
   theo H2 thì phải viết lại §1–§4 của proposal cho khớp, và trích dẫn
   `docs/treevqg/related-work.md`.
5. **Câu hỏi gold hiện là template**, chưa paraphrase bằng LMM → không nên báo BLEU/ROUGE
   như thể so với câu hỏi người viết.

---

## 9. Ghi chú khi viết paper

Proposal này mô tả **method paper**; repo đang đi **dataset & benchmark paper**. Hai thứ
khác nhau về claim, nên khi viết cần chọn một:

| | Method paper (theo proposal) | Dataset/benchmark paper (theo repo) |
| --- | --- | --- |
| Claim chính | kiến trúc + loss mới tốt hơn baseline | task + dataset + protocol đo được |
| Cần có | model train, ablation loss, SOTA comparison | freeze dataset, human validation, baseline zero-shot, leakage report |
| Rủi ro | phải chứng minh Dual Contrastive/Center loss có tác dụng | phải chứng minh dataset **không tầm thường** (H1 leak → phải dùng H2) |

Nếu giữ hướng benchmark, **đừng** mô tả encoder/loss như đã triển khai — để ở Future Work.
Xem `docs/treevqg/plan/14-paper-writing.md` §4 (claim ↔ bằng chứng) và §10 (cắt gì trước
khi hết thời gian).

Hai con số nên nhớ khi viết:

- **3.755** câu hỏi H1 trên `test_task`, nhưng **89% / 70%** đáp án L1/L2 nằm sẵn trong
  prompt → H1 chỉ là baseline.
- **149** positive H2 trên 1.338 action (**11,1%**), option coverage 100%, audit 0 warning,
  nhưng **chưa có baseline model nào** → chưa thể nói H2 khó hay dễ.

---

## 10. References

Đánh số theo proposal gốc; link chỉ ghi khi có ID trong proposal hoặc trong
`docs/treevqg/related-work.md`.

1. X. Deng, Y. Gu, B. Zheng, et al. *Mind2Web: Towards a Generalist Agent for the Web.*
   NeurIPS 2023. [arXiv:2306.06070](https://arxiv.org/abs/2306.06070)
2. S. Zhou, F. F. Xu, H. Zhu, et al. *WebArena: A Realistic Web Environment for Building
   Autonomous Agents.* ICLR 2024.
3. S. Yu et al. *Software Engineering for and with GUI Agents.* arXiv:2608.09278, 2026.
4. Ant Group & ZJU. *What's Missing in Screen-to-Action: Towards a UI-in-the-Loop Paradigm
   for Multimodal GUI Reasoning.* arXiv:2604.06995, 2026.
5. Y. Chai, S. Huang, Y. Niu, et al. *AMEX: Android Multi-annotation Expo Dataset for
   Mobile GUI Agents.* ACL Findings 2025.
6. R. Krishna, M. Bernstein, L. Fei-Fei. *Information Maximizing Visual Question
   Generation.* CVPR 2019. [arXiv:1903.11207](https://arxiv.org/abs/1903.11207)
7. S. Uppal, A. Madan, S. Bhagat, et al. *C3VQG: Category Consistent Cyclic Visual Question
   Generation.* ACM MM Asia 2021. [arXiv:2005.07771](https://arxiv.org/abs/2005.07771)
8. N. Vedd, Z. Wang, M. Rei, et al. *Guiding Visual Question Generation.* NAACL 2022.
9. L. Mi, S. Montariol, J. Castillo-Navarro, et al. *ConVQG: Contrastive Visual Question
   Generation with Multimodal Guidance.* AAAI 2024.
   [arXiv:2402.12846](https://arxiv.org/abs/2402.12846)
10. Y. Li, G. Li, L. He, et al. *Widget Captioning: Generating Natural Language Description
    for Mobile User Interface Elements.* EMNLP 2020.
    [PDF](https://aclanthology.org/2020.emnlp-main.443.pdf)
11. Z. Zhao, L. Chen, R. Cao, et al. *TIE: Topological Information Enhanced Structural
    Reading Comprehension on Web Pages.* ACL 2022.
    [PDF](https://aclanthology.org/2022.naacl-main.132.pdf)
12. X. Chen, Z. Zhao, L. Chen, et al. *WebSRC: A Dataset for Web-Based Structural Reading
    Comprehension.* [arXiv:2101.09465](https://arxiv.org/abs/2101.09465)
13. B. Deka, Z. Huang, C. Franzen, et al. *Rico: A Mobile App Dataset for Building
    Data-Driven Design Applications.* UIST 2017.
14. H. Liu et al. *DiagramQG: Diagram-Driven Course Question Generation.*
    [arXiv:2411.17771](https://arxiv.org/abs/2411.17771)
15. V. Pahuja, Y. Lu, C. Rosset, et al. *Explorer: Scaling Exploration-driven Web
    Trajectory Synthesis for Multimodal Web Agents.*
    [arXiv:2502.11357](https://arxiv.org/abs/2502.11357)
16. N. Mostafazadeh et al. *Generating Natural Questions About an Image.* ACL 2016.
17. K. Uehara, T. Harada. *K-VQG: Knowledge-Aware Visual Question Generation for
    Common-Sense Acquisition.* WACV 2023.
18. P. Wang et al. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at
    Any Resolution.* [arXiv:2409.12191](https://arxiv.org/abs/2409.12191)

### Đọc thêm trong repo

| File | Nội dung |
| --- | --- |
| [`README.md`](README.md) | paper ↔ code map, luồng dữ liệu, giới hạn MVP |
| [`h1-h2-guide.md`](h1-h2-guide.md) | H1 vs H2, lệnh chạy, kết quả, file cần đọc |
| [`clarify.md`](clarify.md) | track H2: schema, audit, Ask-F1 / information gain |
| [`related-work.md`](related-work.md) | literature map, gap đo được, vì sao chọn clarification-first |
| [`plan/14-paper-writing.md`](plan/14-paper-writing.md) | outline paper, bảng/hình bắt buộc, claim ↔ bằng chứng |
| [`plan/optional-method/`](plan/optional-method/) | method track của proposal (ngoài scope) |
