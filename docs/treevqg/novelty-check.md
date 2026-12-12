# Novelty check — kiểm tra "hướng này có ai làm chưa?"

> **Chạy lần đầu:** 18/11/2026. Mọi kết quả dưới đây **phải được chạy lại** trước khi freeze
> dataset (Ngày 7) và trước khi submit, vì vùng clarification cho GUI agent đang thay đổi
> rất nhanh (3 benchmark mới trong 6 tháng cuối 2026).
>
> Mục tiêu không phải "tìm được 1 bài giống hệt rồi bỏ", mà là: **xác định claim nào còn
> trống, claim nào đã bị chiếm, và viết novelty statement đúng mức**.

---

## 1. Nguyên tắc

1. **Kiểm tra theo *claim*, không theo *ý tưởng*.** "TreeVQG" là một cái tên; cái cần kiểm
   tra là từng câu như *"chưa ai điều kiện hoá VQG bằng cây UI"*.
2. **Ghi lại bằng chứng phủ định.** "Không tìm thấy" chỉ có giá trị nếu ghi rõ: query gì,
   database nào, ngày nào, trả về bao nhiêu kết quả. Đây là thứ reviewer sẽ hỏi.
3. **Tìm bài *gần* trước, bài *giống* sau.** Bài gần là thứ giết novelty trên bàn review,
   không phải bài trùng tên.
4. **Không tin một nguồn.** Google Scholar xếp hạng theo trích dẫn (chậm 6–18 tháng);
   arXiv bắt preprint; ACL Anthology bắt bài đã publish. Phải chạy cả ba.
5. **Giới hạn thời gian.** 1 buổi cho pass đầu, 15 phút/tuần để bắt bài mới.

---

## 2. Năm lớp kiểm tra

### Lớp 1 — Query có hệ thống (1–2 giờ)

Bắt buộc chạy **đủ 6 ô** của ma trận `{task} × {điều kiện}`. Ô nào trống là chỗ có thể
claim novelty.

| | **question generation** | **clarification / asking** | **QA / captioning** |
|---|---|---|---|
| **UI / screenshot** | ① VQG trên UI | ② khi nào/ hỏi gì trên UI | ③ ScreenQA, WebSRC, widget captioning |
| **UI tree / DOM / A11y** | ④ **ô của TreeVQG** | ⑤ clarification có điều kiện tree | ⑥ MultiUI, TIE, ToL |

Query bank (copy-paste):

```text
# ① VQG trên UI
"visual question generation" "user interface"
"visual question generation" screenshot UI
"question generation" web page UI screenshot
"question generation" "GUI" agent benchmark

# ② clarification trên UI
"clarifying question" "GUI agent"
"clarifying question" "user interface" agent
"when to ask" GUI agent ambiguity
"clarification" "computer use" agent benchmark
"ask before acting" agent

# ③ QA/captioning trên UI (để biết ranh giới, không phải đối thủ trực tiếp)
"screen question answering" UI
"widget captioning" hierarchy
"web page QA" DOM structure

# ④ ô của TreeVQG
"tree-conditioned" question generation
"tree" "visual question generation"
"hierarchical" "question generation" UI
"accessibility tree" "question generation"
"DOM" "question generation" multimodal

# ⑤ clarification + tree
"clarification" "accessibility tree"
"clarification question" "DOM" agent
"disambiguation" "UI hierarchy" agent
"referring expression" "GUI" agent

# ⑥ structural UI data synthesis (đối thủ ở phần pipeline)
"accessibility tree" synthetic data multimodal UI
"UI tree" instruction synthesis multimodal
"layout tree" screen reading
```

Thêm các query **theo tên metric** — cách nhanh nhất để tìm bài cùng sân chơi:

```text
"Ask-F1"
"information gain" clarifying question agent
"EVPI" clarification agent
"option recall" clarification
"level alignment" question generation
"DEHN" question generation
```

### Lớp 2 — Citation chaining (30–60 phút)

Đây là bước tìm ra nhiều bài nhất mà query không bao giờ trả về.

1. Lấy **5 bài gần nhất** (từ Lớp 1), đọc mục Related Work của chúng → ghi mọi bài mà
   chúng gọi là "closest to ours".
2. **Forward citation**: ai trích dẫn 5 bài đó? (Semantic Scholar → `Citations`,
   OpenAlex → `cited_by_api_url`, Google Scholar → "Cited by").
3. Với mỗi bài mới, lặp lại 1 lần nữa (2 hop là đủ; hop 3 gần như chỉ ra bài nền).

Mẹo: dùng **Connected Papers** hoặc **Litmaps** cho 1 bài trung tâm (ví dụ MID-Bench) để
thấy cụm, rồi chỉ đọc các node ở *biên* cụm — đó là nơi bài mới nằm.

### Lớp 3 — Venue sweep (30 phút)

Query không bắt được bài chưa index. Quét trực tiếp:

| Venue | Quét gì |
| --- | --- |
| **ACL Anthology** | `acl anthology search` theo `clarif*`, `question generation`, `GUI`; lọc 2024–2026 |
| **EMNLP / ACL / NAACL / EACL Findings** | cùng từ khoá, thường có bài "benchmark for X" |
| **NeurIPS D&B, ICLR, ICML** | track Dataset & Benchmark — nơi bài dataset paper nộp |
| **CHI / UIST / MobileHCI / ASSETS** | mảng HCI: clarification, screen reader, a11y tree |
| **arXiv cs.CL / cs.CV / cs.HC** | `recent` + keyword, xem 2 tuần gần nhất |
| **OpenReview** | bài đang review — bắt được bài chưa publish |

### Lớp 4 — Kiểm tra trùng tên & trùng formulation (15 phút)

- Tên: search `"TreeVQG"`, `"tree VQG"`, `"Tree-VQG"` trên arXiv + Google. Nếu trùng, đổi
  tên ngay (rẻ hơn đổi lúc submit).
- Formulation: search đúng chuỗi `P(Q | I, T, H, L)` và biến thể. Nếu có bài dùng cùng
  notation cho cùng việc, novelty nằm ở phần khác (dataset/metric), không phải formulation.
- Taxonomy: search `"three-level"` / `"3-level"` + `question generation` / `clarification`.
  Đây là claim dễ bị bắt trùng nhất (xem VIDA ở §4).

### Lớp 5 — Theo dõi định kỳ (15 phút/tuần)

- Google Scholar alert cho 3 chuỗi: `"visual question generation" UI`, `clarifying question
  GUI agent`, `accessibility tree benchmark`.
- arXiv alert (cs.CL + cs.HC) theo cùng từ khoá.
- Theo dõi 3 nhóm tác giả: nhóm Mind2Web/OSU, nhóm MID-Bench, nhóm Meta AmbiGUI.

---

## 3. Công cụ & API (không cần key)

```bash
# arXiv — đếm kết quả cho một tổ hợp từ khoá (nhanh nhất để chứng minh "trống")
curl 'http://export.arxiv.org/api/query?search_query=all:%22TreeVQG%22&max_results=20'
curl 'http://export.arxiv.org/api/query?search_query=abs:%22visual+question+generation%22+AND+abs:%22user+interface%22&max_results=25'
# -> <opensearch:totalResults>N</opensearch:totalResults>

# OpenAlex — không rate-limit gắt, có abstract + citation graph
curl 'https://api.openalex.org/works?search=clarifying%20question%20GUI%20agent&per_page=25&filter=from_publication_date:2024-01-01'

# DBLP — kiểm tra venue + tên bài chính xác
curl 'https://dblp.org/search/publ/api?q=clarifying+question+GUI&format=json&h=30'

# Semantic Scholar — citation chaining (dễ bị 429, gọi thưa)
curl 'https://api.semanticscholar.org/graph/v1/paper/search?query=question%20generation%20GUI&fields=title,year,venue,externalIds&limit=20'
```

| Công cụ | Dùng để | Lưu ý |
| --- | --- | --- |
| arXiv API | đếm kết quả, bắt preprint | abstract search yếu với từ đồng nghĩa |
| OpenAlex | citation graph, lọc theo năm | tốt nhất để chaining tự động |
| Semantic Scholar | "ai trích dẫn bài này" | rate limit 429, chờ 5–10s |
| DBLP | xác nhận venue, tránh nhầm preprint với published | không có abstract |
| ACL Anthology | bài NLP đã publish | search theo năm + venue |
| OpenReview | bài đang review | bắt sớm 3–6 tháng |
| Google Scholar | phủ rộng nhất | xếp hạng theo citation → chậm |
| HuggingFace Papers | trend + code | tốt cho "có repo chưa" |

---

## 4. Kết quả pass đầu (18/11/2026)

### 4.1 Bằng chứng phủ định (ô trống)

| Query | Nguồn | Kết quả |
| --- | --- | ---: |
| `all:"TreeVQG"` | arXiv API | **0** |
| `abs:"visual question generation" AND abs:"user interface"` | arXiv API | **0** |
| `"tree-conditioned" question generation` + `GUI` | web search | không có bài trùng |
| `"hierarchical" "question generation" UI screenshot` | web search | chỉ ra captioning/QA, không phải QG |

→ **Giao điểm "VQG × UI tree" hiện chưa có bài nào** trong abstract arXiv. Đây là claim
an toàn nhất, nhưng cũng là claim **hẹp nhất** — xem cảnh báo ở §5.

### 4.2 Bài gần nhất đã tìm được

| Bài | Venue / thời gian | Trùng cái gì | Mức đe doạ |
| --- | --- | --- | --- |
| **MultiUI** | ICLR 2025 | Dùng **A11y tree** để LLM sinh instruction/QA trên web UI, 7,3M mẫu | ⚠️⚠️ **cao** — chiếm "dùng tree để tổng hợp dữ liệu UI" |
| **MID-Bench** — *Why Act Without Asking?* (Cho et al.) | EMNLP 2026 | Benchmark **ambiguity + clarification protocol** cho mobile GUI agent, Ask-F1 | ⚠️⚠️ **cao** — chiếm "khi nào nên hỏi" |
| **AmbiGUI** (Meta) | 10/2026, **repo, chưa có paper** | 298 task từ **Mind2Web**/META-GUI/OSWorld, đo ask vs act, user simulator | ⚠️⚠️ **rất cao** — cùng nguồn dữ liệu, cùng câu hỏi nghiên cứu |
| **Structured Uncertainty / ClarifyBench** | 2026 (arXiv 2511.08798) | **EVPI** cho câu hỏi clarification, tool-calling | ⚠️ trung bình — chiếm "information gain" |
| **VIDA / InteriorClarify** | ACL Findings 2026 | Clarification question có **3-tier hierarchy** (L1/L2/L3) | ⚠️ trung bình — trùng *ý tưởng phân tầng*, khác domain |
| **Screen Point-and-Read (ToL)** | EMNLP 2024 | **Hierarchical Layout Tree** cho đọc màn hình | 🟡 thấp–trung bình |
| **Kite** | MobiSys 2018 | Sinh câu hỏi cho slot từ **UI event** | 🟡 thấp — chatbot builder, không phải VQG |
| **TreeCUA** | 2026 | Cây cho **trajectory scaling** của computer-use agent | 🟢 thấp — khác task |
| **Screen2AX-Tree** | dataset (HF) | Screenshot → A11y tree | 🟢 nguồn dữ liệu, không phải QG |
| **WebSRC / ScreenQA / TIE** | 2021–2025 | QA/captioning trên DOM | 🟢 QA ≠ QG |

### 4.3 Đọc kết quả này thế nào

- **H1 (tree-conditioned VQG)**: chưa ai làm → novelty tồn tại, nhưng **giá trị thấp** vì
  audit của repo cho thấy 89%/70% đáp án L1/L2 đã nằm trong prompt. Một bài "chúng tôi sinh
  câu hỏi về màn hình" sẽ bị hỏi ngay: *"agent đã có DOM rồi, hỏi làm gì?"*
- **H2 (clarification)**: vùng **đã đông**. AmbiGUI + MID-Bench đã chiếm "**when to ask**"
  và "**ask vs act**". Nhưng cả hai đều **không ràng buộc câu hỏi vào cấu trúc UI**: họ đo
  agent có hỏi không, không đo câu hỏi có **trỏ đúng container/role/vùng** hay không.
- **Chỗ còn trống (claim nên dùng)**: *"câu hỏi clarification phải được **neo vào đúng tầng
  cấu trúc** của UI, và chất lượng được đo bằng **option-level grounding + realized
  information gain**, không chỉ bằng việc có hỏi hay không."* Đây là phần repo đã có code
  (`clarify.py`, `clarify_metrics.py`) và chưa ai làm.

---

## 5. Cách viết novelty statement an toàn

| ❌ Đừng viết | ✅ Viết |
| --- | --- |
| "We are the first to generate questions from UI trees." | "To our knowledge, prior VQG work conditions on flat labels or single bounding boxes; we are not aware of work that conditions question generation on **UI hierarchy at multiple granularities** (§4.1, checked 18/11/2026)." |
| "No one has studied clarification for GUI agents." | "Existing GUI clarification benchmarks (MID-Bench, AmbiGUI) measure **whether** an agent asks; we measure **which structural referent** the question targets." |
| "Our 3-level taxonomy is novel." | "Our contribution is the **operationalisation** of a 3-level taxonomy on Mind2Web with anchors, gold answers and per-level metrics — not the idea of hierarchy itself (cf. VIDA, ACL Findings 2026)." |
| "State-of-the-art question generation." | "Zero-shot baseline results; no claim of SOTA." |

Nguyên tắc: **thu hẹp claim cho đến khi nó đúng**, rồi mở rộng bằng bằng chứng. Reviewer
tha cho một claim nhỏ đúng; họ không tha cho một claim lớn sai.

---

## 6. Checklist (copy vào PR/issue khi freeze)

- [ ] Chạy lại 6 ô query bank, ghi `totalResults` + ngày.
- [ ] Citation chaining 2 hop từ 3 bài gần nhất (MID-Bench, AmbiGUI, MultiUI).
- [ ] Quét ACL Anthology + NeurIPS D&B + CHI/UIST cho 2026.
- [ ] Kiểm tra trùng tên `TreeVQG` (arXiv + Google).
- [ ] Kiểm tra trùng cụm "3-level / three-tier" + question generation.
- [ ] Điền bảng §4.2 bằng bài mới; đánh giá lại mức đe doạ.
- [ ] Cập nhật novelty statement trong `paper-outline.md`.
- [ ] Ghi ngày kiểm tra vào Limitations/Appendix của paper.

---

## 7. Ghi chú riêng cho repo này

- `docs/treevqg/related-work.md` đã có literature map tốt cho **VQG cổ điển và GUI
  understanding**, nhưng viết trước khi AmbiGUI (10/2026) xuất hiện → **cần cập nhật**.
- Track H2 hiện **không trích dẫn MID-Bench/AmbiGUI**; nếu nộp mà thiếu hai bài này, phần
  related work sẽ bị coi là chưa cập nhật.
- AmbiGUI **chưa có paper** (chỉ repo, license CC BY-NC). Trích dẫn phải ghi rõ "repository,
  no paper" — đừng trích như một bài đã publish.
- Metric `Ask-F1` và `EVPI` không phải của repo này; khi dùng phải cite nguồn gốc (HiL-Bench,
  Rao & Daumé III) chứ không trình bày như tự nghĩ ra.
