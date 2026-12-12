# Bắt đầu từ đây — các bước làm và bản đồ file

> Đọc file này **trước tiên**. Nó trả lời hai câu: (1) tôi phải làm những bước nào, theo
> thứ tự nào, và (2) mỗi file trong repo làm gì, khi nào cần sửa.
>
> Trạng thái snapshot: **12/12/2026**. Số liệu lấy từ output đang có trong repo; khi chạy
> lại, `stats.json` / `metrics.json` là nguồn đúng, không phải tài liệu này.
>
> Cập nhật 12/12/2026: **prompt v2** (legend + structural focus + answer contract) đã là
> mặc định; **suite đa model × nhiều run** (`m2w-bench-suite`) có
> **self-consistency + cross-model consensus**, report HTML/MD/CSV, `model_options` để mỗi
> model một condition/provider riêng, `merge: true` để **cộng dồn gallery** mà không chạy
> lại model đã đánh giá, **`--pdf`** để xuất `report.pdf` + `report_full.pdf`, và preset
> **Qwen2.5-VL local + Groq API** trong `configs/bench_suite_qwen_groq.yaml`.
>
> **Phạm vi chốt (03/12/2026):** repo này chỉ làm **dataset + benchmark**, **không train**.
> Structural encoder / vision encoder / fusion / loss / trainer trong
> [`plan/optional-method/`](plan/optional-method/) là hướng paper tương lai, **không nằm
> trong kế hoạch hiện tại**. Kế hoạch benchmark-only chi tiết ở
> [`benchmark-only-plan.md`](benchmark-only-plan.md).
>
> **Chạy prompt v2 ngay với Qwen2.5-VL local + Groq API:** xem **4A.7**.

---

## 0. 30 giây

Repo xây **dataset + benchmark** cho câu hỏi có điều kiện cấu trúc cây UI (TreeVQG). Hướng
đang làm là **Bench v1**: 6 loại câu hỏi, trong đó 4 loại bắt buộc phải dùng cây.

Đang có:

| Hạng mục | Trạng thái |
| --- | --- |
| `multimodal/test_task` (1.338 screenshot + JSONL) | ✅ |
| Bench v1 (120 câu, 6 type × 20, 20 website/type) | ✅ |
| Gallery để kiểm tra bằng mắt | ✅ crop-first + report in/PDF |
| Leakage report (`stats.json`) | ✅ |
| Test toàn repo | ✅ 247 passed |
| Review 30 mẫu Qwen (`bench-demo-3-review.md`) | ✅ 02/12/2026 |
| **Generator baseline** (Qwen2.5-VL-7B) | ⚠️ đã chạy 30 mẫu; review: 5/30 usable |
| **Prompt v2** (legend + focus + answer contract) | ✅ 10/12/2026 (mặc định) |
| **Validator** (placeholder_rate / anchor_mention) | ⬜ **việc tiếp theo** |
| **Suite đa model × nhiều run + consensus** | ✅ 10/12/2026 |
| **`model_options`** (mỗi model một condition/provider) | ✅ 11/12/2026 |
| **Gallery merge** (thêm model mới, giữ model cũ) | ✅ 11/12/2026 |
| **Replace một model** (`--replace-model`, đổi condition) | ✅ 12/12/2026 |
| **Ảnh cho suite** (`galleries/<model>/gallery.html`) | ✅ 12/12/2026 |
| **Groq free preset** (qwen3.8-27b + gpt-oss) | ✅ 11/12/2026 |
| **PDF tổng** (`report_full.pdf`) | ✅ 12/12/2026 |
| **Preset Qwen2.5-VL local + Groq API** | ✅ 12/12/2026 |
| **Answerer + model matrix** | ⬜ |
| **Human validation** | ⬜ |
| **Freeze v0 + release** | ⬜ |
| 3 split còn lại (`train`, `test_website`, `test_domain`) | ⛔ chưa có screenshot |
| Method/fusion/train | ⏸️ **ngoài phạm vi** |

Đọc thêm: [`benchmark-only-plan.md`](benchmark-only-plan.md) (kế hoạch chi tiết, không train) ·
[`bench-demo-3-review.md`](bench-demo-3-review.md) (review 30 mẫu Qwen) ·
[`proposal-v1.md`](proposal-v1.md) (hướng làm) · [`bench-v1.md`](bench-v1.md)
(tài liệu script) · [`directions.md`](directions.md) (vì sao chọn hướng này).

---

## 1. Kiểm tra môi trường (5 phút)

```bash
uv run --no-sync python -m mind2web_vqg.paths
uv run --no-sync pytest -q
uv run --no-sync python -m mind2web_vqg.treevqg.bench --help
uv run --no-sync python -m mind2web_vqg.treevqg.suite --help
```

Kỳ vọng: `multimodal` và `processed` **exists**; `247 passed`; help in ra các flag.

> **Launcher vs `python -m`:** sau `uv sync`, các lệnh `m2w-*` có trong `.venv/Scripts`
> (`m2w-build-bench`, `m2w-eval-bench`, `m2w-bench-suite`, `m2w-bench-report`, ...). Tài liệu
> này vẫn viết `uv run python -m ...` vì nó **luôn** đúng kể cả khi chưa `uv sync`; hai cách
> gọi là tương đương.

### Checklist dữ liệu

| Cần có | Đường dẫn | Kiểm tra |
| --- | --- | --- |
| Raw split | `data/raw/data/test_task/*.json` | có file `test_task*.json` |
| Screenshot + metadata | `data/processed/multimodal/test_task/examples.jsonl` | 1.338 dòng |
| Ảnh | `data/processed/multimodal/test_task/images/*.jpg` | 1.338 file |
| Bench v1 | `data/processed/bench/v1/test_task/examples.jsonl` | 120 dòng |

Nếu thiếu ảnh, phải tải lại (nặng, chỉ làm một lần):

```bash
uv run --no-sync python -m mind2web_vqg.data.download
uv run --no-sync python -m mind2web_vqg.data.download_multimodal
uv run --no-sync python -m mind2web_vqg.data.multimodal --split test_task --limit 0
```

`data/` và `outputs/` nằm trong `.gitignore` (Mind2Web không cho redistribute). Đừng cố
commit.

---

## 2. Các bước thực hiện

### Tổng quan

| # | Việc | Lệnh chính | Output | Thời gian | Trạng thái |
| --- | --- | --- | --- | --- | --- |
| 1 | Build bench v1 | `python -m ...bench` | `data/processed/bench/v1/<split>/` | 2–4 phút | ✅ |
| 2 | Xem gallery, in report, chấm cảm tính | `python -m ...visualize` | `outputs/bench_v1_demo/` | 5 phút | ✅ |
| 3 | Đọc `stats.json`, quyết định type nào đủ tốt | — | — | 15 phút | ✅ |
| 4a | **Generator runner** (một model sinh câu hỏi) | `python -m ...bench_eval` | `outputs/bench_eval/` | 1–2 giờ | ✅ |
| 4a′ | **Suite** nhiều model × nhiều run + consensus (+ merge gallery) | `python -m ...suite` | `outputs/bench_suite/` | 1–3 giờ | ✅ |
| 4b | **Answer-runner + baseline** | — (chưa có module) | `outputs/bench_v1_eval/` | 1–2 ngày | ⬜ |
| 5 | Human validation | (script mới hoặc CSV) | `outputs/bench_v1_human/` | 2–3 ngày | ⬜ |
| 6 | Freeze v0 + manifest | — | `data/processed/bench/v0/` | 0,5 ngày | ⬜ |
| 7 | Mở rộng split còn lại | export ảnh từng split | `bench/v1/<split>/` | 1–2 ngày/split | ⛔ |
| 8 | Bảng + hình cho paper | — | `docs/treevqg/paper/` | 1 tuần | ⬜ |

**Luật:** không làm bước sau khi bước trước chưa qua **gate**. Gate rẻ hơn sửa dataset.

---

### Bước 1 — Build bench v1

**Mục tiêu:** sinh 6 type × N câu, stratified theo website.

```bash
uv run --no-sync python -m mind2web_vqg.treevqg.bench \
  --split test_task --limit 0 --per-type 20 --max-per-website 2
```

**Output:** `data/processed/bench/v1/test_task/examples.jsonl` + `stats.json`.

**Gate:** lệnh in ra bảng 6 dòng, mỗi type `n = 20`; `skipped` có lý do chứ không im lặng.

**Lỗi thường gặp:**

| Lỗi | Nguyên nhân | Sửa |
| --- | --- | --- |
| `no exported examples` | chưa export ảnh | chạy bước 0 phần data |
| `missing_image` cao | ảnh bị xoá / đường dẫn đổi | export lại, `--include-missing-images` chỉ để debug |
| một type `n = 0` | guard quá chặt (vd. `absence`) | xem `skipped`, nới guard trong `bench.py` |
| chậm | parse 1.338 DOM | bình thường; `--limit 100` để thử nhanh |

---

### Bước 2 — Xem gallery, in report, chấm cảm tính

```bash
uv run --no-sync python -m mind2web_vqg.treevqg.visualize \
  --examples data/processed/bench/v1/test_task/examples.jsonl \
  --out-dir outputs/bench_v1_demo --per-type 3 --pdf
```

Mở **`outputs/bench_v1_demo/gallery.html`** (hoặc gửi **`gallery.pdf`** khi thêm `--pdf`):
- **Tổng quan**: KPIs, bảng tổng hợp theo type (n, website, từ/câu, ref/câu, leak, prediction), **Dataset health** (ảnh thiếu, referent, câu quá ngắn/dài, leak), **Referent kinds**, biểu đồ cột theo type/nguồn/website, **Donut** tỉ lệ tree, **Histogram** độ dài câu hỏi & độ sâu referent, **Heatmap** `Type × Website`, bảng leak, và bảng điểm model nếu có `--predictions`/`metrics.json`.
- **Chi tiết theo type**: mặc định hiển thị **ảnh crop** quanh referent đã vẽ box; bấm tab **Full** trên từng card khi cần xem toàn trang (hoặc chạy với `--full` để đổi mặc định), 3 chế độ xem (**Grid** / **Compact** / **Text-only**), nút **In / PDF**, Dark/Light mode, **Lightbox** phóng to ảnh khi click (`←`/`→` để chuyển), hỗ trợ cả schema L1–L3 / text-only (không cần ảnh).
- **Hai ảnh mỗi card**: mỗi card có tab switcher **Crop** (cắt sát referent, mặc định) / **Full** (toàn trang có vẽ box) để xem cả ngữ cảnh lẫn chi tiết. Nút **Tất cả Crop** / **Tất cả Full** trên toolbar để chuyển đồng loạt.
- **Bản in / PDF**: giữ ảnh crop, mỗi type bắt đầu ở trang mới, có thêm trang tóm tắt và bảng tổng hợp theo type để dễ theo dõi khi gửi report.

**Cách in report để gửi:**

1. Chạy lệnh trên với `--pdf`; ảnh mặc định là **crop**, không cần thêm `--crop`.
2. Mở `gallery.html` rồi bấm **In / PDF**, hoặc gửi trực tiếp `gallery.pdf`.
3. Bản in sẽ có: trang **report snapshot** → **Tổng quan** (bảng type, dataset health, referent kinds, leak, model) → mỗi type một trang mới → từng card 1 cột.
4. Khi in, JS tự chuyển ảnh về **crop**; toolbar, tab Crop/Full, lightbox và nút copy bị ẩn; header/footer mặc định của trình duyệt bị bỏ.
5. Muốn màn hình mở bằng **Full** thay vì crop: thêm `--full`. Tab **Full** trên từng card vẫn luôn dùng được để xem toàn trang.

Chấm 4 tiêu chí cho **5 mẫu mỗi type**:

1. **Đúng type?** `container_membership` có thật sự hỏi về section không.
2. **Trả lời được từ ảnh?** Nhìn ảnh + câu hỏi, tự trả lời được trong ~10 giây.
3. **Đáp án duy nhất?** Không có hai ứng viên cùng thoả.
4. **Box đúng?** Đỏ có trúng element được hỏi; xanh lá có bao đúng section.

**Gate:** không type nào sai > 30% trong 5 mẫu. Nếu sai, sửa **generator** rồi build lại
(bước 1), đừng đi tiếp.

**Lưu ý:** gallery cố ý chèn ít nhất một row có leak cho mỗi type (nếu có) để thấy khác
biệt giữa type "caption" và type cấu trúc.

---

### Bước 3 — Đọc `stats.json`, quyết định type nào đủ tốt

```bash
uv run --no-sync python -c "import json;print(json.load(open('data/processed/bench/v1/test_task/stats.json',encoding='utf-8'))['by_type'])"
```

Đọc 4 con số cho mỗi type:

| Field | Nghĩa | Ngưỡng để đi tiếp |
| --- | --- | --- |
| `n` | số câu | ≥ 20 |
| `websites` | số website khác nhau | ≥ 10 |
| `leak.answer_in_input` | đáp án nằm trong `Task + Question` | type tree < 0.20 |
| `selection.available` | có bao nhiêu row tiềm năng | càng cao càng dễ scale |

Kết quả hiện tại: `target_label` = 0.35 (đúng vai control), 4 type tree = 0.00–0.05.
`consequence` chỉ có **32 row khả dụng** → nếu muốn dùng làm type chính phải nới luật.

**Gate:** ≥ 4 type có `n ≥ 20`, `websites ≥ 10`, leak < 0.20.

---

### Bước 4 — Runner: generator + answerer + model matrix (không train)

> **Chốt:** bước này chỉ đánh giá **model có sẵn**. Không fine-tune, không train structural/
> vision encoder. Nếu sau này làm method/paper, tách nhánh riêng.

Bench có **hai phía**, đừng trộn:

| Phía | Input | Output | Trạng thái |
| --- | --- | --- | --- |
| **Generator** | `condition` (task + cây, anchor `*`) [+ ảnh] | câu hỏi | ✅ có: `m2w-eval-bench`; `m2w-bench-suite` cho nhiều model/run |
| **Answerer** | `input` (task + question) [+ ảnh] | đáp án ngắn | ❌ chưa có |

`treevqg/evaluate.py` (L1–L3 cũ) và `src/evaluate.py` (VQG phẳng) đều **không** dùng được
cho bench: chúng đọc schema khác.

#### 4A. Generator — chạy được ngay

```bash
# cài phần VLM (conda) hoặc `uv sync --extra vlm`
uv sync --extra vlm

# tải Qwen (~16 GB cho 7B bf16) -> $MIND2WEB_HF_CACHE/Qwen_Qwen2.5-VL-7B-Instruct
uv run --no-sync python -m mind2web_vqg.models.download Qwen/Qwen2.5-VL-7B-Instruct

# xem prompt trước, không load model
uv run --no-sync python -m mind2web_vqg.treevqg.bench_eval \
  --split test_task --types absence --per-type 1 --dry-run

# chạy thật (resume theo id; thêm --with-image để model xem cả screenshot; --no-resume khi đổi prompt)
uv run --no-sync python -m mind2web_vqg.treevqg.bench_eval \
  --split test_task --per-type 20 --with-image --model vlm/Qwen/Qwen2.5-VL-7B-Instruct
```

**`--dry-run` in ra gì?** In prompt thực tế gửi vào model (không load weight) để kiểm tra
`condition` có `*` đúng vị trí và `TYPE_PROMPTS` khớp type trước khi tốn GPU. Lưu ý:
`_RULES` trong `bench_eval.py` đã cấm model viết `*` / `"marked *"` vào câu hỏi, yêu cầu
gọi tên element theo label + role thật và diễn đạt đa dạng — bao gồm ví dụ tường minh:

```
- Bad (cấm): Which section contains the control marked *?
- Good: Which section of the page contains the "Checkout" button?
```

> **Lưu ý lịch sử (03/12/2026):** prompt **v1** có ví dụ “Bad (forbidden)” + cụm
> `(marked *)` trong `TYPE_PROMPTS`, khiến 5/5 câu `container_membership` bị copy nguyên
> mẫu. Đây là lý do v2 ra đời.

Nếu vừa sửa prompt, nhớ truyền `--no-resume` để chạy lại các câu cũ.

#### 4A.1. Prompt v2 — đã có, là mặc định (10/12/2026)

Chạy `... bench_eval` không cần flag gì thêm là dùng **v2**; `--prompt v1` để tái lập kết quả
cũ. `--dry-run` in ra đúng prompt v2. So với v1, v2 thêm:

1. **Tree legend** — giải thích mỗi dòng là một element, thụt lề là quan hệ cha–con, `*` là
   target, section được gọi bằng heading/aria-label.
2. **Structural focus block** — render từ `referents[*].line/path`: target, container,
   same-label candidate, reference control + đường dẫn tổ tiên. Nhờ vậy model thấy ngay
   “node này nằm trong section nào”, thay vì tự dò cả outline.
3. **Answer contract theo type** — mỗi type nói rõ đáp án kỳ vọng là gì (tên section, Yes/No,
   nhãn control, region 3×3, ...), để 6 type so sánh được dù câu hỏi tự do.
4. **Silent plan + grounding rules** — model tự xác định goal/target/section trong đầu
   (không in ra), phải quote ít nhất một label thật, không viết `*`/`marked`/`this control`,
   không trả lời luôn.
5. Prompt vẫn **kết thúc bằng `condition` gốc** (task + outline), nên `*` là thứ cuối cùng
   model đọc.

`bench.py` giờ lưu thêm `referents[*].line` và `path`, và nhúng focus block vào `condition`.
File bench cũ (chưa có `line/path`) vẫn chạy được: v2 tự dựng focus từ `tag/role/label`.

**Còn thiếu — validator (việc tiếp theo):** report hiện có `asks`, `shape`, `referent`,
`leak`, token F1/ROUGE-L. Chưa có metric/validator riêng cho `placeholder_rate`,
`anchor_mention`, `self_contained`, `descriptor_leak`. Khi thêm, đặt gate:

**Gate v2 (sau validator):** `asks ≥ 0.95`, `placeholder_rate = 0`, `anchor_mention ≥ 0.90`,
`shape ≥ 0.80`. Chỉ sau gate này mới chạy model matrix.

**Schema `predictions.jsonl`** (flush từng dòng, tự resume theo `id`):

| Field | Kiểu | Nghĩa |
| --- | --- | --- |
| `id` | str | khớp với `id` trong `examples.jsonl` |
| `type` / `website` | str | question type và website nguồn |
| `prediction` | str | câu hỏi model sinh ra |
| `gold_question` / `gold_answer` | str | câu hỏi vàng & đáp án vàng |
| `image` | str\|null | đường dẫn ảnh nếu chạy `--with-image`, `null` nếu text-only |
| `model` | str | tên model đã dùng |

**Visualize kết quả model lên gallery:**

```bash
uv run --no-sync python -m mind2web_vqg.treevqg.visualize \
  --examples data/processed/bench/v1/test_task/examples.jsonl \
  --predictions outputs/bench_eval/test_task/vlm_Qwen_Qwen2.5-VL-7B-Instruct/predictions.jsonl \
  --out-dir outputs/bench_eval_demo --per-type 5
```

Gallery sẽ overlay dòng **Model** (kèm badge `asks ?` / `leak answer`) ngay dưới câu vàng và
tự đọc `metrics.json` cạnh `predictions.jsonl` để vẽ bảng đánh giá ở phần Tổng quan.

Ghi ra `outputs/bench_eval/<split>/<model>/{predictions.jsonl,metrics.json,report.md}`.
Đọc `report.md` trước: `asks` (phải ~0.9), `shape` (câu đúng dạng type yêu cầu),
`referent` (hỏi đúng control/section mà câu vàng nêu) và `leak` (càng thấp càng tốt —
câu hỏi **không được** chứa đáp án). Token F1 / ROUGE-L chỉ để so regression.

**Gate v1 (chỉ để biết run hỏng):** `asks ≥ 0.9`, `shape ≥ 0.6`, và `referent ≥ 0.3` ở
**≥ 1 type tree** khi zero-shot. Nếu `shape` thấp thì sửa `TYPE_PROMPTS` trước; nếu `shape`
ổn mà `referent` thấp thì model có thể đang hỏi sai thứ — đừng kết luận vội về model.

**Gate v2 (sau prompt v2 + validator):** `asks ≥ 0.95`, `placeholder_rate = 0`,
`anchor_mention ≥ 0.90`, `shape ≥ 0.80`. `answer_match` và `human_pass` đo ở 4C/5.

#### 4A.2. Suite đa model × nhiều run — đã có (10/12/2026)

Khi đã có ≥ 1 model và muốn chạy lặp + gộp, dùng suite thay vì gọi `bench_eval` nhiều lần.
Một lệnh làm hết: chạy mỗi model `runs` lần, chấm từng run, vote, xuất report.

```bash
# 1) build bench một lần (nếu chưa có)
uv run m2w-build-bench --split test_task --per-type 5

# 2) sửa danh sách model + sampling trong configs/bench_suite.yaml
#    (models, runs, temperature, top_p, seed, combine, ...)

# 3) chạy + mở report
uv run m2w-bench-suite --config configs/bench_suite.yaml --open

# dựng lại report từ folder đã có (không load model)
uv run m2w-bench-report --out-dir outputs/bench_suite/test_task --open
```

Override nhanh không sửa file:

```bash
uv run m2w-bench-suite \
  --model api/gpt-4o-mini --model vlm/Qwen/Qwen2.5-VL-7B-Instruct \
  --runs 3 --temperature 0.7 --per-type 3 --open
```

**Hai kiểu gộp** (`combine:`):

| Giá trị | Làm gì |
| --- | --- |
| `consensus` (mặc định) | self-consistency mỗi model + cross-model consensus |
| `none` | không vote; chỉ báo mean/std qua các run |

Consensus: mỗi row, các câu gần trùng (token Jaccard ≥ `vote_threshold`, mặc định 0.6) gom
thành cụm; cụm lớn nhất thắng; câu đại diện là **medoid** của cụm. Report ghi `support`
(cụm thắng / tổng vote), kích thước cụm và các row bất đồng.

**Output:**

```
outputs/bench_suite/<name-or-split>/
├── report.html          # self-contained: leaderboard, per-type, agreement, disagreements
├── report.md
├── report.csv           # một dòng / scope / type, để vẽ hoặc đưa vào spreadsheet
├── manifest.json / suite.json
├── runs/<model>/<prompt>-<img|txt>-runNN-t<temp>/   # predictions + metrics + report từng run
├── consensus/{<model>,all}/               # self-consistency + cross-model
└── galleries/<model|all>/gallery.html     # ảnh + câu hỏi + prediction (nếu gallery: true)
```

> **`report.html` của suite chỉ có bảng số, không có ảnh.** Muốn xem screenshot + câu hỏi +
> prediction, mở `galleries/<model>/gallery.html` (hoặc `galleries/all/` khi `combine: consensus`).
> Bật bằng `gallery: true` trong config hoặc `--gallery`; xem **4A.5**.

**Lưu ý:** `runs > 1` phải đi với `temperature > 0`, nếu không các run gần như giống hệt
(greedy) và vote vô nghĩa — suite sẽ cảnh báo. `resume: true` giữ các run đã xong; đổi
prompt/model/sampling thì dùng `--no-resume` (hoặc xoá folder run tương ứng). Muốn **thêm
model mới vào gallery cũ** mà không chạy lại model đã có, xem **4A.4**.

#### 4A.3. Groq free tier + so sánh nhiều model trong một suite (11/12/2026)

**Key & env.** Code đọc key qua biến OpenAI-compatible; suite có thể trỏ **từng model** tới
một biến env khác nhau. Tạo `.env` ở repo root (đã gitignore):

```bash
GROQ_API_KEY=gsk_...
# nếu so thêm OpenAI:
# OPENAI_API_KEY=sk-...
```

Chạy kèm `--env-file .env`:

```bash
uv sync --extra api
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --open
```

**Groq free (12/2026):** chỉ `qwen/qwen3.8-27b` đọc ảnh; `openai/gpt-oss-120b` và
`openai/gpt-oss-20b` là text-only. Giới hạn free: 30 req/phút, 1.000 req/ngày,
8K token/phút, 200K token/ngày; 1 ảnh ≈ 2.048 input token, tối đa 3 ảnh/request. Vì vậy
preset để `per_type: 2`, `runs: 1`; đừng chạy full 120 row × 3 run trên free tier.

`gpt-oss` là **reasoning model**: phải dùng `max_completion_tokens` (`completion_tokens:
true`) và `max_new_tokens` đủ lớn (preset: 2048), nếu không nó tiêu hết token vào
reasoning và trả `content` rỗng → gallery báo `prediction: 0/12`. Preset cũng đặt
`reasoning_effort: low` + `include_reasoning: false`.

**So sánh nhiều model khác condition/provider.** `configs/bench_suite_groq.yaml` dùng
`model_options` để mỗi model có `with_image`, `prompt`, `base_url`, `api_key_env` riêng:

```yaml
models:
  - api/qwen/qwen3.8-27b          # vision
  - api/openai/gpt-oss-120b       # text-only
  - api/openai/gpt-oss-20b        # text-only

model_options:
  api/qwen/qwen3.8-27b:
    with_image: true
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
  api/openai/gpt-oss-120b:
    with_image: false
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
```

Thêm một model OpenAI vào **cùng** suite:

```yaml
models:
  - api/gpt-4o-mini
model_options:
  api/gpt-4o-mini:
    with_image: true
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
```

`model_options` ghi đè `with_image`/`prompt` toàn cục; `base_url`/`api_key_env` chỉ áp cho
backend `api/`. Các model vẫn dùng chung `runs`, `temperature`, `top_p`, `seed`.

> **Đọc report cho đúng:** khi các model chạy **condition khác nhau** (vision vs text-only),
> so sánh ở bảng per-model (và cột `with_image` trong `suite.json`/`metrics.json`), đừng lấy
> dòng `ALL (consensus)` làm điểm của một model. Consensus/self-consistency chỉ có nghĩa khi
> mọi model cùng condition — khi đó đổi `combine: consensus` trong config.

#### 4A.4. Cập nhật gallery dần, không ghi đè model đã đánh giá (11/12/2026)

Mặc định mỗi lần chạy suite sẽ ghi đè `suite.json` / `manifest.json` / `report.html` bằng
đúng các model trong config. Muốn **giữ model cũ và chỉ thêm model mới**:

1. Đặt `merge: true` trong config (hoặc thêm `--merge` khi chạy).
   `configs/bench_suite_groq.yaml` đã bật sẵn.
2. Giữ nguyên `out_dir` cũ, thêm model mới vào `models:`.
3. Chạy lại:

```bash
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --merge --open
```

Suite sẽ:
- giữ nguyên kết quả của các model đã có trong gallery;
- chỉ gọi model **chưa** có;
- merge vào `manifest.json` và rebuild `report.html` / `report.csv` với đủ model.

Ví dụ: gallery đang có `qwen3.8-27b`, bạn thêm `api/openai/gpt-oss-120b` vào `models:` rồi
chạy lại — chỉ gpt-oss được đánh giá, qwen vẫn giữ nguyên.

**Đổi condition của một model đã có.** Ví dụ model trước chạy text-only, giờ muốn cho nó
thấy screenshot: sửa `model_options` của model đó thành `with_image: true`, rồi rerun **chỉ
model đó** bằng `--replace-model` (bắt buộc đi với `--merge`):

```bash
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --merge \
  --replace-model api/qwen/qwen3.8-27b --open
```

`--replace-model` xóa kết quả cũ của model khỏi manifest/report, chạy lại model đó với
setting hiện tại, và giữ nguyên các model khác. Model phải có trong `models:`. Nếu model
**không hỗ trợ ảnh** (gpt-oss), rerun với `with_image: true` cũng vô ích — nó vẫn là baseline
text-only.

> Gallery chỉ hiển thị prediction **đã có**; nó không đưa ảnh vào model. Nếu run trước là
> text-only, ảnh trong gallery chỉ để tham chiếu và panel sẽ ghi `text-only`. Muốn model thực
> sự dùng ảnh, phải rerun với `with_image: true` (xem 4A.5).

**Lưu ý:**
- `--no-merge` để chạy lại từ đầu (ghi đè gallery).
- Row set phải giống hệt (`split` / `types` / `per_type` / `limit`); nếu khác, suite báo lỗi
  để tránh so sánh lệch.
- Merge đang khóa theo **tên model**. Muốn thêm cùng một model với condition khác
  (vision vs text-only, prompt v1 vs v2), dùng `--replace-model` (nếu thay thế) hoặc
  `out_dir` khác (nếu muốn giữ cả hai để so sánh).

#### 4A.5. Xem ảnh của suite — report vs gallery (12/12/2026)

`report.html` của suite là **báo cáo số** (leaderboard, per-type, agreement, disagreements),
không nhúng ảnh. Ảnh nằm ở gallery riêng, sinh từ chính `predictions.jsonl` của suite:

```bash
# suite tự sinh gallery khi chạy (config mẫu đã bật gallery: true)
uv run m2w-bench-suite --config configs/bench_suite_groq.yaml --open

# đã có output cũ, chỉ muốn sinh lại gallery — KHÔNG chạy lại model
uv run m2w-bench-report --out-dir outputs/bench_suite/groq_free \
  --gallery --gallery-per-type 3 --pdf --open
```

- Mỗi model → `galleries/<model>/gallery.html` (dùng run mới nhất; nếu `combine: consensus`
  thì dùng prediction self-consistency của model đó).
- `combine: consensus` → thêm `galleries/all/gallery.html` cho cross-model consensus.
- `--gallery-per-type` (mặc định 3, `0` = tất cả) giới hạn số row mỗi type; gallery chỉ chứa
  các row **đã được đánh giá**, không lẫn row ngoài suite.
- Ảnh crop + full được copy vào `galleries/<...>/images/`, nên mở `gallery.html` là xem được
  ngay, không phụ thuộc `data/`.
- `--pdf` → thêm `report.pdf` (bảng số) + `report_full.pdf` (bảng số + mọi gallery).
- `--gallery-pdf` → chỉ thêm `galleries/<model>/gallery.pdf` lẻ từng model.
- `--no-gallery` để tắt khi không cần ảnh.

> **Gallery không thay đổi input của model.** Nếu run là text-only (`with_image: false`),
> ảnh trong gallery chỉ để người xem tham chiếu; model không hề thấy ảnh. Panel model sẽ ghi
> `text-only`. Muốn model dùng ảnh, rerun với `with_image: true` (xem 4A.4, `--replace-model`).

#### 4A.6. Runbook: chạy lại + xuất báo cáo (12/12/2026)

**0. Chuẩn bị một lần**

```bash
# .env ở repo root, không commit
GROQ_API_KEY=gsk_...

uv sync --extra api
```

**A. Chỉ xuất lại báo cáo từ kết quả đã có — không chạy model**

Dùng khi predictions cũ vẫn ổn, chỉ muốn rebuild report/gallery:

```bash
uv run m2w-bench-report --out-dir outputs/bench_suite/groq_free \
  --gallery --gallery-per-type 3 --pdf --open
```

Output:
- `report.html` — bảng số, mở trực tiếp.
- `report.pdf` — bản PDF của bảng số.
- `report_full.pdf` — **PDF tổng**: bảng số + gallery của tất cả model.
- `report.md`, `report.csv` — để dán vào tài liệu/spreadsheet.
- `galleries/<model>/gallery.html` + `gallery.pdf` — ảnh + câu hỏi + prediction.
- `galleries/all/` nếu `combine: consensus`.

> Chỉ muốn PDF bảng số, không cần ảnh: bỏ `--gallery`, giữ `--pdf`.
> `--gallery-pdf` chỉ xuất PDF lẻ từng model, không gộp.

**B. Rerun qwen với ảnh, giữ nguyên model khác**

Chỉ dùng khi qwen trước đó chạy **text-only** (hoặc muốn đổi prompt/sampling của riêng nó).
Kiểm tra `model_options.api/qwen/qwen3.8-27b.with_image: true` trong config, rồi:

```bash
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --merge \
  --replace-model api/qwen/qwen3.8-27b \
  --gallery --gallery-per-type 3 --pdf --open
```

- Chỉ qwen được gọi lại; gpt-oss giữ nguyên.
- `gpt-oss` là text-only, không rerun với ảnh (vô ích).
- Nếu qwen **đã** có ảnh rồi, bỏ `--replace-model`, chỉ cần chạy lại lệnh A.

**C. Rerun toàn bộ (ghi đè report cũ)**

```bash
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --no-merge \
  --gallery --gallery-per-type 3 --pdf --open
```

**D. Gửi báo cáo**

- **Một file PDF tổng**: `report_full.pdf` (bảng số + gallery mọi model) khi chạy
  `--gallery --pdf`.
- Chỉ bảng số: `report.pdf`.
- HTML self-contained: `report.html`; gallery lẻ: `galleries/<model>/gallery.html`
  (ảnh đã copy vào `galleries/<model>/images/`, không phụ thuộc `data/`).
- Nén cả folder để gửi:

```powershell
Compress-Archive -Path outputs/bench_suite/groq_free/* `
  -DestinationPath outputs/groq_free_report.zip -Force
```

**Checklist trước khi gửi**

- `report.html` → bảng **Models** có cột screenshot `yes/no` đúng condition.
- `galleries/<model>/gallery.html` → panel model ghi `có ảnh` hoặc `text-only`.
- `manifest.json` → mỗi run có `settings.with_image`.
- `report.csv` → mở được bằng Excel/Sheets.
- `report_full.pdf` mở được và có đủ section model.

**Text-only model trả về rỗng / `prediction: 0/12`**

`gpt-oss` là **reasoning model**: nó tiêu token vào reasoning trước khi trả `content`.
Nếu `max_new_tokens` quá thấp, `content` rỗng dù request thành công. Config Groq đã sửa:

```yaml
max_new_tokens: 2048
model_options:
  api/openai/gpt-oss-20b:
    completion_tokens: true          # dùng max_completion_tokens
    extra_body:
      reasoning_effort: low
      include_reasoning: false
```

Backend giờ **raise lỗi `empty response`** thay vì ghi prediction rỗng, nên không còn
âm thầm ra 0/12. Rerun riêng hai model text-only:

```bash
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --merge \
  --replace-model api/openai/gpt-oss-120b \
  --replace-model api/openai/gpt-oss-20b \
  --gallery --pdf --open
```

Nếu vẫn rỗng: tăng `max_new_tokens` lên 4096, giảm `reasoning_effort` (đã là `low`),
hoặc kiểm tra log request/response.

**Qwen lặp lại y câu hỏi mẫu?**

Prompt v2 **không chứa gold question** và **không chèn câu hỏi mẫu**. Nó chỉ mô tả loại
câu hỏi + answer contract. Nếu qwen ra trùng gold, thường là vì gold dùng đúng template
chuẩn (“Which section ...?”), không phải leak từ prompt. Đã thêm rule:

- không copy wording của answer contract / example;
- đổi opening và phrasing giữa các row.

Kiểm tra nhanh prompt không chứa gold:

```bash
uv run --no-sync python -c "import json; from pathlib import Path; from mind2web_vqg.treevqg.bench_eval import build_prompt; rows=[json.loads(l) for l in Path('data/processed/bench/v1/test_task/examples.jsonl').open(encoding='utf-8')]; print('gold in prompt:', sum(1 for r in rows if r.get('question') and r['question'] in build_prompt(r)))"
```

Nếu vẫn lặp: tăng `temperature` (0.7), kiểm tra `prompt_version` trong manifest là `v2`,
và xem `prompt.txt`/`metrics.json` của run.

#### 4A.7. Chạy prompt v2 với Qwen2.5-VL local + Groq API (12/12/2026)

Đây là runbook mới nhất khi muốn **so prompt v2** giữa model local và API. Prompt v2 đã là
mặc định, nhưng cứ ghi `--prompt v2` để manifest ghi rõ.

**Chuẩn bị một lần**

```powershell
# cài cả local VLM và OpenAI-compatible client
uv sync --extra vlm --extra api

# .env ở repo root (không commit): GROQ_API_KEY=gsk_...
# tải Qwen2.5-VL-7B (~16 GB), bỏ qua nếu đã có cache
uv run --no-sync python -m mind2web_vqg.models.download Qwen/Qwen2.5-VL-7B-Instruct
```

**Cách 1 — một suite gồm Qwen2.5-VL local + 3 model Groq (khuyến nghị)**

Config mới: `configs/bench_suite_qwen_groq.yaml`.

```powershell
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite `
  --config configs/bench_suite_qwen_groq.yaml --open
```

- 4 model × 12 row: Qwen2.5-VL local (ảnh), Groq qwen3.8-27b (ảnh), 2 gpt-oss (text-only).
- `combine: none` vì condition khác nhau → đọc bảng per-model, đừng lấy dòng `ALL`.
- Output: `outputs/bench_suite/qwen25vl_groq_v2/` với `report.html`, `report.pdf`,
  `report_full.pdf`, `galleries/<model>/gallery.html`.
- `out_dir` mới nên không đụng kết quả cũ. Đổi prompt/config thì dùng `out_dir` mới hoặc
  `--no-resume`; đừng trộn run v1/v2 trong cùng folder.

**Chạy lại toàn bộ model, không skip row cũ**

```powershell
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite --config configs/bench_suite_qwen_groq.yaml --out-dir outputs/bench_suite/qwen25vl_groq_v2_rerun --no-resume --open
```

Dùng `out_dir` mới để không lẫn prediction cũ. Nếu muốn ghi đè đúng folder cũ, bỏ
`--out-dir` và giữ `--no-resume` — nhưng nên dùng folder mới cho sạch report.

**Cách 2 — chỉ Qwen2.5-VL local**

```powershell
uv run --no-sync python -m mind2web_vqg.treevqg.suite `
  --model vlm/Qwen/Qwen2.5-VL-7B-Instruct `
  --prompt v2 --with-image --per-type 3 --runs 1 `
  --out-dir outputs/bench_suite/qwen25vl_v2 `
  --gallery --pdf --open
```

**Cách 3 — chỉ Groq API (3 model như preset)**

```powershell
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite `
  --config configs/bench_suite_groq.yaml `
  --prompt v2 --per-type 2 --runs 1 `
  --out-dir outputs/bench_suite/groq_v2 `
  --gallery --pdf --open
```

**Nếu lỗi**

- `GROQ_API_KEY` chưa set → tạo `.env`, chạy với `--env-file .env`.
- Groq 429/TPM → giảm `--per-type 1`, giữ `--runs 1`, chạy lại; `resume` giữ row đã xong.
- gpt-oss trả `empty response` → tăng `max_new_tokens` lên 4096; preset đã dùng
  `max_completion_tokens` + `reasoning_effort: low`.
- Qwen local OOM → giảm `--max-pixels` (ví dụ `--max-pixels 1000000`) hoặc dùng máy nhiều
  VRAM hơn; `--load-in-4bit` chỉ dùng khi đã cài `bitsandbytes`.
- Chỉ muốn rebuild PDF/gallery từ output đã có, không chạy lại model:

```powershell
uv run m2w-bench-report --out-dir outputs/bench_suite/qwen25vl_groq_v2 `
  --gallery --pdf --open
```

#### 4B. Answerer + baseline (**chưa có code — việc tiếp theo sau 4A qua gate**)

**File cần tạo:** `src/mind2web_vqg/treevqg/bench_answer.py` (interface đồng bộ với `bench_eval.py`):

```bash
uv run --no-sync python -m mind2web_vqg.treevqg.bench_answer --split test_task --model api/gpt-4o-mini --dry-run
uv run --no-sync python -m mind2web_vqg.treevqg.bench_answer --split test_task --model api/gpt-4o-mini               # A1: text-only
uv run --no-sync python -m mind2web_vqg.treevqg.bench_answer --split test_task --model api/gpt-4o-mini --with-image  # A2: text + ảnh raw
```

Thiết kế đề xuất:

```python
# input: một row của bench — dùng row["input"] (không có cây, không có *)
prompt = row["input"] + "\n\nAnswer with one short phrase. Do not explain."

# 2 điều kiện answerer, cùng một model
model.generate(prompt, image=None)        # A1: text-only
model.generate(prompt, image=row["image"])  # A2: text + ảnh raw
```

> **Ngoại lệ `consequence`:** đáp án lấy từ trạng thái `t+1`, nên answerer chỉ có ảnh hiện
> tại sẽ không trả lời được. Dùng thêm ảnh/trạng thái `t+1` (condition trajectory) hoặc
> human/trajectory judge; đừng trộn vào accuracy của ảnh đơn.

Chấm theo type (đừng dùng một metric chung):

| Type | Metric |
| --- | --- |
| `target_label` | normalized exact match + token F1 |
| `target_region` | exact match |
| `container_membership` | exact match sau normalize; partial = chứa nhau |
| `sibling_disambiguation` | chọn đúng **candidate index**, không so chuỗi |
| `absence` | **balanced accuracy** |
| `consequence` | accuracy 4 lớp + confusion matrix |

**Output mong đợi:**

```
outputs/bench_v1_eval/<model>/text_only/{predictions.jsonl,metrics.json}
outputs/bench_v1_eval/<model>/with_image/{predictions.jsonl,metrics.json}
```

`metrics.json` phải có bảng `type × {accuracy, Δ(acc)}`, trong đó
`Δ(acc) = with_image − text_only`.

**Gate:** `Δ(acc) > 0` ở **≥ 3 type tree**. Nếu `Δ ≈ 0`, giả thuyết "cần màn hình" sai —
dừng, viết lại proposal, đừng scale.

> Không cần sửa `treevqg/evaluate.py`. Model interface
> `QuestionGenerator.generate(prompt, image=None)` đã hỗ trợ text-only; chỉ cần module
> mới gọi đúng.

#### 4C. Model matrix + condition

Chạy cùng một bảng condition cho mọi model. Không so sánh model khác condition.

| ID | Condition | Input | Mục đích | Tính là model? |
| --- | --- | --- | --- | --- |
| B0 | Text-only | tree outline | baseline ngôn ngữ | ✅ |
| B1 | VLM tree+image, prompt v1 | tree + ảnh raw | baseline đa phương thức | ✅ |
| B2 | VLM tree+image, prompt v2 (**mặc định**) | tree + ảnh raw | sửa prompt contamination | ✅ |
| B3 | VLM + blueprint non-oracle | plan từ tree + ảnh raw | đo structured prompting | ✅ baseline |
| B4 | Oracle blueprint | plan từ gold referents | upper bound/chẩn đoán | ❌ không so sánh |
| G0 | Gold question | — | reference | ❌ reference |

**Ngân sách tối thiểu:** 3 model × 2 condition (B1/B2), chạy 30 row trước, sau đó 120 row.
Groq free: `qwen3.8-27b` là vision (B1/B2), `gpt-oss-120b/20b` là text-only (B0) — có thể
chạy chung một suite nhờ `model_options` (xem 4A.3), nhưng chỉ so trong cùng condition.

**Gate:** đủ prediction cho ≥ 3 model × 2 condition; lưu `config.json` + `prompt.txt` +
`predictions.jsonl` + `metrics.json` cho từng run.

> **Suite chạy hộ ma trận này:** `with_image` + `prompt` là mặc định toàn cục, nhưng
> `model_options` cho phép **mỗi model một condition** (xem 4A.3). Vì vậy có thể so
> B0/B1/B2 trong **một** suite: đặt `with_image`/`prompt` riêng cho từng model. Khi các
> model khác condition, đọc bảng per-model; chỉ bật `combine: consensus` khi mọi model
> cùng condition.

#### 4D. Validator + metric mới

Không chấm chỉ bằng `shape`/`leak`. Tối thiểu thêm:

| Metric | Ý nghĩa | Mục tiêu |
| --- | --- | ---: |
| `placeholder_rate` | còn `*`, `marked`, `this control` | **0** |
| `anchor_mention` | câu nêu đúng anchor label/role | ≥ 0.90 |
| `self_contained` | trả lời được chỉ với ảnh raw + task | ≥ 0.90 |
| `descriptor_leak` | câu chứa container/section/region đáp án | **0** |
| `answer_match` | answerer trả lời đúng gold | ≥ 0.70 |
| `human_pass` | 2 annotator chấm rubric | ≥ 0.75 |

Chi tiết định nghĩa, rule theo type và cách chấm `answer_match`:
[`benchmark-only-plan.md#6-metric`](benchmark-only-plan.md#6-metric).

---

### Bước 5 — Human validation

**Mẫu:** 100 row, stratified 6 type (≈ 16–17/type), lấy từ `v0` sau khi freeze (bước 6)
hoặc từ v1 nếu chưa freeze.

**2 người chấm độc lập**, mỗi row 5 câu nhị phân. Chỉ dùng **ảnh raw + task + câu hỏi**;
không đưa tree, không đưa ảnh annotated.

| Tiêu chí | Câu hỏi cho người chấm |
| --- | --- |
| `type_ok` | Câu hỏi có đúng loại đã ghi trong `type`? |
| `anchor_ok` | Có nêu đúng anchor/container/sibling set không? |
| `self_contained` | Chỉ nhìn ảnh raw + task, có hiểu câu hỏi không? |
| `no_leak` | Có lộ đáp án/descriptor không? |
| `answerable` | Nhìn ảnh + câu hỏi, có trả lời đúng gold không? |

`unique` (đáp án vàng có duy nhất không) vẫn nên chấm riêng khi audit dataset, nhưng không
gộp vào pass rate của model.

**Output:** `outputs/bench_v1_human/<annotator>.csv` + `agreement.md` (Cohen's κ cho từng
tiêu chí, pass rate theo type).

**Gate:** pass rate ≥ 0.70 mỗi type; κ ≥ 0.60. Nếu κ thấp, sửa **hướng dẫn chấm** trước khi
kết luận dữ liệu xấu.

---

### Bước 6 — Freeze v0

Sau bước này **không sửa** generator/template/prompt cho tới khi report xong.

1. Copy `bench/v1/<split>` → `bench/v0/<split>`.
2. Viết `manifest.json`: version, ngày, git commit, `sha256` của `examples.jsonl`, danh
   sách file ảnh đã dùng, tham số build (`per_type`, `seed`, guard version).
3. Lưu kèm `prompt.txt`, `config.json`, `predictions.jsonl`, `metrics.json` của từng run.
4. Viết `dataset_card.md`: nguồn, license, số row theo type, leak, hạn chế đã biết.
5. Ghi rõ trong README: "v0 đóng băng ngày …, mọi thay đổi phải là v1".

**Gate:** build lại từ manifest cho ra đúng `sha256`; run lại từ `config.json` cho ra cùng
số row và cùng prompt.

---

### Bước 7 — Mở rộng split (đang bị chặn)

Ba split còn lại **chưa có screenshot**:

```bash
# kiểm tra nhanh
uv run --no-sync python -c "from pathlib import Path;p=Path('data/processed/multimodal/train/images');print(p, len(list(p.glob('*.jpg'))) if p.exists() else 'missing')"
```

Nếu rỗng: phải export ảnh trước. Ước lượng dung lượng lớn (hàng nghìn ảnh full-page).
**Không** làm bước này trước khi bước 4 qua gate.

> **Vì repo chỉ benchmark, không train:** nếu mở rộng để tăng độ phủ, ưu tiên
> `test_website` và `test_domain` (đánh giá generalization), không cần export `train`.
> Chỉ export `train` khi quay lại method track.

---

### Bước 8 — Bảng và hình cho report/paper

| Bảng | Nội dung | Lấy từ |
| --- | --- | --- |
| T1 | type × n × website × answer source | `stats.json` |
| T2 | type × leak (input / question / condition) | `stats.json` |
| T3 | type × model × condition (B0–B3) | `metrics.json` bước 4 |
| T4 | human validation + κ | bước 5 |
| T5 | đa dạng câu hỏi (skeleton share / self-BLEU) | `audit.py` |
| T6 | confusion matrix `consequence` | bước 4 |
| T7 | answerability: type × model × answerer | `bench_answer` |
| T8 | placeholder / anchor / self-contained / leak | validator + bước 4 |

Hình: (1) pipeline, (2) grid 6 ảnh mỗi type một ví dụ, (3) confusion matrix.

---

## 3. Bản đồ file

### 3.1 Entry point (chạy bằng `python -m ...`)

| File | Module | Làm gì | Khi nào sửa |
| --- | --- | --- | --- |
| `treevqg/bench.py` | `...treevqg.bench` | **Bench v1**: 6 generator, guard, sampling, 2 view (`condition`/`input`), leak | Thêm/sửa type, đổi guard, đổi sampling |
| `treevqg/visualize.py` | `...treevqg.visualize` | Gallery HTML tổng quát (crop mặc định, `--full`, `--pdf`, `--predictions`, `--metrics`), Donut/Histogram/Heatmap, 3 view modes, Lightbox, Dark mode, print summary | Đổi giao diện, thêm biểu đồ/chip |
| `treevqg/bench_eval.py` | `...treevqg.bench_eval` | **Generator runner**: Qwen/API sinh câu hỏi từ `condition`, chấm theo type, resume theo `id`; prompt v1/v2 | Đổi prompt per type (`TYPE_PROMPTS`), đổi metric |
| `treevqg/suite.py` | `...treevqg.suite` | **Suite**: nhiều model × nhiều run, `model_options`, self-consistency + cross-model consensus, merge gallery, report HTML/MD/CSV | Đổi cách vote/merge, thêm cột report |
| `treevqg/build.py` | `...treevqg.build` | Builder **cũ** cho L1/L2/L3 | Chỉ khi làm lại baseline 3 tầng |
| `treevqg/audit.py` | `...treevqg.audit` | Audit L1–L3: leak, skeleton, warning | Đổi tiêu chí audit |
| `treevqg/evaluate.py` | `...treevqg.evaluate` | Eval **sinh câu hỏi** (BLEU/ROUGE) cho L1–L3 | Không dùng cho bench |
| `treevqg/clarify.py` | `...treevqg.clarify` | H2 — clarification dataset | Track riêng |
| `treevqg/clarify_audit.py` | `...treevqg.clarify_audit` | Audit H2 | Track riêng |
| `treevqg/clarify_metrics.py` | `...treevqg.clarify_metrics` | Ask-F1, option recall, info gain | Track riêng |
| `data/multimodal.py` | `...data.multimodal` | Export screenshot + metadata từ parquet | Đổi kích thước/quality ảnh |
| `data/vqg.py` | `...data.vqg` | VQG phẳng (baseline cũ) + `load_exported` | Cẩn thận: `bench.py` import `load_exported` |
| `data/swift.py` | `...data.swift` | Export sang ms-swift SFT format | Khi train |
| `train.py` | `...train` | Fine-tune ms-swift (LoRA/QLoRA) | Khi train |

### 3.2 Lõi pipeline (bench dùng)

| File | Vai trò | Hàm/khái niệm chính | Khi nào sửa |
| --- | --- | --- | --- |
| `treevqg/schema.py` | Kiểu dữ liệu cây | `UiNode`, `UiTree`, `label()`, `subtree()`, `path()`, `outline()`, `pruned()` | Rất ít; đổi schema là breaking |
| `treevqg/parse.py` | HTML → cây | `parse_html`, `apply_candidate_metadata`, `target_from_candidates`, `tree_stats` | Parser bỏ sót node/bbox, target match sai |
| `treevqg/roles.py` | Tag/attr → từ người dùng | `element_role`, `is_interactive`, `is_container` | Nhận sai section/control |
| `treevqg/levels.py` | Chọn anchor L1/L2/L3 | `select_anchors`, `target_node` | Chỉ cho pipeline 3 tầng |
| `treevqg/templates.py` | Câu hỏi L1–L3 + `LevelContext`, `region_label` | `question_for_level`, `build_input` | **Không sửa sau freeze**; bench dùng `region_label`/`LevelContext` |
| `treevqg/io.py` | JSONL helper | `read_jsonl`, `write_jsonl`, `write_json` | Hiếm |

### 3.3 Data layer

| File | Vai trò |
| --- | --- |
| `data/load.py` | Đọc split raw (`iter_split`) |
| `data/download.py` | Tải Mind2Web raw |
| `data/download_multimodal.py` | Tải screenshot Multimodal-Mind2Web |
| `data/prepare.py` | Định nghĩa task VQG phẳng ban đầu |
| `data/render_html.py` | Render HTML → PNG để kiểm tra bằng mắt |

### 3.4 Model & metric

| File | Vai trò | Ghi chú |
| --- | --- | --- |
| `models/base.py` | Interface `QuestionGenerator.generate(prompt, image=None)` | Runner mới sẽ dùng |
| `models/__init__.py` | `build_model("api/…", "hf/…", "vlm/…")` | Chọn backend |
| `models/api.py` | Gọi OpenAI-compatible API | `image=None` = text-only |
| `models/vlm.py` | Qwen-VL local | Cần `hf-cache` |
| `metrics.py` | BLEU-4 / ROUGE-L / chrF / answerability | Cho pipeline cũ, **không** cho bench |
| `report.py` | Báo cáo eval cũ | Tham khảo format |

### 3.5 Hạ tầng & cấu hình

| File | Vai trò |
| --- | --- |
| `paths.py` | `DATA_DIR`, `PROCESSED_DIR`, `OUTPUT_DIR`, `HF_CACHE_DIR`; env override |
| `config.py` | Đọc YAML (không hydra) |
| `cli.py` | `ensure_utf8()` — bắt buộc cho console Windows |
| `pyproject.toml` | Khai báo `[project.scripts]`; thêm script mới thì thêm ở đây |
| `configs/bench_suite.yaml` | Suite config: model, `model_options`, `runs`, sampling, `combine`, `merge`, `replace_models`, `gallery` |
| `configs/bench_suite_groq.yaml` | Preset Groq free: 1 vision + 2 text-only, `merge: true` để cộng dồn gallery |
| `configs/bench_suite_qwen_groq.yaml` | Prompt v2: Qwen2.5-VL local + 3 model Groq, `out_dir` mới, `--pdf` |
| `configs/train_swift.yaml` | QLoRA config (chưa chạy) |

### 3.6 Test

| File | Bao phủ |
| --- | --- |
| `tests/test_bench.py` | 11 test: 6 generator, sampling, 2 view, leak flag, focus block trong `condition` |
| `tests/test_bench_eval.py` | 26 test: prompt v1/v2, token F1/ROUGE-L, answer match, resume + stale metadata, dry-run (fake model, no GPU) |
| `tests/test_suite.py` | 28 test: config/`model_options`, consensus/medoid, self-consistency, report + rebuild, merge/replace model, gallery/PDF (fake model) |
| `tests/test_api_backend.py` | 3 test: `max_completion_tokens`, `max_tokens`, lỗi empty response của reasoning model |
| `tests/test_visualize.py` | 2 test: gallery + `--predictions` + `metrics.json`, schema L1–L3 không ảnh |
| `tests/test_treevqg.py` | Parser, levels, template, builder |
| `tests/test_clarify.py` | H2 dataset + metric |
| `tests/test_swift.py` | Export ms-swift |
| `tests/test_multimodal.py` | Export ảnh |

Chạy: `uv run --no-sync pytest -q`. Thêm type mới **phải** thêm test sinh được + test trả
`None`.

### 3.7 Tài liệu

| File | Nội dung | Đọc khi |
| --- | --- | --- |
| `start-here.md` | file này | đầu tiên |
| `benchmark-only-plan.md` | **kế hoạch benchmark-only chi tiết, không train** | trước khi sửa prompt/metric |
| `bench-demo-3-review.md` | review 30 mẫu Qwen, lỗi prompt/metric | khi sửa generator |
| `proposal-v1.md` | hướng làm hiện hành | trước khi sửa thiết kế |
| `bench-v1.md` | CLI, schema, prompt v1/v2, suite + consensus, kết quả | khi chạy script |
| `directions.md` | so sánh 3 hướng, plan 100 mẫu | khi bàn với advisor |
| `novelty-check.md` | query bank, prior art | trước khi viết novelty |
| `related-work.md` | literature map | khi viết related work |
| `clarify.md` | H2 | nếu quay lại H2 |
| `h1-h2-guide.md` | H1 vs H2, số liệu cũ | tham khảo |
| `proposal.md` | proposal gốc từ PDF | tra nguồn |
| `plan/*.md` | kế hoạch chi tiết ngày 1–14 | **lưu ý: checkbox đã cũ** |

---

## 4. Output nằm ở đâu

```
data/processed/
├── multimodal/<split>/          examples.jsonl + images/*.jpg     (nguồn)
├── treevqg/<split>/             L1–L3 cũ (3.755 dòng test_task)
├── clarify/<split>/             H2 (856 dòng)
└── bench/v1/<split>/            bench v1 (120 dòng test_task)   ← hướng hiện tại

outputs/
├── bench_v1_demo/               gallery.html + gallery.pdf + summary.md + images/ (annotated, chỉ review)
├── bench_eval/<run_id>/         generator: predictions.jsonl + metrics.json + report.md
│                                 + config.json + prompt.txt
├── bench_suite/<name>/          suite: report.html + report.md + report.csv
│                                 + manifest.json (cộng dồn khi merge: true)
│                                 + runs/<model>/<run>/ + consensus/{<model>,all}/
│                                 + galleries/<model|all>/gallery.html (ảnh, nếu gallery: true)
│                                 + gallery.pdf (nếu --gallery-pdf)
│                                 + report.pdf / report_full.pdf (nếu --pdf)
├── bench_v1_eval/<run_id>/      (sẽ có) answerer: text_only/ vs with_image/
├── bench_v1_human/              (sẽ có) CSV + agreement
└── treevqg_audit/               audit L1–L3
```

`data/` và `outputs/` **không commit**. Muốn chia sẻ gallery: nén cả folder
`outputs/bench_v1_demo/` (ảnh đã burn box, không phụ thuộc file ngoài) — nhưng **không dùng
ảnh annotated làm input eval**.

Với suite, `merge: true` (hoặc `--merge`) giữ nguyên `manifest.json` + kết quả model cũ và
chỉ thêm model mới; `report.html` / `report.md` / `report.csv` được rebuild với đủ model.
`--no-merge` mới là chạy lại từ đầu và ghi đè gallery.

Mỗi run nên có `run_id` dạng `<snapshot>-<condition>-<model>-<date>` và lưu `config.json`,
`prompt.txt` để tái lập. Xem [`benchmark-only-plan.md#9-tái-lập-và-lưu-artifact`](benchmark-only-plan.md#9-tái-lập-và-lưu-artifact).

---

## 5. Cheat sheet

```bash
# Kiểm tra
uv run --no-sync python -m mind2web_vqg.paths
uv run --no-sync pytest -q
uv run --no-sync ruff check src tests

# Build + xem (+ xuất PDF để gửi; ảnh crop mặc định, thêm --full nếu muốn full trước)
uv run --no-sync python -m mind2web_vqg.treevqg.bench --split test_task --limit 0 --per-type 20
uv run --no-sync python -m mind2web_vqg.treevqg.visualize \
  --examples data/processed/bench/v1/test_task/examples.jsonl \
  --out-dir outputs/bench_v1_demo --per-type 3 --pdf

# Chỉ một số type / thử nhanh
uv run --no-sync python -m mind2web_vqg.treevqg.bench --types consequence absence --per-type 5 --limit 200

# Generator (Qwen) — xem prompt rồi chạy, rồi visualize kết quả
uv run --no-sync python -m mind2web_vqg.treevqg.bench_eval --dry-run --types absence --per-type 1
uv run --no-sync python -m mind2web_vqg.treevqg.bench_eval --per-type 20 \
  --model vlm/Qwen/Qwen2.5-VL-7B-Instruct
uv run --no-sync python -m mind2web_vqg.treevqg.visualize \
  --examples data/processed/bench/v1/test_task/examples.jsonl \
  --predictions outputs/bench_eval/test_task/vlm_Qwen_Qwen2.5-VL-7B-Instruct/predictions.jsonl \
  --out-dir outputs/bench_eval_demo --per-type 5

# Suite: nhiều model × nhiều run -> self-consistency + consensus + report
uv run m2w-bench-suite --model api/gpt-4o-mini --model vlm/Qwen/Qwen2.5-VL-7B-Instruct \
  --runs 3 --temperature 0.7 --per-type 3 --open
uv run m2w-bench-suite --config configs/bench_suite.yaml --open
uv run m2w-bench-report --out-dir outputs/bench_suite/test_task --open   # rebuild, no model
# sinh gallery ảnh từ output cũ (không chạy lại model) + PDF tổng để gửi
uv run m2w-bench-report --out-dir outputs/bench_suite/test_task \
  --gallery --gallery-per-type 3 --pdf --open

# Groq free: qwen3.8-27b (vision) + gpt-oss (text-only) trong cùng một suite
uv sync --extra api
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --gallery --pdf --open

# Prompt v2: Qwen2.5-VL local + 3 model Groq trong một suite/report
uv sync --extra vlm --extra api
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_qwen_groq.yaml --open

# Thêm model mới vào gallery cũ, không chạy lại model đã có
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --merge --open

# Đổi condition (text-only -> ảnh) cho MỘT model, giữ các model khác
# (sửa model_options của model đó thành with_image: true trước)
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --merge \
  --replace-model api/qwen/qwen3.8-27b --open

# Chạy lại toàn bộ và ghi đè gallery
uv run --no-sync --env-file .env python -m mind2web_vqg.treevqg.suite \
  --config configs/bench_suite_groq.yaml --no-merge --open

# Answerer (sau khi có module)
uv run --no-sync python -m mind2web_vqg.treevqg.bench_answer --split test_task \
  --model api/gpt-4o-mini --with-image
```

| Muốn xem | Mở |
| --- | --- |
| Câu hỏi + ảnh + box + biểu đồ | `outputs/bench_v1_demo/gallery.html` |
| So sánh Gold vs Model trên ảnh | `outputs/bench_eval_demo/gallery.html` (chạy `--predictions`) |
| Số liệu leak theo type | `data/processed/bench/v1/test_task/stats.json` |
| Bảng tóm tắt demo | `outputs/bench_v1_demo/summary.md` |
| Điểm generator (Qwen) | `outputs/bench_eval/test_task/<model>/report.md` |
| So sánh nhiều model + consensus (bảng số) | `outputs/bench_suite/test_task/report.html` |
| Ảnh + câu hỏi + prediction của suite | `outputs/bench_suite/test_task/galleries/<model>/gallery.html` |
| Bản PDF tổng để gửi | `outputs/bench_suite/test_task/report_full.pdf` (bật `--pdf`) |
| PDF lẻ từng model | `.../galleries/<model>/gallery.pdf` (bật `--gallery-pdf`) |
| Kế hoạch benchmark-only | `docs/treevqg/benchmark-only-plan.md` |
| Review 30 mẫu Qwen | `docs/treevqg/bench-demo-3-review.md` |
| Thiết kế | `docs/treevqg/proposal-v1.md` |

---

## 6. Những điều **đừng** làm

1. **Đừng** đưa `condition` (cây có `*`) vào `input` của answerer. Mất tách biệt
   generator/answerer là mất benchmark.
2. **Đừng** chấm `sibling_disambiguation` bằng so chuỗi. Phải chấm **candidate index**.
3. **Đừng** dùng accuracy thô cho `absence`. Luôn balanced accuracy + per-class P/R.
4. **Đừng** scale lên 4 split trước khi `Δ(acc) > 0` ở bước 4.
5. **Đừng** sửa `templates.py` / guard sau khi freeze v0. Tạo v1.
6. **Đừng** tin checkbox trong `plan.md` — nhiều mục đã xong nhưng vẫn `[ ]`.
7. **Đừng** commit `data/` hoặc `outputs/`.
8. **Đừng** dùng `metrics.py` (BLEU/ROUGE) cho bench. Bench chấm **đáp án**, không chấm
   câu hỏi.
9. **Đừng** nhầm ba file `evaluate`:
   - `src/mind2web_vqg/evaluate.py` — pipeline phẳng cũ.
   - `src/mind2web_vqg/treevqg/evaluate.py` — eval sinh câu hỏi L1–L3.
   - `src/mind2web_vqg/treevqg/bench_eval.py` — **generator** của bench (đã có); **answerer**
     vẫn cần module mới.
10. **Đừng** quên `ensure_utf8()` khi thêm CLI mới — console Windows sẽ lỗi khi in tiếng Việt.
11. **Đừng** train/fine-tune hoặc đưa structural/vision encoder vào scope benchmark. Method
    track để nhánh riêng.
12. **Đừng** đưa gold answer vào prompt/blueprint generator dưới bất kỳ dạng nào. Blueprint
    chỉ được dùng tree/condition; dùng gold referents là oracle, không phải model.
13. **Đừng** dùng ảnh annotated cho generator/answerer/human. Chỉ dùng ảnh raw.
14. **Đừng** chấm chỉ bằng `shape`/`leak`. Phải có `placeholder_rate`, `anchor_mention`,
    `self_contained`, `descriptor_leak`, `answer_match`.
15. **Đừng** so sánh model khác condition/prompt. Một bảng chỉ so cùng input + cùng output
    contract.
16. **Đừng** chạy `runs > 1` với `temperature = 0`: các run gần như trùng nhau nên vote
    không có ý nghĩa (suite sẽ cảnh báo). Đặt `temperature` khoảng 0.5–0.8.
17. **Đừng** coi consensus là một condition mới. Consensus chỉ gộp các câu gần trùng **trong
    cùng condition**; không thay `prompt`/`--with-image`.
18. **Đừng** dùng `--no-merge` khi chỉ muốn **thêm** model mới — nó chạy lại tất cả và ghi
    đè gallery. Dùng `--merge` (hoặc `merge: true`).
19. **Đừng** merge hai lần chạy có row set khác nhau (`split`/`types`/`per_type`/`limit`).
    Suite sẽ báo lỗi; hãy dùng `out_dir` mới cho bộ row mới.
