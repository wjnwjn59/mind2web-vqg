# TreeVQG-Bench v1 — tài liệu script

Hai script mới:

| Script | Entry point | Việc |
| --- | --- | --- |
| `treevqg/bench.py` | `m2w-build-bench` | sinh 6 type câu hỏi, sample theo website, ghi `examples.jsonl` + `stats.json` |
| `treevqg/visualize.py` | `m2w-visualize-bench` | render gallery HTML: ảnh crop + box + câu hỏi + đáp án |

Thiết kế và lý do chọn type ở [`proposal-v1.md`](proposal-v1.md) §2–§4.

---

## 1. Chạy nhanh

```bash
# 1. Export screenshot (chỉ cần một lần cho mỗi split)
uv run python -m mind2web_vqg.data.multimodal --split test_task --limit 0

# 2. Sinh bench (mặc định 6 type × 20 câu)
uv run python -m mind2web_vqg.treevqg.bench --split test_task --limit 0 --per-type 20

# 3. Gallery để xem bằng mắt
uv run python -m mind2web_vqg.treevqg.visualize \
  --examples data/processed/bench/v1/test_task/examples.jsonl \
  --out-dir outputs/bench_v1_demo --per-type 3
```

Mở `outputs/bench_v1_demo/gallery.html` bằng trình duyệt.

> Có thể dùng entry point ngắn `m2w-build-bench` / `m2w-visualize-bench` nếu môi trường đã
> cài launcher (`uv sync`). Trong venv hiện tại các launcher `m2w-*` không có, nên tài liệu
> dùng `python -m` cho chắc.

### Tham số

| Flag | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--split` | `test_task` | split Multimodal-Mind2Web |
| `--limit` | `None` | số action đọc vào; `0` = cả split |
| `--types` | cả 6 | tập con, ví dụ `--types consequence absence` |
| `--per-type` | `20` | số câu mỗi type |
| `--max-per-website` | `2` | cap mỗi website mỗi vòng; tự nới nếu thiếu |
| `--html` | `cleaned` | `cleaned` (đã prune) hoặc `raw` |
| `--max-lines` | `60` | số dòng outline trong `condition` |
| `--seed` | `13` | seed shuffle trong từng website |
| `--out-dir` | `data/processed/bench/v1/<split>` | nơi ghi |

`visualize` có thêm `--out-dir`, `--types`, `--per-type`, `--max-total`, `--title`.

---

## 2. Output

```
data/processed/bench/v1/test_task/
├── examples.jsonl      # 120 row
└── stats.json          # counts + leakage + selection + skipped
outputs/bench_v1_demo/
├── gallery.html        # 18 card (3/type)
├── summary.md          # bảng leak theo type
└── images/*.jpg        # crop quanh referent, box đã burn vào ảnh
```

### 2.1 Schema một row

| Field | Kiểu | Ý nghĩa |
| --- | --- | --- |
| `id` | str | `<source_id>::<type>` |
| `type` | str | một trong 6 type |
| `input` | str | **view của answerer**: `Task: …` + `Question: …` (không cây, không ảnh) |
| `condition` | str | **view của generator**: instruction + task + `Structural evidence` + outline có `*` ở anchor |
| `question` / `target` | str | câu hỏi (hai field bằng nhau để `audit.py` dùng lại được) |
| `answer` | str | đáp án vàng |
| `image` | str | đường dẫn tuyệt đối tới JPEG |
| `source_size` | `[w,h]` | hệ toạ độ của bbox (DOM) |
| `image_size` | `[w,h]` | kích thước JPEG |
| `referents` | list | `{node, kind, tag, role, label, bbox, bbox_inferred, depth, line, path}` (`line`/`path` nuôi prompt v2) |
| `meta` | dict | `answer_source`, `requires_tree`, leak flags, website, task, `consequence_class`, `polarity`… |

`kind` của referent: `anchor` (node được hỏi), `container` (section đáp án),
`candidate` (distractor cùng label), `reference` (node đối chiếu trong câu hỏi).

### 2.2 `stats.json`

```jsonc
{
  "built": 120,
  "by_type": {
    "container_membership": {
      "n": 20,
      "websites": {"budget": 1, "...": 1},
      "answer_sources": {"screenshot": 20},
      "leak": {"answer_in_input": 0.05, "answer_in_question": 0.05, "answer_in_condition": 0.95},
      "requires_tree": true
    }
  },
  "selection": {"container_membership": {"available": 775, "selected": 20, "websites_available": 59}},
  "skipped": {"no_consequence": 1124, "no_sibling_disambiguation": 1067, "...": 0}
}
```

- `answer_in_input` — đáp án nằm trong `Task + Question` (view của answerer). **Đây là leak
  có ý nghĩa.**
- `answer_in_question` — đáp án nằm trong chính câu hỏi (bao gồm cả task được trích trong
  câu hỏi), nên thường bằng `answer_in_input` với type có nhúng task.
- `answer_in_condition` — đáp án nằm trong view của **generator**. Cao là bình thường.

---

## 3. Kết quả chạy 18/11/2026 (`test_task`, 1.338 action)

| Type | n | Website | Cần cây | Leak(input) | Nguồn nhãn | Available |
| --- | ---: | ---: | :---: | ---: | --- | ---: |
| `container_membership` | 20 | 20 | ✓ | 0.05 | screenshot | 775 |
| `sibling_disambiguation` | 20 | 20 | ✓ | 0.00 | screenshot | 89 |
| `absence` | 20 | 20 | ✓ | 0.05 | screenshot | 222 |
| `consequence` | 20 | 16 | ✓ | 0.00 | `trajectory:t+1` | 32 |
| `target_label` | 20 | 20 | ✗ | **0.35** | screenshot | 972 |
| `target_region` | 20 | 20 | ✗ | 0.00 | screenshot | 1.097 |

Phân bố phụ:

- `absence`: 7 `Yes` / 13 `No` (đã cân bằng một phần; metric phải dùng balanced accuracy).
- `consequence`: 8 `navigation`, 8 `submission`, 4 `transaction`.
- `sibling_disambiguation`: 11 câu phân biệt bằng **section**, 9 bằng **region**.

Điều đáng chú ý: `target_label` có leak 0.35, đúng như dự đoán "caption đổi thành câu
hỏi". Đây là lý do giữ nó làm control chứ không làm đóng góp.

---

## 4. Cách hoạt động của từng type

| Type | Điều kiện sinh | Guard chính |
| --- | --- | --- |
| `target_label` | anchor có label | `is_weak_label` |
| `target_region` | anchor có bbox | bbox phải nằm trong ảnh |
| `container_membership` | `_section(anchor)` có title | title không phải giá/khoảng cách/placeholder |
| `sibling_disambiguation` | `same_label_controls` ≥ 2 **và có bbox** | hai candidate phải khác descriptor |
| `absence` | section vàng + ít nhất một section anh em **không** chứa label | section phải có title dùng được |
| `consequence` | `t+1` tồn tại, op = `CLICK` | cụm xác nhận phải **mới** so với `t` |

`_section` chạy hai pass: (1) title thật (own/ARIA/heading), (2) container có label sạch.
Pass 2 tồn tại vì nhiều card trên web không có heading.

---

## 5. Gallery

Mỗi card gồm:

1. **Ảnh crop** quanh union các referent (pad 70px, tối thiểu 900×620) — box đã vẽ sẵn:
   - đỏ = anchor
   - xanh lá = container / section đáp án
   - cam = candidate cùng label
   - xanh dương = reference
2. **Chips**: type, website, `answer_source`, `tree-dependent`, leak flags, polarity/class.
3. **Q / A** — nguyên văn câu hỏi và đáp án vàng.
4. **`<details>`**: bảng referent + `condition` (outline cây mà generator thấy).

Box được **burn vào JPEG**, không phải overlay HTML — nên copy ảnh ra ngoài vẫn thấy.
Nếu node không có bbox, box lấy **union bbox của descendant** và ghi `bbox_inferred: true`.

---

## 6. Mở rộng một type mới

1. Viết hàm trong `bench.py`:

```python
def q_my_type(tree, target, context, *, image_size=None, current_html="", next_html="", op=""):
    ...
    return BenchQuestion(kind="my_type", question=..., answer=..., referents=[(target, "anchor")])
```

2. Thêm vào `TYPES`, `TYPE_DESCRIPTIONS`, `GENERATORS`, và `REQUIRES_TREE` (nếu đáp án là
   referent cấu trúc).
3. Thêm test trong `tests/test_bench.py`: có case sinh được **và** case trả `None`.
4. Chạy `uv run python -m mind2web_vqg.treevqg.bench --types my_type --per-type 5` để xem
   yield trước khi scale.

Không cần sửa `visualize.py`: nó đọc `referents` và `type` từ row.

---

## 7. Chạy model để sinh câu hỏi (`m2w-eval-bench`)

Bước này trả lời "model sinh câu hỏi tốt đến đâu": cho model đọc `condition`
(task + outline, tuỳ chọn thêm screenshot), ghi lại câu nó sinh, rồi chấm theo type.

```bash
# 0) phần VLM (conda: pip install -e '.[vlm]'; uv: uv sync --extra vlm)
uv sync --extra vlm

# 1) tải Qwen về $MIND2WEB_HF_CACHE/<namespace>_<repo>  (~16 GB cho 7B bf16)
uv run m2w-download-model Qwen/Qwen2.5-VL-7B-Instruct

# 2) xem prompt trước, không load model
uv run m2w-eval-bench --split test_task --types absence --per-type 1 --dry-run

# 3) chạy thật: 5 câu/type trước
uv run m2w-eval-bench --split test_task --per-type 5 \
  --model vlm/Qwen/Qwen2.5-VL-7B-Instruct
#   thêm --with-image    nếu muốn model nhìn cả screenshot (chậm + tốn VRAM hơn)
#   thêm --load-in-4bit  nếu card < 24 GB (cần bitsandbytes)

# 4) chạy tiếp: resume theo id, câu đã có không bị sinh lại
uv run m2w-eval-bench --split test_task --per-type 5 \
  --model vlm/Qwen/Qwen2.5-VL-7B-Instruct
```

Output:

```
outputs/bench_eval/test_task/vlm_Qwen_Qwen2.5-VL-7B-Instruct/
├── predictions.jsonl   # id, type, prediction, gold_question, gold_answer (flush từng dòng)
├── metrics.json        # totals / by_type / by_track / warnings
└── report.md           # bảng đọc nhanh + cảnh báo
```

| Cột | Nghĩa |
| --- | --- |
| `asks` | tỉ lệ output đúng là câu hỏi (có `?`). < 0.9 ⇒ run hỏng, không phải model yếu |
| `shape` | câu hỏi đúng *dạng* type yêu cầu (mở đầu yes/no, "which section", "what happens", "what text"…). Câu mơ hồ trượt cột này |
| `referent` | các referent được trích dẫn trong câu vàng (`"Continue"`, `"Hi,"`…) có xuất hiện trong câu sinh ra — tức là hỏi đúng thứ. `n/a` với `target_label` / `target_region` (câu vàng không nêu referent nào ngoài task) |
| `leak` | câu hỏi có chứa đáp án vàng — **càng thấp càng tốt**: câu hỏi đúng không được để lộ đáp án |
| `token F1` / `ROUGE-L` | trùng từ với câu hỏi mẫu; thấp là bình thường với zero-shot, dùng để so regression |

`by_track` tách `tree_yes` (container / sibling / absence / consequence) khỏi `tree_no`
(target_label / target_region) — chênh lệch giữa hai nhóm là bằng chứng cho luận điểm
"câu hỏi cần cấu trúc thì caption model không làm được".

> Với `absence`, dấu `*` nằm trên **section** (vì câu hỏi yes/no hỏi về section), còn
> control được nêu riêng ở dòng `Control to ask about:` — control có thể nằm trong section
> đó (row "Yes") nên sẽ bị cắt khỏi outline nếu chỉ dựa vào `*`.
> Nếu `examples.jsonl` được build trước thay đổi này thì rebuild:
> `uv run m2w-build-bench --split test_task --per-type 20`.

Flag đáng nhớ:

| Flag | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--model` | `vlm/Qwen/Qwen2.5-VL-7B-Instruct` | `api/...` (OpenAI-compatible), `hf/...` (text-only), `vlm/...`; repo id trần = `vlm/` |
| `--types` / `--per-type` / `--limit` | tất cả | cắt bớt để thử nhanh |
| `--with-image` | off | đưa screenshot cho model |
| `--max-new-tokens` | `96` | câu hỏi 1–3 câu là đủ |
| `--load-in-4bit` / `--max-pixels` | off / default | hai nút chống OOM |
| `--no-resume` | resume | xoá `predictions.jsonl` rồi làm lại từ đầu |
| `--dry-run` | off | in prompt, không load model |

> Model **không** thấy đáp án vàng: prompt chỉ nói *kiểu* câu cần đặt (section / region /
> yes-no / hậu quả), không nói đáp án. Vì vậy đừng kỳ vọng câu sinh ra "nhắc đáp án":
> câu đúng là câu *hỏi* đúng thứ (`referent`), đúng dạng (`shape`) và **không** lộ đáp án
> (`leak` thấp).

### 7.1 Prompt v1 vs v2

`m2w-eval-bench` và `m2w-bench-suite` dùng **v2** mặc định (`--prompt v1` để quay lại):

| Phần | v1 | v2 |
| --- | --- | --- |
| Outline cây | chỉ `- <tag> role "label"`, `*` ở anchor | giữ nguyên, thêm legend giải thích indentation = quan hệ cha–con |
| Focus | không có | `Structural evidence`: target / container / same-label candidate + `path` tổ tiên |
| Dạng câu | một câu `TYPE_PROMPTS` | thêm `ANSWER_CONTRACTS` (đáp án trông như thế nào) |
| Grounding | 1 khối rules | rules + "silent plan" + yêu cầu trích ít nhất một label thật |
| Kết thúc prompt | task + outline | vẫn là task + outline, nên `*` vẫn là token cuối |

Điểm quan trọng: v2 **không thêm thông tin mới** ngoài cây (không hiện region của
`target_region`, không hiện đáp án vàng). Nó chỉ diễn giải cây rõ hơn — đúng chỗ prompt cũ
yếu — để model biết đâu là target, đâu là section chứa nó, và các sibling cùng label.

Nếu trang lớn và outline bị cắt mất section xung quanh anchor, build lại với nhiều dòng hơn:

```bash
uv run m2w-build-bench --split test_task --per-type 20 --max-lines 100
```

---

## 7.2 Nhiều model × nhiều lần chạy (`m2w-bench-suite`)

Khi đã có một bench file, chạy thí nghiệm lớn hơn bằng một lệnh:

```bash
# sửa configs/bench_suite.yaml (models, model_options, runs, temperature, merge...)
uv run m2w-bench-suite --config configs/bench_suite.yaml

# hoặc chạy nhanh không cần config
uv run m2w-bench-suite \
  --model api/gpt-4o-mini \
  --model vlm/Qwen/Qwen2.5-VL-7B-Instruct \
  --runs 3 --temperature 0.7 --per-type 3

# xem kế hoạch + prompt đầu tiên, không load model
uv run m2w-bench-suite --config configs/bench_suite.yaml --dry-run

# thêm model mới vào gallery cũ, không chạy lại model đã có
uv run m2w-bench-suite --config configs/bench_suite.yaml --merge

# đổi condition (vd. text-only -> ảnh) cho một model đã có, giữ model khác
uv run m2w-bench-suite --config configs/bench_suite.yaml --merge \
  --replace-model api/qwen/qwen3.8-27b

# chạy lại toàn bộ (ghi đè gallery)
uv run m2w-bench-suite --config configs/bench_suite.yaml --no-merge

# chỉ dựng lại report từ thư mục đã chạy (không cần GPU)
uv run m2w-bench-report --out-dir outputs/bench_suite/test_task

# sinh gallery ảnh + PDF tổng từ output cũ (không chạy lại model)
uv run m2w-bench-report --out-dir outputs/bench_suite/test_task \
  --gallery --pdf
```

Output:

```
outputs/bench_suite/test_task/
├── report.html          # leaderboard + agreement + disagreements (mở file này)
├── report.md / report.csv
├── manifest.json        # config + run đã chạy; cộng dồn khi `merge: true`
├── runs/<model>/<prompt>-<img|txt>-runNN/
│   ├── predictions.jsonl
│   ├── metrics.json
│   └── report.md
├── consensus/
│   ├── <model>/         # self-consistency: gộp các run của cùng model
│   └── all/             # cross-model consensus: gộp mọi model × run
├── galleries/<model|all>/gallery.html   # ảnh + câu hỏi + prediction
│   └── gallery.pdf                      # nếu chạy với --gallery-pdf
├── report.pdf                           # bảng số (--pdf)
└── report_full.pdf                      # bảng số + mọi gallery (--pdf --gallery)
```

`merge: true` / `--merge` giữ các model đã có trong `out_dir` và chỉ chạy model mới; report
được rebuild với đủ model. `--no-merge` mới chạy lại tất cả. Row set phải giống hệt
(`split` / `types` / `per_type` / `limit`), nếu không suite báo lỗi.

`--replace-model <model>` (đi với `--merge`) chạy lại **một** model đã có và thay kết quả cũ,
giữ nguyên các model khác — dùng khi đổi `with_image`/prompt. `report.html` chỉ có bảng số;
ảnh nằm ở `galleries/<model>/gallery.html` (bật bằng `gallery: true` hoặc `--gallery`).
Gallery chỉ hiển thị prediction có sẵn, không làm model thấy ảnh nếu run gốc là text-only.

Với reasoning model (Groq `gpt-oss-*`), đặt `completion_tokens: true` (dùng
`max_completion_tokens`) và `max_new_tokens: 2048`; nếu không model tiêu hết token vào
reasoning và `content` rỗng. Backend raise lỗi `empty response` thay vì ghi prediction rỗng.

Cách "kết hợp lại" (`combine: consensus`):

1. Mỗi row gom mọi câu dự đoán từ các `(model, run)`.
2. Hai câu vào cùng cluster nếu token-Jaccard ≥ `vote_threshold` (mặc định `0.6`).
3. Cluster nhiều vote nhất thắng; câu đại diện là **medoid** (gần các thành viên nhất).
4. `support` = số vote của cluster / tổng vote. `support = 1.0` là đồng thuận hoàn toàn;
   `split_vote` cao nghĩa là các model chia rẽ.

Report tách hai view: `consensus/<model>/` (self-consistency của từng model) và
`consensus/all/` (bỏ phiếu chéo giữa các model). Nhờ vậy thấy được việc chạy nhiều lần có
thực sự ổn định câu hỏi không, và model nào lệch khỏi số đông.

> `runs > 1` chỉ có ý nghĩa khi `temperature > 0`; nếu không, mọi run gần như giống nhau và
> `support` luôn bằng 1.0. Suite in cảnh báo cho trường hợp này.

---

## 8. Hạn chế đã biết

| Vấn đề | Mức độ | Hướng xử lý |
| --- | --- | --- |
| Title section là heuristic; có row kiểu `"in-range"` | TB | human validation theo type; thêm scoring heading |
| `consequence` chỉ có 32 row khả dụng, nhãn silver | **cao** | nới luật / thêm split; human spot-check 50 mẫu |
| `TYPE`/`SELECT` chưa có consequence | TB | cần wording riêng ("types into…") |
| `absence` chỉ cân bằng ~35/65 | TB | dùng index action thay vì hash tổng |
| `sibling_disambiguation` chỉ 89 row khả dụng | TB | cho phép label gần giống (fuzzy) |
| Chỉ `test_task` có ảnh | **cao** | export `train` trước khi scale |
| Runner model đã có (`m2w-eval-bench`) nhưng mới chấm lexical | TB | thêm judge LLM / chấm theo referent khớp bbox |

---

## 9. Test

```bash
uv run pytest -q tests/test_bench.py tests/test_bench_eval.py tests/test_suite.py
uv run pytest -q                                               # toàn repo
uv run ruff check src/mind2web_vqg/treevqg/bench.py \
                src/mind2web_vqg/treevqg/bench_eval.py \
                src/mind2web_vqg/treevqg/suite.py \
                src/mind2web_vqg/treevqg/visualize.py \
                tests/test_bench.py tests/test_bench_eval.py tests/test_suite.py
```

Test dùng HTML viết tay, không cần ảnh/dataset/network.
