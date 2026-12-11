# `src/mind2web_vqg/` — Main package

The package holds all project logic: download data → load data → build examples →
generate questions with a model → evaluate / fine-tune.

## File map

```
mind2web_vqg/
├── __init__.py        # __version__
├── paths.py           # canonical project paths (data, hf-cache, outputs, configs, prompts)
├── config.py          # YAML -> Config, accessed via cfg.get("model.name")
├── cli.py             # ensure_utf8(): fixes UnicodeEncodeError on Windows consoles
├── evaluate.py        # eval loop: load -> build_examples -> model.generate -> predictions.json
├── metrics.py         # question-quality metrics (offline) + round-trip answerability
├── report.py          # readable report of a run: report.md + report.html gallery
├── eda.py             # corpus EDA over the HTML tree (element types, targets, VQG yield)
├── eda_report.py      # the EDA as a LaTeX report (tables + matplotlib PNG charts)
├── smoke_vlm.py       # screenshot -> VLM smoke test (6 probes) -> outputs/smoke_vlm/
├── train.py           # ms-swift launcher: build data -> swift sft -> merge LoRA
├── treevqg/           # 👉 TreeVQG dataset/benchmark track  -> treevqg/README.md
│   ├── schema.py      #    UiNode / UiTree + JSON form
│   ├── parse.py       #    cleaned_html -> UiTree
│   ├── levels.py      #    Element (L1) / Container (L2) / Workflow (L3) anchors
│   ├── templates.py   #    deterministic reference questions (MVP)
│   ├── build.py       #    screenshots + HTML -> TreeVQG JSONL (m2w-build-treevqg)
│   ├── bench_eval.py  #    one model on TreeVQG-Bench -> predictions + metrics (m2w-eval-bench)
│   ├── suite.py       #    many models x many runs -> consensus + report (m2w-bench-suite)
│   └── evaluate.py    #    API/HF/VLM eval on TreeVQG rows (m2w-eval-treevqg)
│
├── data/              # download & prepare data        -> data/README.md
├── models/            # model backends                  -> models/README.md
└── prompts/           # prompt templates                -> prompts/README.md
```

## How `m2w-eval` flows

```
configs/default.yaml
        │  load_config
        ▼
evaluate.run_eval
        │
        ├─ data.vqg.load_exported(split)      # read data/processed/multimodal/<split>/examples.jsonl
        ├─ data.vqg.build_examples(...)       # -> [{id, input, target, answer, image, meta}, ...]
        ├─ models.build_model("api/..." | "hf/..." | "vlm/...")
        └─ for each example: model.generate(input, image=...)
                 │
                 ▼
        outputs/eval_<split>/predictions.json
        outputs/eval_<split>/metrics.json      # offline metrics (see metrics.py)
```

## How `m2w-vlm-smoke` flows

```
data/multimodal.py::export_samples   # parquet -> images/*.jpg + examples.jsonl
        │
        ▼
smoke_vlm.run_smoke                  # 6 probes x N screenshots
        │
        ├─ models.build_model("vlm/Qwen/Qwen3.5-9B")
        └─ model.generate(probe, image=path)
                 │
                 ▼
outputs/smoke_vlm/<split>_<timestamp>/{results.jsonl, report.md}
```

This is a **pipeline** check, not the research task: it only answers "can the model see this
screenshot, and is the latency acceptable?". The real VQG task is defined in `data/vqg.py`.

## How `m2w-train` flows

```
configs/train_swift.yaml
        │  load_config
        ▼
train.run_train
        │
        ├─ data.swift.prepare_split(...)      # VQG -> messages/images JSONL
        │        ├─ load_or_build_vqg         # data/processed/vqg/<split>/examples.jsonl
        │        ├─ filter_missing_images     # drop + count broken paths
        │        ├─ sample_per_category       # the EDA sampling budget
        │        ├─ split_examples            # grouped by annotation_id
        │        └─ write train.jsonl / val.jsonl / stats.json
        ├─ build_sft_command(...)             # train_command.txt (reproducible)
        ├─ subprocess: swift sft              # ms-swift lives in its own env
        ├─ find_last_checkpoint(output_dir)
        └─ subprocess: swift export --merge_lora -> outputs/models/<run>
                 │
                 ▼
        uv run m2w-eval --model vlm/outputs/models/<run>
```

Why a subprocess: ms-swift pins its own torch/transformers, so importing it here would make
the repo's inference environment (and `uv sync`) fight those pins. `--dry-run` prints the
exact command without needing the GPU or the trainer installed.

### `data/swift.py`

The only module that knows the ms-swift schema (`messages` + `images`). Everything upstream
stays framework-neutral, so a different trainer — including an RL one — needs one new
converter, not a rewrite. `stats.json` (written next to the files) records per-split counts,
per-category counts, task counts and dropped screenshots.

## How the TreeVQG track flows

```
data/raw/data/<split>/*.json     actions[*].cleaned_html
data/processed/multimodal/<split>/examples.jsonl + images/
        │  m2w-build-treevqg (treevqg/build.py)
        ▼
treevqg/parse.py     HTML -> UiTree (parent/depth/role/label/bbox)
treevqg/levels.py    pick anchors: L1 element, L2 container, L3 root
treevqg/templates.py question + answer per level (rule-based MVP)
        │
        ▼
data/processed/treevqg/<split>/{examples.jsonl,stats.json}
        │  m2w-eval-treevqg (treevqg/evaluate.py)
        ▼
outputs/treevqg_eval_<split>/{predictions.json,metrics.json}   # L1/L2/L3 breakdown
```

The flat pipeline above stays as a baseline. Dataset/benchmark scope, paper ↔ code mapping
and the day-by-day plan live in [`docs/treevqg/`](../../docs/treevqg/README.md).

## How `m2w-bench-suite` flows

```
configs/bench_suite.yaml  (models, runs, temperature, prompt version)
        │
        ▼
treevqg/suite.py::run_suite
        │
        ├─ bench_eval.select_rows(...)            # one fixed row set for every model
        ├─ for each model × run:
        │      models.build_model(...)            # api/ hf/ vlm/
        │      bench_eval.generate(...)            # prompt v2, resume by id
        │      bench_eval.score_predictions(...)   # per-run metrics
        │
        ├─ consensus per model (self-consistency)
        ├─ consensus across all models (token-Jaccard clusters -> medoid)
        └─ outputs/bench_suite/<split>/
               ├── report.html / report.md / report.csv
               ├── manifest.json / suite.json
               ├── runs/<model>/<prompt>-runNN/
               └── consensus/{<model>,all}/
```

`m2w-bench-report --out-dir ...` re-runs only the aggregation/report step (no model, no GPU).

## Utility files

### `paths.py`

All paths are centralized here — **never hard-code paths** elsewhere.

| Variable | Default | Env override |
| --- | --- | --- |
| `PROJECT_ROOT` | repo root | — |
| `DATA_DIR` | `./data` | `MIND2WEB_DATA_DIR` |
| `RAW_DIR` | `./data/raw` | (follows `DATA_DIR`) |
| `MULTIMODAL_DIR` | `./data/multimodal` | `MIND2WEB_MM_DIR` |
| `PROCESSED_DIR` | `./data/processed` | (follows `DATA_DIR`) |
| `HF_CACHE_DIR` | `./hf-cache` | `MIND2WEB_HF_CACHE` |
| `CONFIG_DIR` | `./configs` | — |
| `OUTPUT_DIR` | `./outputs` | — |
| `PROMPT_DIR` | `src/mind2web_vqg/prompts` | — |

Env vars are read **once, at import** (so `.env` alone has no effect — export them in the
shell). The download scripts and the readers import these same constants, which is what keeps
a download destination and its read path in sync. Print what the current shell resolves to:

```bash
uv run python -m mind2web_vqg.paths
```

### `config.py`

```python
cfg = load_config()                  # configs/default.yaml
cfg = load_config("configs/x.yaml")  # another file
cfg.get("data.splits")               # ["test_task"]
cfg.get("does.not.exist", 42)        # 42
```

No Hydra, just `yaml.safe_load` — simple enough for the current needs.

### `cli.py`

`ensure_utf8()` is called at the start of every `main()` so printing Vietnamese text or
special characters doesn't break on Windows consoles (cp1252).

### `metrics.py`

Quality metrics for one eval run, in two families:

| Family | What | Cost |
| --- | --- | --- |
| Offline | format validity, diversity (unique ratio, Distinct-1/2, self-BLEU), ROUGE-L / chrF vs the reference question | free, runs inside `m2w-eval` |
| Round-trip | ask the model the *generated* question against the same screenshot, compare its answer with the ground truth — plus the *ceiling* (same loop with the reference question) | needs weights |

`m2w-eval` writes the offline part to `metrics.json` automatically; recompute or add the
round-trip with `uv run m2w-metrics --split <split> [--round-trip]`.

### `report.py`

`predictions.json` is machine-oriented (nested `meta`, very long prompts). This turns one run
into two files next to it:

| File | What |
| --- | --- |
| `report.md` | metrics tables + one row per example (reference question vs generated question) |
| `report.html` | a gallery: each screenshot with the reference question/answer and the generated question |

```bash
uv run m2w-report --split test_task              # writes into outputs/eval_test_task/
uv run m2w-report --split test_task --limit 50   # only the first 50 examples
```

Open `report.html` in a browser to review a run visually.

### `eda.py`

Measures the corpus *before* synthesizing questions from it. If questions are generated
from every element of a page tree (instead of only the recorded target), the tag mix of the
tree becomes the tag mix of the data — so the mix is measured first.

```bash
uv run m2w-eda --split test_task --limit 200   # one split, first 200 tasks
uv run m2w-eda --split train --limit 0         # one whole split (0 = no limit)
uv run m2w-eda --all-splits --limit 0          # every split + the merged corpus
# -> outputs/eda/<split>/{eda.md,eda.json,tags.csv}
#    outputs/eda/all/{eda.md,eda.json,tags.csv}   all splits as ONE corpus
#    outputs/eda/{summary.md,summary.json}        cross-split comparison
```

`acc = accumulate(instances)` keeps raw counters, `finalize(acc)` builds the report dict, and
`accs[0].merge(accs[1:])` adds the per-split accumulators together — so the merged report and
the per-split reports come from **one** pass over the HTML. Merging is exact, not averaged:
counters are summed, and repeated-page detection is recomputed as
`steps_with_html - len(seen_html)` over the union of digests.

The whole-corpus pass is CPU-bound (one `html.parser` per step): run it in `screen`. Memory
stays flat because `iter_split()` loads a single JSON file at a time.

What it counts, over `actions[*].cleaned_html` (or `--html raw`):

| Block | Why it matters |
| --- | --- |
| element-type distribution + share of steps containing each type | which tag will dominate uncontrolled synthesis |
| tree vs **recorded targets**, with `lift` = target share / tree share | a rare tag with high lift is one the agent is forced to use |
| VQG potential per category | how many `target_label` / `element_type` / `target_region` questions the tree can support |
| input types, operations, task/step lengths, sites, candidates, repeated page states | the other axes that shape the data |

`parse_html()` counts tags, labelled elements and `<input type>` with the **stdlib**
`html.parser` (no new dependency), skipping `script`/`style`/`noscript`/`template`/`svg`/
`head`. An element is *labelled* when it has non-empty text or `aria-label`/`title`/`alt`/
`placeholder` (plus `value` for input/button/option).

### `eda_report.py`

Turns the JSON that `m2w-eda` wrote into a LaTeX report. The charts are **PNG files** drawn
with matplotlib (`uv sync --extra report`), so they can be looked at without a TeX
distribution, and the `.tex` embeds them with `\includegraphics`:

```bash
uv sync --extra report                        # once: matplotlib for the charts
uv run m2w-eda-report --budget 20000          # -> outputs/eda/report/report.{tex,figures/}
uv run m2w-eda-report --compile               # ... and report.pdf, if TeX is installed
uv run m2w-eda-report --split test_task       # one split instead of the merged corpus
uv run m2w-eda-report --no-figures            # tables only: no matplotlib, no images
```

| Part | Content |
| --- | --- |
| Findings / corpus shape | the numbers a reader needs before any table |
| Element types | top-20 table + log-scale bar chart |
| Question-capable pool | table + pool-share bars + pool-share vs label-rate scatter |
| Tree vs targets | lift table + log-log scatter against the `no bias` diagonal |
| Potential per category | table + bar chart (log: the categories differ by orders of magnitude) |
| Drift between splits | per-split table + one small panel per split (only with 2+ splits) |
| Sampling budget | `uncontrolled = share x N` versus `cap = min(labelled, N/n)`, plus the shortfall |
| Method / reproducing | how the numbers were counted, how to regenerate them |

Two things are computed here rather than in `eda.py`, because they are policy questions:
`concentration()` (Herfindahl index, effective number of types, types needed for 50%/80% of
the pool) and `policy_rows()` (what a biased sampler would emit versus an equal-share cap).

`render_tex()` never imports matplotlib: the caller passes a `{name: relative path}` mapping,
and a name that is missing simply leaves that chart out. Reading a PNG requires nothing but
the file; only `build_figures()` needs the extra, and it fails with a message that says so.

Charts are single-series and use the log scale wherever the values span orders of magnitude
(an element count next to a step count). Counts of zero cannot be drawn on a log axis, so a
panel draws them as a floor stub and lets the number annotation carry the real value.

## Which file should you edit?

| Goal | Edit |
| --- | --- |
| Define the VQG task (what's the input, what's the target) | `data/vqg.py` 👈 **most important** (re-exported by `data/prepare.py`) |
| Change / add evaluation metrics | `metrics.py` |
| Add a new model backend | `models/` + `models/__init__.py::build_model` |
| Change the prompt | `prompts/question_gen.json` / `prompts/__init__.py` |
| Change the smoke-test probes | `smoke_vlm.py::PROBES` |
| Change the EDA report layout | `eda_report.py` |
| Change the data location | env var, not code |
| Change hyperparameters / model | `configs/train_swift.yaml` |
| Change the trainer (e.g. add RL) | `train.py` + `data/swift.py`; read `docs/train-framework.md` first |

## Quick checks

```bash
uv run pytest                 # smoke tests
uv run ruff check src tests   # lint
```
