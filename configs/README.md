# `configs/` — Run configuration

This folder holds YAML files describing **one run** (eval or train): which split to use,
which model, which prompt, where to write results.

## Current files

| File | Used by |
| --- | --- |
| `default.yaml` | Default config for `m2w-eval` and `m2w-train` |
| `train_swift.yaml` | `m2w-train` — ms-swift QLoRA run (data split, LoRA, merge) |
| `smoke.yaml` | `m2w-vlm-smoke` — split/limit/model/probes for the screenshot pipeline test |
| `eval_vlm.yaml` | `m2w-eval` with the local VLM on `test_task`, 6 examples (needs `uv sync --extra vlm`) |
| `bench_suite.yaml` | `m2w-bench-suite` — model list, per-model options, runs, sampling, prompt version, consensus |
| `bench_suite_groq.yaml` | Groq free preset: one vision model + two text-only models in one report |
| `bench_suite_qwen_groq.yaml` | Prompt v2: local Qwen2.5-VL + Groq vision/text models in one fresh report |

## How the code reads a config

`src/mind2web_vqg/config.py` loads the YAML into a `Config` object, accessed with dotted keys:

```python
from mind2web_vqg.config import load_config

cfg = load_config("configs/default.yaml")   # empty -> falls back to configs/default.yaml
split = cfg.get("data.splits")              # ["test_task"]
name  = cfg.get("model.name")               # "api/gpt-4o-mini"
```

`cfg.get("a.b.c", default)` returns `default` when a key is missing, so you don't have to
declare every field.

## Field groups in `default.yaml`

| Group | Field | Read by | Meaning |
| --- | --- | --- | --- |
| `data` | `splits` | `evaluate.py` | List of splits; **only the first element** is used |
| `data` | `examples` | `evaluate.py` | Override the input `examples.jsonl`; `null` = `$MIND2WEB_DATA_DIR/processed/multimodal/<split>/examples.jsonl` |
| `data` | `max_samples` | `evaluate.py` | Cap the number of examples for a quick test; `null` = all (the `--max-samples` flag overrides it) |
| `model` | `name` | `evaluate.py` | `api/`, `hf/` or `vlm/<repo_id>` (see `src/mind2web_vqg/models/README.md`); the `--model` flag overrides it |
| `model` | `temperature`, `max_new_tokens` | *(not read yet)* | Declared but `evaluate.py` doesn't pass them to the model |
| `prompt` | `file`, `template` | *(not read yet)* | The real prompt lives in `src/mind2web_vqg/prompts/` |
| `output` | `dir` | *(not read yet)* | `evaluate.py` hard-codes `outputs/eval_<split>/` |
| `train` | `base_model`, `output_dir`, `epochs`, ... | `train.py` (default.yaml is legacy — use `train_swift.yaml`) | Fine-tuning knobs |

> ⚠️ `model.temperature`, `model.max_new_tokens`, `prompt.*` and `output.dir` are **not wired
> into the code** yet. To make them take effect you must change `evaluate.py` (and/or `build_model`).

For one-off runs you don't need a second file: `m2w-eval --model vlm/Qwen/Qwen3.5-9B
--max-samples 6` overrides `model.name` and `data.max_samples` from the config.

## `smoke.yaml` fields

Read by `smoke_vlm.py` via `cfg.get(...)`:

| Field | Meaning |
| --- | --- |
| `data.split` | Which split to export from (`test_task` is smallest) |
| `data.limit` | How many screenshots to run the probes on |
| `data.max_width` | *Documented only* — export downscaling is a CLI flag (`--max-width`) |
| `model.name` | `vlm/<repo>` (local) or `api/<model>` (served endpoint) |
| `model.max_new_tokens` | Answer length cap |
| `model.enable_thinking` | Qwen3.5: `false` = direct answer, no ` thinking` block |
| `probes` | Subset of `what_heading`, `descriptive`, `yes_no`, `count`, `how_next`, `where_target`; `null` = all |

## `train_swift.yaml` fields

Read by `train.py` (which calls `data/swift.py` and then the ms-swift CLI):

| Group | Field | Meaning |
| --- | --- | --- |
| `data` | `split` | Which split to carve train/val from (`train`) |
| `data` | `categories` | VQG categories to train on (default: the three screenshot-grounded ones) |
| `data` | `val_fraction` | Held-out share, **grouped by `annotation_id`** (0 = no val) |
| `data` | `max_per_category` | Cap per category — this is the EDA sampling budget |
| `data` | `with_answer` | Adds a second Q/A turn (ask → answer) |
| `data` | `image_root` | Remap screenshots as `<image_root>/<basename>` (moved data) |
| `train` | `method` | `lora` \| `qlora` \| `full` (qlora = 4-bit base, needed for 9B on 24 GB) |
| `train` | `max_pixels` | Per-image pixel budget; the main VRAM knob for full-page screenshots |
| `train` | `swift_bin` | Path to `swift` when ms-swift lives in another env |
| `train` | `extra_args` | Passed to `swift sft` verbatim (version drift escape hatch) |
| `merge` | `enabled`, `output_dir` | `swift export --merge_lora` into a plain HF folder for `m2w-eval` |

Anything not listed here that exists in the file maps 1:1 to a `swift sft` flag; see
`docs/train-framework.md` for the reasoning behind the defaults.

## `bench_suite.yaml` fields

Read by `treevqg/suite.py`. Every field can be overridden on the command line.

| Field | Meaning |
| --- | --- |
| `split` / `examples` / `types` / `per_type` / `limit` | the bench row set (same meaning as `m2w-build-bench`) |
| `models` | list of `api/...`, `hf/...`, `vlm/...` names; all run on the same rows |
| `model_options` | per-model overrides keyed by the exact model name: `with_image`, `prompt`, `base_url`, `api_key_env`, `completion_tokens`, `extra_body` (lets one suite mix vision/text, providers and reasoning settings) |
| `runs` | samples per model; set `temperature > 0` or every run is identical |
| `temperature` / `top_p` / `seed` | sampling; run `i` uses `seed + i - 1` |
| `prompt` | `v2` (tree legend + focus + answer contract) or `v1` (old flat prompt) |
| `with_image` / `max_pixels` / `load_in_4bit` | screenshot + VLM memory knobs |
| `combine` | `consensus` = self-consistency per model + cross-model vote, `none` = metrics only |
| `vote_threshold` | token-Jaccard needed for two questions to join one cluster |
| `resume` | keep finished `(model, run)` predictions |
| `merge` | keep models already in `out_dir`, evaluate only the new ones, then rebuild the gallery; `--no-merge` forces a full re-run |
| `replace_models` / `--replace-model` | with `merge`, re-evaluate these existing models and replace their runs (e.g. change `with_image`); model must be in `models:` |
| `gallery` / `gallery_per_type` / `gallery_pdf` | also render `galleries/<model>/gallery.html` (images + predictions); rows per type, 0 = all; `gallery_pdf` adds a per-model `gallery.pdf` |
| `pdf` | also export `report.pdf`; with `gallery` it also writes `report_full.pdf` (summary + every gallery) |
| `out_dir` / `name` | output folder (default `outputs/bench_suite/<name-or-split>`) |

## Creating your own config

```bash
# copy, then edit
cp configs/default.yaml configs/my_run.yaml

# run with it
uv run m2w-eval --config configs/my_run.yaml
```

Name configs after their purpose, e.g. `api_gpt4omini_test_task.yaml` or
`flan_t5_base_test_website.yaml`, so you can tell runs apart later.
