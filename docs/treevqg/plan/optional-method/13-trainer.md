# Ngày 13 — Trainer + smoke run

**Mục tiêu:** huấn luyện được model TreeVQG trên GPU/CPU nhỏ, lưu checkpoint, tái lập bằng
config; chưa cần kết quả đẹp.

**Input:** dataset torch (Ngày 8) + model (Ngày 9–12).
**Output:** `treevqg/train.py`, `configs/treevqg.yaml`, checkpoint + `train_meta.json`.

---

## 1. Config khởi điểm

`configs/treevqg.yaml`:

```yaml
data:
  train: data/processed/treevqg/v0/train/examples.jsonl
  val: data/processed/treevqg/v0/val/examples.jsonl
  max_nodes: 256
  max_label_tokens: 16
  image_size: 768

model:
  d_model: 384
  n_heads: 6
  n_layers: 6
  vision_backbone: google/vit-base-patch16-224
  freeze_vision: true
  history_dim: 128

loss:
  alpha: 0.5
  margin: 0.2
  lambda_cl: 0.1
  lambda_center: 0.01
  warmup_epochs: 1

train:
  epochs: 3
  batch_size: 2
  grad_accum: 8
  lr: 3.0e-4
  weight_decay: 0.01
  grad_clip: 1.0
  amp: true
  seed: 42
  output_dir: outputs/treevqg_train/v0
  save_steps: 200
  eval_steps: 200
  logging_steps: 10
  num_workers: 0        # Windows: 0; Linux có thể 2–4
```

---

## 2. Vòng train

```python
for epoch in range(cfg.epochs):
    model.train()
    for step, batch in enumerate(loader):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
            out = model(batch)
            loss = criterion(out, batch)
        (loss / cfg.grad_accum).backward()
        if (step + 1) % cfg.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        if step % cfg.logging_steps == 0:
            log(epoch, step, out.losses)
    validate(model, val_loader)
    save_checkpoint(...)
```

Điểm cần làm đúng:

- `optimizer.zero_grad()` sau update, không trước forward;
- AMP chỉ trên CUDA; CPU dùng fp32;
- log loss theo level (L1/L2/L3) để biết level nào khó;
- lưu `train_meta.json`: config, git commit, seed, số tham số, thời gian.

---

## 3. `--dry-run`

Trước khi train thật:

```bash
uv run m2w-train-treevqg --config configs/treevqg.yaml --dry-run
```

In ra:

- số batch / epoch;
- số tham số train được;
- VRAM dự kiến (nếu CUDA);
- 1 batch mẫu (shape).

Không cần data lớn; dùng 8 mẫu.

---

## 4. Smoke run

```bash
CUDA_VISIBLE_DEVICES=1 uv run m2w-train-treevqg --config configs/treevqg.yaml \
  --max-steps 20 --subset 50
```

Kỳ vọng:

- loss giảm nhẹ trong 20 step (có thể dao động);
- không NaN;
- checkpoint ghi ra và load lại được;
- VRAM < 24 GB (ghi số thật).

Nếu OOM: giảm `max_nodes` 128, `image_size` 512, `batch_size` 1.

---

## 5. Checkpoint

Lưu tối thiểu:

```
outputs/treevqg_train/v0/
├── checkpoint-200/
│   ├── model.safetensors
│   ├── config.json
│   └── optimizer.pt
├── train_meta.json
└── train.log
```

`train_meta.json`:

```json
{
  "git_commit": "...",
  "config": {...},
  "params_total": 12345678,
  "params_trainable": 1234567,
  "max_vram_gb": 7.8,
  "seed": 42
}
```

---

## 6. Resume

- Lưu `optimizer` + `scheduler` + `epoch` + `global_step`;
- `--resume-from outputs/.../checkpoint-200`;
- test: train 5 step, resume 5 step, loss tiếp tục hợp lý.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/train.py` | mới: loop, checkpoint, dry-run |
| `configs/treevqg.yaml` | mới |
| `pyproject.toml` | entry point `m2w-train-treevqg` |
| `tests/test_treevqg_model.py` | test dry-run/forward 1 step |

---

## Lệnh kiểm tra

```bash
uv run m2w-train-treevqg --config configs/treevqg.yaml --dry-run
uv run m2w-train-treevqg --config configs/treevqg.yaml --max-steps 5
uv run pytest tests/test_treevqg_model.py -q
```

---

## Tiêu chí xong

- [ ] `--dry-run` chạy không cần GPU/data lớn.
- [ ] 20 step không NaN; loss có log từng thành phần.
- [ ] Checkpoint load lại được.
- [ ] Có số VRAM thật cho cấu hình mặc định.
- [ ] `train_meta.json` đủ để tái lập.

---

## Cạm bẫy

- **Đừng train full dataset ở lần chạy đầu.** 50 mẫu đủ để bắt lỗi shape/mask.
- **Đừng quên `model.eval()` + `torch.no_grad()` khi validate.** Nếu không, metric nhiễu.
- **Đừng dùng `num_workers>0` trên Windows** (lỗi spawn); để 0.
- **Đừng lưu cả optimizer nếu checkpoint quá lớn** khi chỉ cần inference; tách
  `save_for_inference`.
- **AMP + center loss**: center EMA chạy ngoài autocast; kiểm tra dtype của `z`.
