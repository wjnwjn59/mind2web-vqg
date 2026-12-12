# Ngày 12 — Losses: CE + Dual Contrastive + Center

**Mục tiêu:** cài đúng §4.4 của paper, có thể bật/tắt từng thành phần để ablation.

**Input:** logits decoder, embedding câu hỏi, `Z_L`, level, batch.
**Output:** `treevqg/model/losses.py` + test từng loss.

---

## 1. Công thức

```
L_total = L_CE + λ1 * L_CL + λ2 * L_center

L_CL = α * max(0, ||Qmm - Qgt||² - ||Qmm - Qtext||² + m)
     + (1-α) * max(0, ||Qmm - Qgt||² - ||Qmm - Qimage||² + m)

L_center = ||Z_L - C_{L}||²
```

Ký hiệu:

- `Qmm`: embedding câu hỏi sinh từ **đủ** (image + tree);
- `Qtext`: từ **chỉ text/tree** (zero ảnh);
- `Qimage`: từ **chỉ ảnh** (zero tree);
- `Qgt`: embedding câu hỏi tham chiếu (dùng encoder text riêng hoặc mean token của decoder);
- `C_L`: tâm học được cho level `L` (3 tâm).

---

## 2. `L_CE`

Đã có trong decoder:

```python
loss_ce = F.cross_entropy(
    logits.view(-1, vocab), target_ids.view(-1), ignore_index=-100
)
```

Không cần viết mới; chỉ cần tách ra để log riêng.

---

## 3. `L_CL` — ba view

Cách thực hiện trong một batch:

1. Forward đủ → `Qmm`, `logits`.
2. Forward với `image = zeros` (hoặc mask vision) → `Qtext`.
3. Forward với `H_tree = zeros` + `node_mask` chỉ giữ root (hoặc mask toàn bộ) → `Qimage`.
4. `Qgt`: encode target bằng một text encoder nhỏ (cùng chiều), hoặc lấy mean hidden của
   decoder ở teacher forcing.

```python
def dual_contrastive(q_mm, q_text, q_image, q_gt, *, alpha=0.5, margin=0.2):
    d_gt = F.pairwise_distance(q_mm, q_gt)
    d_text = F.pairwise_distance(q_mm, q_text)
    d_image = F.pairwise_distance(q_mm, q_image)
    loss_text = F.relu(d_gt**2 - d_text**2 + margin)
    loss_image = F.relu(d_gt**2 - d_image**2 + margin)
    return alpha * loss_text.mean() + (1 - alpha) * loss_image.mean()
```

Lưu ý: đây là **margin ranking**, không phải InfoNCE. Đừng thay bằng contrastive kiểu
SimCLR nếu muốn bám paper.

---

## 4. `L_center`

```python
class CenterLoss(nn.Module):
    def __init__(self, n_levels=3, d_model=384, *,
                 lambda_center=0.01, momentum=0.9):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(n_levels, d_model), requires_grad=False)
        self.momentum = momentum
        self.lambda_center = lambda_center

    def forward(self, z, level):
        centers = self.centers[level]                 # [B,D], không grad
        loss = ((z - centers) ** 2).sum(dim=-1).mean()
        # cập nhật tâm bằng EMA, không backprop
        with torch.no_grad():
            for index in level.unique():
                mask = level == index
                mean = z[mask].mean(dim=0)
                self.centers[index] = (
                    self.momentum * self.centers[index]
                    + (1 - self.momentum) * mean
                )
        return self.lambda_center * loss
```

Có thể thay EMA bằng optimizer riêng cho centers; EMA đơn giản và ổn định.

---

## 5. Cân bằng loss

Khởi điểm:

| Tham số | Giá trị | Lý do |
| --- | --- | --- |
| `alpha` | 0.5 | cân bằng text/image |
| `margin m` | 0.2 | đủ tách, không đẩy quá xa |
| `lambda1` | 0.1 | contrastive phụ |
| `lambda2` | 0.01 | center nhẹ, tránh collapse |
| warmup | 1 epoch | 2 loss phụ bật sau khi CE ổn định |

Nếu `L_center` làm val loss tăng: giảm λ2 hoặc tắt.

---

## 6. Test

```python
def test_center_loss_zero_when_at_center():
    loss = CenterLoss(...)
    z = loss.centers[0].repeat(4, 1)
    assert loss(z, torch.zeros(4, dtype=torch.long)).item() < 1e-6

def test_contrastive_penalizes_when_text_is_closer_than_gt():
    # d_gt > d_text -> loss > 0
    ...

def test_total_loss_is_differentiable():
    total.backward()
    assert model.parameters().__next__().grad is not None
```

---

## 7. Log từng thành phần

Mỗi `logging_steps`, in:

```
ce=2.31 cl=0.04 center=0.001 total=2.35 |z|L1=1.2 |z|L2=1.3 |z|L3=1.1
```

Nếu `cl` hoặc `center` luôn 0, kiểm tra view/mask đang đúng chưa.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/model/losses.py` | mới |
| `treevqg/model/net.py` | forward 3 view, trả `q_mm`, `q_text`, `q_image`, `q_gt` |
| `configs/treevqg.yaml` | alpha, margin, λ1, λ2, warmup |
| `tests/test_treevqg_model.py` | test từng loss |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg_model.py -q
uv run ruff check src tests
```

---

## Tiêu chí xong

- [ ] Ba loss chạy độc lập, có test.
- [ ] `L_total` backward được, không NaN.
- [ ] Bật/tắt từng loss bằng config.
- [ ] Có log từng thành phần.

---

## Cạm bẫy

- **Center loss dễ collapse** nếu λ2 lớn hoặc tâm cập nhật bằng gradient. Dùng EMA + λ nhỏ.
- **`Qimage` không được rỗng nghĩa.** Nếu mask toàn bộ tree, decoder vẫn phải có ảnh; kiểm
  tra bằng cách so `Qimage` với `Qmm` — phải khác.
- **Đừng so `Qmm` với chính nó.** `Qgt` phải đến từ target, không phải từ output.
- **Margin quá lớn** làm loss bùng nổ; 0.1–0.3 là vùng an toàn.
- **Ba forward = 3× chi phí.** Nếu VRAM thấp, dùng gradient checkpointing hoặc chỉ bật
  contrastive mỗi 2 step.
