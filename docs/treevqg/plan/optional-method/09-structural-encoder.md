# Ngày 9 — Structural Transformer Encoder

**Mục tiêu:** mã hoá cây UI thành `H_tree = {h_1, ..., h_N}` theo §4.1 của paper: content
embedding + positional/hierarchical embedding, 6 layer Transformer, không dùng
`flash-attn`.

**Input:** batch từ Ngày 8 (`nodes`, `node_mask`, `parent`, `depth`, ...).
**Output:** `treevqg/model/encoder.py` + test shape/NaN/mask.

---

## 1. Công thức cần bám

```
e_C,i  = Embed(tag) ⊕ Embed(role) ⊕ Embed(label tokens) ⊕ clickable
e_P,i  = MLP([bbox(4), depth, preorder, postorder])
e_i    = W_E [e_C,i ; e_P,i]
H_tree = TransformerEncoder_6_layers({e_1..e_N})
```

`W_E`: `Linear(d_content + d_pos, d_model)`.
`d_model` khởi điểm 256–512 (đủ nhỏ cho 24 GB).

---

## 2. Code khung

```python
class StructuralEncoder(nn.Module):
    def __init__(
        self,
        *,
        tag_vocab: int,
        role_vocab: int,
        label_vocab: int,
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tag = nn.Embedding(tag_vocab, d_model, padding_idx=0)
        self.role = nn.Embedding(role_vocab, d_model, padding_idx=0)
        self.label = nn.Embedding(label_vocab, d_model, padding_idx=0)
        self.click = nn.Linear(1, d_model)
        self.pos = nn.Sequential(
            nn.Linear(8, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.fuse = nn.Linear(2 * d_model, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, nodes, node_mask):
        # nodes: dict tensor [B, N, ...]
        content = (
            self.tag(nodes["tag_ids"])
            + self.role(nodes["role_ids"])
            + self.label(nodes["label_ids"]).mean(dim=-2)
            + self.click(nodes["clickable"].unsqueeze(-1))
        )
        pos = self.pos(nodes["pos_features"])        # [B,N,8]
        x = self.fuse(torch.cat([content, pos], dim=-1))
        h = self.encoder(x, src_key_padding_mask=~node_mask.bool())
        return h * node_mask.unsqueeze(-1)
```

Ghi chú:

- `label_ids` dạng `[B,N,L]`; embed rồi mean theo trục token (hoặc attention pooling) — đơn
  giản trước.
- `pos_features` là 8 chiều: `bbox(4) + has_bbox(1) + depth + preorder + postorder`.
- `norm_first=True` ổn định hơn khi batch nhỏ.
- `nn.TransformerEncoderLayer` mặc định dùng SDPA ở PyTorch mới; **không** bật
  `flash-attn`.

---

## 3. Attention theo cấu trúc?

MVP dùng full attention + mask padding. Đây là lựa chọn có chủ ý: đơn giản, ít lỗi.
Nếu sau này cần, thêm bias:

- cùng parent/child → bias dương;
- cùng depth → bias nhẹ;
- khác subtree → 0.

Nhưng chỉ làm sau khi có baseline full-attention. Đừng thêm trước.

---

## 4. Test

```python
def test_encoder_shapes():
    enc = StructuralEncoder(tag_vocab=20, role_vocab=20, label_vocab=50, d_model=32, n_heads=4)
    h = enc(fake_nodes(batch=2, nodes=7), node_mask)
    assert h.shape == (2, 7, 32)

def test_padding_is_zero():
    h = enc(...)
    assert h[0, padded_positions].abs().sum() == 0

def test_no_nan_on_single_node():
    ...
```

Thêm `torch.manual_seed(0)` để ổn định.

---

## 5. Đo ngân sách bộ nhớ

Trước khi lên 9B, đo encoder riêng:

```python
# batch 8, N=128, d_model=384
# in torch.cuda.max_memory_allocated()
```

Nếu > 2 GB cho encoder, giảm `d_model` hoặc `N` (`--max-tree-nodes`).

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/model/encoder.py` | mới |
| `treevqg/model/__init__.py` | export |
| `tests/test_treevqg_model.py` | test shape/mask/NaN |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg_model.py -q
uv run ruff check src tests
```

---

## Tiêu chí xong

- [ ] Encoder chạy batch 2 trên CPU, ra `[B,N,D]`.
- [ ] Padding bằng 0; không NaN với N=1.
- [ ] Có số đo VRAM/CPU cho cấu hình mặc định.
- [ ] Không import/không yêu cầu `flash-attn`.

---

## Cạm bẫy

- **`src_key_padding_mask` là `True` ở vị trí pad** (ngược với `node_mask`). Nhầm dấu là
  model attend vào node giả.
- **Đừng dùng positional encoding kiểu sequence cho preorder** rồi bỏ `depth`; paper dùng
  cả box + depth + preorder/postorder. Giữ đủ 8 chiều.
- **Đừng để `label_ids` rỗng** (node không label) tạo embedding của pad token; thêm cờ
  `has_label` hoặc dùng vector 0.
- **Batch nhỏ + LayerNorm** có thể dao động; `norm_first=True` và grad clip (Ngày 13).
