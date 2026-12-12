# Ngày 11 — Hierarchical Anchor Controller (§4.3)

**Mục tiêu:** từ `H_tree`, `anchor` và `level`, tạo `Z_L` đúng đặc trưng cho từng mức:
leaf (L1), subtree mean-pool (L2), root + trajectory (L3).

**Input:** `H_tree`, `anchor`, `level`, (L3) history.
**Output:** `treevqg/model/controller.py` + test level conditioning.

---

## 1. Ba nhánh

```python
def anchor_representation(H_tree, node_mask, anchor, level, history=None):
    b = torch.arange(H_tree.size(0), device=H_tree.device)

    # L1: vector của node lá / control
    if level == "L1":
        return H_tree[b, anchor], None

    # L2: mean-pool toàn subtree của container
    if level == "L2":
        ids, mask = subtree_ids[b], subtree_mask[b]      # đã tính từ tree
        mask = mask.unsqueeze(-1)
        return (H_tree[b, ids] * mask).sum(1) / mask.sum(1).clamp(min=1), None

    # L3: root + LSTM(history); controller sẽ ghép hai vector
    return H_tree[b, 0], history_encoder(history)
```

Lưu ý: `anchor` của L2 là container, không phải leaf. Ở Ngày 8, lưu thêm `subtree_ids`
hoặc `subtree_mask` cho anchor để không phải DFS trong collator.

Nếu không muốn thêm `subtree_ids`, có thể xấp xỉ bằng cách lấy toàn bộ node có
`anchor` là ancestor — nhưng phải tính trong dataset, không tính trong forward (chậm).

---

## 2. History encoder (chỉ L3)

Hai lựa chọn:

### A. Tokenize chuỗi action

```python
class HistoryEncoder(nn.Module):
    def __init__(self, vocab, d_model, n_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model, padding_idx=0)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True, num_layers=n_layers)

    def forward(self, history_ids, history_mask):
        x = self.embed(history_ids)
        out, (h, _) = self.lstm(x)
        # masked mean hoặc lấy h[-1]
        return masked_mean(out, history_mask)
```

### B. Encode từng action repr bằng MiniLM rồi LSTM

Nặng hơn; chỉ dùng nếu A kém.

`history_ids` cần được thêm vào `TreeVQGDataset` (Ngày 8). Nếu chưa có, L3 dùng
`H_tree[root]` + một embedding của `len(history)`; ghi rõ đó là xấp xỉ.

---

## 3. Ghép level

```python
class AnchorController(nn.Module):
    def __init__(self, d_model, n_levels=3, d_history=128):
        super().__init__()
        self.d_history = d_history
        self.level_embed = nn.Embedding(n_levels, d_model)
        self.proj = nn.Linear(d_model + d_history, d_model)
        self.drop = nn.Dropout(0.1)

    def forward(self, z_level, level, history_vec=None):
        if history_vec is None:
            history_vec = z_level.new_zeros(z_level.size(0), self.d_history)
        z = torch.cat([z_level, history_vec], dim=-1)
        z = self.proj(z) + self.level_embed(level)
        return self.drop(z)          # Z_L
```

`Z_L` là đầu vào cho decoder và cho center loss.

---

## 4. Test level conditioning

```python
def test_levels_give_different_vectors():
    z1 = ctrl(z, level=torch.tensor([0]))
    z2 = ctrl(z, level=torch.tensor([1]))
    assert not torch.allclose(z1, z2)

def test_subtree_pool_uses_only_subtree():
    # đổi giá trị node ngoài subtree, Z_L không đổi
```

Test thứ hai rất quan trọng: nếu mean-pool sai mask, model sẽ “nhìn” cả trang cho L2.

---

## 5. Logging

Ghi vào TensorBoard/console:

- norm trung bình của `Z_L` theo level;
- khoảng cách cosine giữa tâm 3 level (trước khi có center loss).

Nếu 3 tâm gần nhau ngay từ đầu, level conditioning chưa tác động.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/model/controller.py` | mới |
| `treevqg/model/data.py` | thêm `subtree_ids` / `history_ids` |
| `tests/test_treevqg_model.py` | test level + subtree |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg_model.py -q
uv run ruff check src tests
```

---

## Tiêu chí xong

- [ ] `Z_L` khác nhau khi đổi level.
- [ ] Mean-pool L2 chỉ dùng node trong subtree.
- [ ] L3 dùng history (hoặc xấp xỉ có ghi chú).
- [ ] Có log norm/cosine theo level.

---

## Cạm bẫy

- **Đừng lấy `H_tree[b, anchor]` cho L2.** Anchor L2 là container; cần pool subtree.
- **Đừng quên mask padding** khi mean-pool, nếu không vector bị kéo về 0 bởi node giả.
- **Đừng để history encoder học trên pad token.** `pack_padded_sequence` hoặc masked mean.
- **Đừng dùng chung `anchor` cho cả 3 level.** Mỗi level có anchor riêng trong JSONL; nếu
  sau này một hàng chứa cả 3, phải lưu 3 anchor id.
