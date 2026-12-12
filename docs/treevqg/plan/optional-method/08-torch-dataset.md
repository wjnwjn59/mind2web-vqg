# Ngày 8 — Torch dataset & collator

**Mục tiêu:** biến JSONL TreeVQG thành batch tensor cho model, không cần đọc lại HTML.

**Input:** `data/processed/treevqg/v0/<split>/examples.jsonl`.
**Output:** `treevqg/model/data.py` + test shape/padding.

**File mới:** `src/mind2web_vqg/treevqg/model/__init__.py`, `model/data.py`.
**Test:** `tests/test_treevqg_model.py`.

---

## 1. Chọn feature cho mỗi node

Tối thiểu (đủ cho §4.1 của paper):

| Feature | Kiểu | Ghi chú |
| --- | --- | --- |
| `tag_id` | int | vocab từ tập train, `<unk>` cho tag lạ |
| `role_id` | int | vocab role |
| `label_ids` | list[int] | tokenize label, cắt `max_label_tokens` |
| `clickable` | 0/1 | |
| `depth` | int | chuẩn hoá / `max_depth` |
| `preorder` | int | chuẩn hoá / N |
| `postorder` | int | chuẩn hoá / N |
| `bbox` | 4 float | `[0,1]`; `[0,0,0,0]` + `has_bbox=0` nếu null |
| `parent` | int | `-1` cho root |

Không đưa `attrs` thô vào tensor; nếu cần `class`, hash thành id riêng sau.

---

## 2. `TreeVQGDataset`

Khung:

```python
class TreeVQGDataset(Dataset):
    def __init__(self, path, tokenizer, *, max_nodes=256, max_label_tokens=16):
        self.rows = read_jsonl(path)
        self.tokenizer = tokenizer
        self.max_nodes = max_nodes
        ...

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        tree = row["tree"]
        nodes = tree["nodes"][: self.max_nodes]
        # anchor id phải còn sau khi cắt: nếu không, giữ path + subtree
        features = {
            "tag_ids": ...,
            "role_ids": ...,
            "label_ids": ...,
            "clickable": ...,
            "depth": ...,
            "preorder": ...,
            "postorder": ...,
            "bbox": ...,
            "parent": ...,
        }
        return {
            "nodes": features,
            "anchor": tree["anchor"],
            "level": LEVELS.index(row["level"]),
            "image": row["image"],
            "input": row["input"],
            "target": row["target"],
            "answer": row["answer"],
        }
```

**Cắt node an toàn:** dùng `UiTree.from_dict(row["tree"])` rồi `pruned(max_nodes, anchor=...)`
để không bao giờ mất anchor. `tree` trong JSONL đã prune theo `--max-tree-nodes`; dataset
torch có thể prune nhỏ hơn cho batch.

---

## 3. Collator

```python
def collate(batch, *, pad_id=0):
    max_nodes = max(len(item["nodes"]["tag_ids"]) for item in batch)
    # pad mọi tensor tới max_nodes
    # mask[b, i] = 1 nếu node thật
    # parent: node ảo -> -2 (không phải root)
    return {
        "nodes": padded,
        "node_mask": mask,          # [B, N]
        "anchor": tensor([...]),    # [B]
        "level": tensor([...]),     # [B]
        "images": [item["image"] for item in batch],
        "targets": [item["target"] for item in batch],
    }
```

Quy ước index:

- `parent = -1` cho root;
- `parent = -2` cho padding (không nối vào cây);
- `anchor` luôn hợp lệ sau prune.

---

## 4. Test

`tests/test_treevqg_model.py`:

```python
def test_dataset_item_shapes():
    ds = TreeVQGDataset(fixture_path, tokenizer=FakeTokenizer())
    item = ds[0]
    assert item["level"] in (0, 1, 2)
    assert item["anchor"] < len(item["nodes"]["tag_ids"])

def test_collator_pads_and_masks():
    batch = collate([ds[0], ds[1]])
    assert batch["nodes"]["tag_ids"].shape[0] == 2
    assert batch["node_mask"].sum() == sum(len(ds[i]["nodes"]["tag_ids"]) for i in range(2))

def test_pruning_keeps_anchor():
    ...
```

Không cần torch GPU; CPU đủ.

---

## 5. Lưu ý tokenizer

- VLM thật (Qwen) có tokenizer; giai đoạn đầu có thể dùng tokenizer của base model.
- Nếu chưa muốn gắn tokenizer, dùng `label → hash bucket` tạm để test shape; thay sau.
- Không tokenize cả outline trong `input`; model học cấu trúc qua node features, còn `input`
  chỉ dùng cho baseline text.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/model/data.py` | mới |
| `treevqg/model/__init__.py` | export dataset/collator |
| `tests/test_treevqg_model.py` | mới |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg_model.py -q
uv run ruff check src tests
```

---

## Tiêu chí xong

- [ ] `Dataset` đọc được JSONL thật, trả item có `nodes` + `level` + `anchor`.
- [ ] Collator pad/mask đúng; batch 2 mẫu in shape hợp lý.
- [ ] Prune không làm mất anchor.
- [ ] Test chạy CPU, < 5 giây.

---

## Cạm bẫy

- **Đừng pad bằng node giả có `parent=0`.** Nó sẽ nối vào root và làm hỏng attention.
  Dùng `parent=-2` + mask.
- **Đừng cắt `nodes[:max_nodes]` thô.** Anchor có thể nằm ngoài; luôn prune theo anchor
  hoặc đảm bảo anchor < max_nodes.
- **Đừng đưa `bbox=null` thành `[0,0,0,0]` mà không có cờ.** Thêm `has_bbox`.
- **Đừng tokenize label bằng tokenizer của model generate** nếu sau này dùng encoder riêng;
  tách `NodeTokenizer` để đổi độc lập.
