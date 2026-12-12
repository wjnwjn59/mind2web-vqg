# Ngày 10 — Vision encoder + fusion

**Mục tiêu:** mã hoá screenshot (toàn trang + ROI quanh anchor) và hợp nhất với `H_tree`
thành một biểu diễn đa phương thức.

**Input:** ảnh JPEG full-page, `anchor` bbox (nếu có), `H_tree` từ Ngày 9.
**Output:** `treevqg/model/vision.py` + fusion; đo VRAM.

---

## 1. Chọn backbone

Ba lựa chọn, tăng dần độ phức tạp:

| Cách | Khi nào | Ghi chú |
| --- | --- | --- |
| ViT nhỏ (`vit_small_patch16_224` hoặc `google/vit-base`) | MVP, 24 GB | nhanh, dễ debug |
| Vision tower của Qwen2.5-VL/Qwen3.5 | khi muốn dùng chung với decoder | nặng hơn |
| CLIP vision + projection | khi cần so sánh retrieval | đơn giản |

Khởi điểm: ViT-base, ảnh resize cạnh dài 768–1024. Full-page 1280×12k px **không** đưa
nguyên vào ViT — cắt ROI hoặc resize.

---

## 2. ROI crop

Với anchor có bbox:

1. mở rộng box 20–30% mỗi phía;
2. clamp vào kích thước ảnh;
3. crop + resize 224×224;
4. encode thành `e_roi`.

Không có bbox:

- L1/L2: dùng nửa trên/dưới? Không. Dùng **toàn ảnh resize** + để model tự tìm.
- L3: toàn ảnh là đúng.

Nếu lấy box từ Ngày 5, nhớ áp dụng tỉ lệ `source_size → image_size`.

---

## 3. Fusion

Hai cách, chọn một và ghi lý do:

### A. Concat + MLP (đơn giản)

```python
z = torch.cat([h_anchor, e_roi, e_global], dim=-1)
z = self.fuse(z)   # Linear(3D, D)
```

`h_anchor = H_tree[b, anchor]`.

### B. Cross-attention (gần paper hơn)

```python
# tree nodes attend to visual tokens
z = self.cross(
    query=H_tree,
    key=e_visual_tokens,      # [B, T, D]
    value=e_visual_tokens,
    key_padding_mask=~visual_mask,
)
```

Sau đó lấy `z[b, anchor]` làm biểu diễn đa phương thức.

Khởi điểm A; B khi A đã chạy và còn ngân sách.

---

## 4. Code khung

```python
class VisionEncoder(nn.Module):
    def __init__(self, backbone_name="google/vit-base-patch16-224", d_model=384):
        super().__init__()
        from transformers import ViTModel
        self.backbone = ViTModel.from_pretrained(backbone_name)
        self.proj = nn.Linear(self.backbone.config.hidden_size, d_model)

    def forward(self, pixel_values):
        out = self.backbone(pixel_values=pixel_values).last_hidden_state
        return self.proj(out)          # [B, T, D]
```

Nếu không muốn tải weights lúc test: cho phép `backbone_name=None` và dùng `nn.Conv2d`
stem giả để test shape.

---

## 5. Xử lý ảnh

- Dùng `PIL.Image.open(...).convert("RGB")`.
- Resize giữ tỉ lệ, pad/center-crop theo yêu cầu backbone.
- Normalize theo `AutoImageProcessor` của backbone (không hard-code mean/std).
- Batch ảnh full-page rất tốn RAM; cache tensor resize ra `.pt` nếu cần chạy nhiều epoch.

---

## 6. Test + đo

```python
def test_vision_encoder_shapes():
    enc = VisionEncoder(backbone_name=None, d_model=32)
    out = enc(torch.randn(2, 3, 224, 224))
    assert out.shape[0] == 2 and out.shape[-1] == 32

def test_fusion_shapes():
    z = model.fuse_tree_image(h_tree, e_visual, anchor)
    assert z.shape == (B, D)
```

Đo:

```python
torch.cuda.reset_peak_memory_stats()
model(batch)
print(torch.cuda.max_memory_allocated() / 2**30, "GB")
```

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/model/vision.py` | mới: backbone, ROI crop, resize |
| `treevqg/model/net.py` | fusion (hoặc để trong `vision.py`) |
| `tests/test_treevqg_model.py` | test shape/fusion |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg_model.py -q
uv run ruff check src tests
```

---

## Tiêu chí xong

- [ ] Vision encoder chạy batch 2 ảnh 224×224.
- [ ] ROI crop đúng toạ độ trên 5 ảnh kiểm tra bằng mắt.
- [ ] Fusion ra `[B,D]`; có số đo VRAM cho batch 1/2.
- [ ] Không có `flash-attn`.

---

## Cạm bẫy

- **Đừng resize ảnh full-page thành 224×224** rồi hỏi chữ trên nút: chữ sẽ mất. Dùng ROI.
- **Đừng quên `source_size` vs `image_size`.** Ảnh đã downscale khi export.
- **Đừng đóng băng backbone mà không ghi lại.** Nếu freeze, ghi `requires_grad=False` và
  số tham số train được.
- **VRAM của ViT tăng theo bình phương số patch.** 1024×1024 có thể tốn hơn bạn nghĩ; đo
  trước khi tăng.
