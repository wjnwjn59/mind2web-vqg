# Ngày 5 — Bbox / A11y thật (hoặc quyết định bỏ)

**Mục tiêu:** trả lời dứt khoát: có lấy được toạ độ + role chuẩn cho **mọi** node không,
hay chỉ giữ bbox cho node có metadata? Kết quả ảnh hưởng đến câu hỏi `region` và encoder
sau này.

**Input:** 10–20 action + ảnh gốc.
**Output:** hoặc (A) pipeline bbox mới, hoặc (B) quyết định “region là opt-in” có ghi lý do.

---

## 0. Sự thật cần chấp nhận trước

Mind2Web cung cấp:

- `cleaned_html` / `raw_html`: DOM **đã bị strip CSS, font, asset**;
- `pos_candidates[*].attributes.bounding_box_rect`: box chỉ cho **candidate**, không cho
  mọi node;
- ảnh screenshot thật do Multimodal-Mind2Web chụp.

Vì vậy render lại `raw_html` bằng Playwright **không tái tạo đúng ảnh gốc**: layout sẽ
khác. Box lấy từ render là box *cấu trúc*, không phải box trên ảnh. Đừng bán nó như ground
truth.

---

## 1. Ba lựa chọn

### A. Chỉ dùng box có sẵn (khuyên dùng cho MVP+)

- Node nào có `bounding_box_rect` / `bbox` trong attrs thì giữ.
- Nối thêm box từ `pos_candidates` khi tag + label khớp node.
- Câu hỏi `region` chỉ sinh khi node có box.

Ưu: rẻ, đúng nguồn, không lừa mình. Nhược: ít mẫu region.

### B. Playwright + JS đo box (chỉ khi cần)

Render `raw_html`, inject:

```js
() => Array.from(document.querySelectorAll("*")).map((el, i) => {
  const r = el.getBoundingClientRect();
  return {
    index: i,
    tag: el.tagName.toLowerCase(),
    role: el.getAttribute("role"),
    label: (el.getAttribute("aria-label") || el.textContent || "").trim().slice(0, 80),
    bbox: [r.x, r.y, r.width, r.height],
  };
})
```

Rồi match với node trong `UiTree` theo `(tag, label, thứ tự)`.

**Bắt buộc:** đánh dấu `bbox_source = "playwright"` và kiểm tra 10 ảnh bằng mắt. Nếu box
lệch quá nhiều, quay lại A.

### C. OCR / detect trên ảnh (không khuyên)

Nặng, cần model, không cần cho MVP.

---

## 2. Nếu chọn A: việc cụ thể

1. Kiểm tra tỉ lệ node có box:
   ```python
   from mind2web_vqg.treevqg.parse import parse_html
   # đếm node.bbox is not None / len(tree)
   ```
2. Thêm hàm join candidate → node trong `build.py`:
   - candidate có `tag`, `attributes.text/aria_label`, `bounding_box_rect`;
   - tìm node khớp tag + label (dùng `levels.target_node` cho target; mở rộng cho mọi
     candidate).
3. Ghi `meta.bbox_coverage = số node có box / tổng node`.
4. Bật lại câu hỏi `region` trong `templates.question_for_level` khi `node.bbox` có.

## 3. Nếu chọn B: việc cụ thể

1. Tái dùng `data/render_html.py` (đã có Playwright).
2. Viết `treevqg/enrich.py`: `enrich_with_playwright(tree, html) -> UiTree`.
3. Chạy trên 10 action, so box với ảnh gốc; ghi bảng lệch.
4. Chỉ tích hợp nếu ≥ 8/10 chấp nhận được.

---

## 4. Quyết định phải ghi lại

Dù chọn gì, thêm vào `docs/treevqg/README.md` mục “Giới hạn”:

```markdown
- Bbox: <A|B|C>. Nguồn: <metadata|playwright>. Coverage: <%>. Độ tin cậy: <cao/thấp>.
```

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/parse.py` | đọc thêm thuộc tính box nếu có |
| `treevqg/build.py` | join candidate box, `meta.bbox_coverage` |
| `treevqg/templates.py` | bật câu hỏi `region` |
| `treevqg/enrich.py` | mới, chỉ nếu chọn B |
| `docs/treevqg/README.md` | ghi quyết định |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg.py -q
uv run m2w-build-treevqg --split test_task --limit 20
# đọc stats: bbox_coverage
```

---

## Tiêu chí xong

- [ ] Có quyết định A/B/C kèm lý do và số liệu coverage.
- [ ] Nếu A: câu hỏi region chỉ sinh khi có box; test cho trường hợp không box.
- [ ] Nếu B: có bảng so 10 box với ảnh; không tuyên bố “chính xác” khi chưa kiểm.
- [ ] Docs ghi rõ giới hạn.

---

## Cạm bẫy

- **Đừng giả box 0,0,0,0.** Encoder sẽ học nhiễu. Dùng `bbox: null` + `has_bbox` ngầm
  (null là đủ).
- **Đừng dùng toạ độ DOM làm toạ độ ảnh** khi ảnh đã downscale. `image_size` vs `source_size`
  phải được áp dụng (xem `data/vqg.py::relative_region`).
- **Playwright trên server không có màn hình** vẫn chạy headless được, nhưng cần
  `playwright install chromium`.
- **Đừng để Ngày 5 chặn Ngày 6–7.** Nếu không khả thi, chọn A và đi tiếp.
