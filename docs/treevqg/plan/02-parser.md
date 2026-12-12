# Ngày 2 — Đo và sửa parser HTML

**Mục tiêu:** parser `cleaned_html → UiTree` đủ tốt trên 50–200 action thật: không nuốt
node, không gán sai cha, label đọc được.

**Input:** 50–200 action đã export ảnh; danh sách lỗi `P*` từ Ngày 1.
**Output:** parser + test tái hiện lỗi; một bảng số liệu parser.

**File chính:** `src/mind2web_vqg/treevqg/parse.py`, `tests/test_treevqg.py`.

---

## 1. Đo trước khi sửa

Tạo script tạm (không cần commit) hoặc notebook:

```python
from collections import Counter
from mind2web_vqg.data.load import iter_split
from mind2web_vqg.treevqg.parse import parse_html, tree_stats

counts, depths, labels = Counter(), [], []
for instance in iter_split("test_task"):
    for action in instance.get("actions") or []:
        html = action.get("cleaned_html") or ""
        if not html:
            counts["no_html"] += 1
            continue
        tree = parse_html(html)
        stats = tree_stats(tree)
        counts["trees"] += 1
        depths.append(stats["max_depth"])
        labelled = sum(1 for n in tree.nodes if tree.label(n.id))
        labels.append(labelled / max(stats["nodes"], 1))
        for node in tree.nodes:
            counts[f"tag:{node.tag}"] += 1
```

Ghi lại:

| Số đo | Ý nghĩa | Kỳ vọng |
| --- | --- | --- |
| `trees` | số cây parse được | = số action có HTML |
| `mean max_depth` | độ sâu trung bình | 8–20 |
| `labelled / nodes` | tỉ lệ node đọc được tên | > 0.25 |
| top 10 `tag:` | cấu trúc phổ biến | `div`, `span`, `a`, `input` |
| thời gian / 100 cây | parser có nhanh không | < 5 giây |

Nếu `mean max_depth < 5`, nghi ngờ parser nuốt node (thường do implied end tag).

---

## 2. Ba lỗi thường gặp và cách sửa

### 2.1 Nuốt node vì implied end tag

`<li>`, `<p>`, `<td>`, `<option>` có thể không có `</li>`; parser phải tự đóng khi gặp
tag cùng loại. Code đã có `AUTO_CLOSE` + `P_CLOSERS`. Nếu vẫn sai, thêm tag vào
`AUTO_CLOSE` và viết test:

```python
def test_implied_end_tag_keeps_siblings():
    tree = parse_html("<ul><li>One<li>Two</ul>")
    assert [n.label for n in tree.nodes if n.tag == "li"] == ["One", "Two"]
```

### 2.2 Text dính vào container

`handle_data` chỉ gán text cho node trên cùng của stack. Nếu một `div` có text trực tiếp
trước `span`, label của `div` sẽ là text đó — đúng. Nếu text nằm trong `span`, `div` lấy
qua `UiTree.label` (fallback BFS). Đừng gán text cho **mọi** ancestor: sẽ làm container
mang cả câu dài.

### 2.3 Tag lạ / HTML hỏng

`HTMLParser` không ném lỗi với hầu hết HTML hỏng, nhưng:

- tag không khớp → `handle_endtag` tìm ngược stack; nếu không thấy thì bỏ qua;
- cây quá lớn → `max_nodes=5000`, phần dư bị `_overflow` bỏ;
- `<script>/<style>/<svg>/<head>` bị skip.

Thêm test cho một đoạn HTML hỏng thật từ dataset (copy 1 action vào fixture).

---

## 3. Kiểm tra “cây có đúng không” bằng mắt

Chọn 10 action, render outline:

```python
from mind2web_vqg.data.load import iter_split
from mind2web_vqg.treevqg.parse import parse_html

for instance in iter_split("test_task"):
    for action in (instance.get("actions") or [])[:1]:
        tree = parse_html(action.get("cleaned_html") or "")
        print(tree.outline(max_lines=40))
        break
    break
```

Đối chiếu với ảnh screenshot cùng action: các khối lớn (nav, form, card, footer) phải xuất
hiện đúng thứ tự lồng nhau.

---

## 4. Thêm test hồi quy

Mỗi lỗi sửa xong phải có **một test nhỏ** trong `tests/test_treevqg.py`:

```python
def test_regression_<mô_tả_lỗi>():
    tree = parse_html("<...html tối thiểu...>")
    assert ...
```

Không dùng HTML 200 dòng; cắt còn 5–10 dòng chứa đúng lỗi.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/parse.py` | `AUTO_CLOSE`, `P_CLOSERS`, `handle_*`, `parse_bbox` |
| `treevqg/schema.py` | chỉ sửa nếu label/role sai ở tầng node |
| `tests/test_treevqg.py` | test hồi quy |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg.py -q
uv run ruff check src tests
```

---

## Tiêu chí xong

- [ ] Có bảng số liệu trước/sau trên cùng 50–200 action.
- [ ] Mỗi lỗi `P*` từ Ngày 1 có test hồi quy.
- [ ] `mean max_depth` và `labelled/nodes` không tệ hơn trước.
- [ ] Không sửa `templates.py` trong ngày này.

---

## Cạm bẫy

- **Đừng parse `raw_html` mặc định.** `raw_html` lớn hơn nhiều và chứa cả `<script>`;
  `cleaned_html` là bản đã prune, đúng với pipeline. Chỉ dùng `--html raw` để so sánh.
- **Đừng lưu toàn bộ cây vào JSONL khi debug.** Dùng `tree.outline()` để đọc.
- **Đừng tối ưu tốc độ trước.** Với 1–2 vạn action, parser stdlib đủ nhanh; đúng cấu trúc
  quan trọng hơn.
