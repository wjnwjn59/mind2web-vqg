# Ngày 3 — Đo và chỉnh việc chọn 3 level

**Mục tiêu:** L1/L2/L3 có ý nghĩa trên phần lớn action: L1 là control liên quan task, L2 là
container chứa L1, L3 là toàn màn hình + lịch sử.

**Input:** 200 action đã build (`--limit 200`).
**Output:** bảng phân bố anchor + 20 mẫu review tay + chỉnh `levels.py` nếu cần.

**File chính:** `src/mind2web_vqg/treevqg/levels.py`.

---

## 1. Build 200 action

```bash
uv run m2w-build-treevqg --split test_task --limit 200
```

Đọc `stats.json`:

```json
{
  "by_level": {"L1": 198, "L2": 175, "L3": 200},
  "tree": {"mean_nodes": 240.1, "max_nodes": 1400, "mean_max_depth": 11.8}
}
```

Kỳ vọng:

- `L3` ≈ 100% (luôn có root);
- `L1` > 90%;
- `L2` > 75% (một số cây không có container đủ 2 control).

Nếu lệch nhiều, đọc `skipped` để biết level nào bị bỏ.

---

## 2. Bảng phân bố anchor

Script tạm:

```python
import json
from collections import Counter

rows = [json.loads(l) for l in open("data/processed/treevqg/test_task/examples.jsonl", encoding="utf-8")]
for level in ("L1", "L2", "L3"):
    subset = [r for r in rows if r["level"] == level]
    tags = Counter(r["meta"]["anchor_tag"] for r in subset)
    depths = Counter(r["meta"]["anchor_depth"] for r in subset)
    matched = sum(r["meta"]["target_matched"] for r in subset)
    labelled = sum(bool(r["meta"]["anchor_label"]) for r in subset)
    print(f"\n{level}: n={len(subset)} target_matched={matched} labelled={labelled}")
    print(" tags:", tags.most_common(8))
    print(" depths:", sorted(depths.items()))
```

Ghi lại và so với kỳ vọng:

| Level | Kỳ vọng tag | Kỳ vọng depth |
| --- | --- | --- |
| L1 | `button`, `a`, `input`, `select` | sâu nhất trong cây |
| L2 | `form`, `div`, `section`, `table`, `nav` | giữa cây |
| L3 | `document` | 0 |

Nếu L1 toàn `document`/`html`/`body` → band chọn sai.
Nếu L2 toàn `div` rỗng hoặc `document` → `container_candidates` quá lỏng.

---

## 3. Review tay 20 mẫu

Lấy 7 L1 + 7 L2 + 6 L3, mở ảnh tương ứng (`row["image"]`) và trả lời:

- **L1:** anchor có phải là thứ người dùng sẽ bấm/gõ cho task này không? Nếu không, vì sao
  (`target_matched=false`? target rơi ngoài band?).
- **L2:** container có thật sự chứa L1 không? Nhãn container có đọc được không?
- **L3:** câu hỏi về số bước có đúng với lịch sử không?

Ghi pass/fail theo bảng:

| Mẫu | Level | Pass? | Lý do | Hướng sửa |
| --- | --- | --- | --- | --- |
| 1 | L1 | ✅ | | |
| 2 | L2 | ❌ | container là `div` không tên | dùng heading làm label |

---

## 4. Ba nút chỉnh trong `levels.py`

### 4.1 `DepthBands`

Mặc định `(8, 12)` cho element, `(4, 8)` cho container. `resolve_bands` tự rescale khi
band rỗng. Nếu dữ liệu thật có `max_depth` ~12, giữ nguyên. Nếu ~20, cân nhắc nới:

```python
DepthBands(element=(10, 18), container=(5, 12))
```

Chỉ đổi khi bảng phân bố cho thấy band cũ bỏ sót control.

### 4.2 `element_candidates`

Hiện ưu tiên node `clickable` trong band, fallback node có label. Nếu L1 hay chọn link
điều hướng không liên quan task, thử:

- ưu tiên node có `target_node` (đã làm sẵn);
- loại node trong `<nav>`/`<header>` khi target không ở đó;
- yêu cầu label không rỗng.

### 4.3 `choose_container_anchor`

Hiện lấy ancestor gần nhất có ≥1 interactive descendant. Nếu L2 hay là `main`/`body`:

- yêu cầu `_interactive_count >= 2`;
- bỏ qua container có depth < 3;
- nếu không có, fallback container lớn nhất trong band.

Mỗi thay đổi phải kèm test trong `tests/test_treevqg.py`.

---

## 5. Đo lại

```bash
uv run m2w-build-treevqg --split test_task --limit 200
uv run pytest tests/test_treevqg.py -q
```

So sánh bảng trước/sau. Không chấp nhận “nhìn đẹp hơn” mà không có số.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/levels.py` | `DepthBands`, `element_candidates`, `container_candidates`, `choose_*` |
| `treevqg/templates.py` | chỉ sửa nếu câu hỏi L2 không đọc được vì label |
| `tests/test_treevqg.py` | test cho quy tắc mới |

---

## Tiêu chí xong

- [ ] Bảng phân bố `tags` + `depths` cho cả 3 level.
- [ ] 20 mẫu review tay, có tỉ lệ pass.
- [ ] L1 > 90%, L2 > 75% trên 200 action.
- [ ] Test + lint xanh.

---

## Cạm bẫy

- **Đừng tối ưu theo một website.** Mind2Web có nhiều site; sửa cho một site có thể làm
  hỏng site khác. Đo trên ít nhất 3 domain.
- **L2 không nhất thiết là “form”.** Card, toolbar, table row đều hợp lệ.
- **Đừng dùng `target_matched` làm thước đo duy nhất.** L1 có thể đúng dù target không
  match (khi metadata thiếu), và ngược lại.
