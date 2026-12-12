# Ngày 4 — Sinh câu hỏi bằng LMM (thay template)

**Mục tiêu:** thêm chế độ sinh câu hỏi bằng LLM/LMM, giữ nguyên schema JSONL, không phá chế
độ luật hiện có.

**Input:** 20–50 mẫu đã build bằng template (Ngày 3).
**Output:** `m2w-build-treevqg --synth llm` sinh câu hỏi đa dạng hơn; có cache + thống kê lỗi.

**File mới:** `src/mind2web_vqg/treevqg/synth.py`.

---

## 1. Thiết kế chế độ

Thêm tham số CLI:

```bash
uv run m2w-build-treevqg --split test_task --limit 20 \
  --synth llm --synth-model api/gpt-4o-mini
```

Quy tắc:

- `--synth rule` (mặc định): hành vi hiện tại, không gọi mạng.
- `--synth llm`: gọi model cho từng `(level, anchor)`; nếu lỗi/không parse được → fallback
  về template và ghi `meta.synth = "fallback"`.
- Không bao giờ để một câu LLM không có `answer`.

---

## 2. Prompt

Dùng `tree.outline(anchor=...)` đã có. Mỗi level một prompt, yêu cầu **JSON**:

```text
You generate ONE visual question about a web UI.
Level: {level_name}
Task: {task}
Completed steps: {steps or "none"}
UI tree (anchor marked with *):
{outline}

Rules:
- The answer must be visible on the screenshot (L1/L2) or follow from the steps (L3).
- Do not ask about anything outside the marked scope.
- Do not repeat the task verbatim.
Return JSON only: {"question": "...", "answer": "..."}
```

Gợi ý khác biệt theo level:

| Level | Nhấn mạnh |
| --- | --- |
| L1 | chức năng của control, nhãn, loại control, vị trí |
| L2 | quan hệ giữa các element trong container |
| L3 | tiến độ, bước đã xong, kiểm tra an toàn |

---

## 3. Cài đặt `synth.py`

Khung gợi ý:

```python
from dataclasses import dataclass

@dataclass
class SynthResult:
    question: str
    answer: str
    synth: str          # "llm" | "fallback"
    model: str
    error: str = ""

def synthesize(example, tree, anchor, level, context, *, model, cache) -> SynthResult:
    prompt = build_synth_prompt(tree, anchor, level, context)
    key = sha256(prompt.encode()).hexdigest()
    if key in cache:
        return cache[key]
    try:
        raw = model.generate(prompt, image=example.get("image"))
        question, answer = parse_json_response(raw)
        result = SynthResult(question, answer, "llm", model.name)
    except Exception as error:
        question, answer = rule_question(...)  # templates.py
        result = SynthResult(question, answer, "fallback", model.name, str(error))
    cache[key] = result
    return result
```

Điểm quan trọng:

- **Cache theo hash prompt** (JSON file trong `outputs/treevqg_synth_cache/`) để chạy lại
  không tốn tiền.
- **Validate**: câu hỏi phải kết thúc `?`, 3–40 từ, answer không rỗng; nếu không → fallback.
- **Không tin answer LLM cho L1/L2**: đối chiếu answer với label/role của anchor; nếu khác
  xa, đánh dấu `meta.answer_verified = false` để lọc sau.
- Ghi `meta.synth`, `meta.synth_model`, `meta.synth_error`.

---

## 4. Nối vào `build.py`

Tách một hàm nhỏ:

```python
def make_question(tree, anchor, level, context, *, mode, model, cache, element_anchor):
    if mode == "rule":
        return rule_question(...)
    return synthesize(...)
```

Nhớ truyền `element_anchor=anchors.get("L1")` cho L2 như hiện tại.

---

## 5. Đo chất lượng

Chạy 20 mẫu:

```bash
uv run m2w-build-treevqg --split test_task --limit 20 --synth llm --synth-model api/gpt-4o-mini

# Đo độ đa dạng của câu hỏi tham chiếu (dùng target làm "prediction" tạm):
uv run python - <<'PY'
import json
from mind2web_vqg.metrics import compute_metrics
rows = [json.loads(l) for l in open("data/processed/treevqg/test_task/examples.jsonl", encoding="utf-8")]
for row in rows:
    row["prediction"] = row["target"]
m = compute_metrics(rows)
print("unique", m["unique_ratio"], "self_bleu", m["self_bleu"], "well_formed", m["well_formed_rate"])
PY
```

So sánh với rule:

| Metric | Rule | LLM | Ghi chú |
| --- | --- | --- | --- |
| `unique_ratio` | | | cao hơn = đa dạng hơn |
| `self_bleu` | | | thấp hơn = ít lặp mẫu |
| `well_formed_rate` | | | phải giữ > 0.9 |
| `% fallback` | — | | < 10% là tốt |

Đọc 10 câu LLM: câu nào **trả lời được bằng ảnh**? Câu nào chỉ lặp task?

---

## 6. Test không cần API

Trong `tests/test_treevqg.py` thêm một fake model:

```python
class FakeModel:
    name = "fake"
    def generate(self, prompt, image=None):
        return '{"question": "What is the save button labelled?", "answer": "Save"}'
```

Kiểm tra:

- synth trả đúng cặp Q/A;
- response hỏng → fallback template;
- cache hit không gọi model lần 2.

---

## File chạm vào

| File | Việc |
| --- | --- |
| `treevqg/synth.py` | mới: prompt, gọi model, parse JSON, cache, fallback |
| `treevqg/build.py` | thêm `--synth`, `--synth-model`, gọi `make_question` |
| `treevqg/templates.py` | giữ làm fallback |
| `tests/test_treevqg.py` | fake model + fallback + cache |

---

## Lệnh kiểm tra

```bash
uv run pytest tests/test_treevqg.py -q
uv run ruff check src tests
uv run m2w-build-treevqg --split test_task --limit 20 --synth llm --synth-model api/gpt-4o-mini
```

---

## Tiêu chí xong

- [ ] `--synth rule` vẫn cho kết quả y hệt trước (không regression).
- [ ] `--synth llm` cho ra cùng schema, có `meta.synth`.
- [ ] Response hỏng luôn fallback, không crash cả split.
- [ ] Có cache; chạy lần 2 không gọi API.
- [ ] Có bảng so sánh rule vs LLM trên 20 mẫu.

---

## Cạm bẫy

- **Đừng gọi API trong vòng lặp không cache.** 200 action × 3 level = 600 request; lỗi
  giữa chừng là mất tiền.
- **Đừng yêu cầu model trả lời câu hỏi.** Ngày 4 chỉ sinh câu hỏi; answer lấy từ metadata
  hoặc LLM trả kèm và được kiểm tra.
- **Đừng để LLM đổi level.** Prompt phải nói rõ scope; nếu câu hỏi L1 nhắc cả trang, đánh
  dấu để lọc ở Ngày 6.
- **Qwen3.5 có thể “think”**; dùng `enable_thinking=False` (đã có trong `models/vlm.py`).
