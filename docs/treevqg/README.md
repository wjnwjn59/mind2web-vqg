# TreeVQG — dataset & benchmark

> **Mới bắt đầu? Đọc [`start-here.md`](start-here.md) trước.** File đó liệt kê các bước
> cần làm theo thứ tự (kèm lệnh chạy và điều kiện qua bước) và giải thích từng file trong
> repo làm gì, khi nào cần sửa.

Tài liệu này nối **`docs/document.pdf`** (đề xuất *TreeVQG: Tree-Conditioned Visual
Question Generation across Hierarchical UI Contexts*) với code trong repo.

**Phạm vi của repo:** xây **dataset** và **benchmark** cho câu hỏi có điều kiện cấu trúc ở
3 mức. Phần *method học* của paper (Structural Transformer Encoder, Vision Encoder, Dual
Contrastive Loss, Center Loss, trainer) **không triển khai** và không nằm trong kế hoạch
chính; tài liệu tham khảo để ở [`plan/optional-method/`](plan/optional-method/).

> **Chốt phạm vi (03/12/2026):** repo chỉ làm **benchmark**, **không train**. Kế hoạch chi
> tiết — prompt v2, validator, answerer, model matrix, metric, human eval — ở
> [`benchmark-only-plan.md`](benchmark-only-plan.md).

| Mức | Tên | Neo (anchor) | Câu hỏi trả lời điều gì |
| --- | --- | --- | --- |
| `L1` | Element | một node lá / control | "Nút này là gì, chữ gì, ở đâu?" |
| `L2` | Container | một subtree (form, card, toolbar) | "Trong form/card này, field nào làm việc X?" |
| `L3` | Workflow | root + lịch sử action | "Đã xong bước nào, còn ở trang nào?" |

Trạng thái hiện tại: **MVP chạy được end-to-end** (parse HTML → chọn 3 anchor → sinh câu
hỏi → JSONL → eval bằng backend API/VLM sẵn có), và **Bench v1** đã có 6 type câu hỏi trên
`test_task` (120 câu, 20 website/type) kèm gallery để kiểm tra bằng mắt. Review 30 mẫu Qwen
cho thấy generator còn yếu ở container/sibling; việc tiếp theo là **prompt v2 + validator +
answerer + model matrix**, không train. Xem [`benchmark-only-plan.md`](benchmark-only-plan.md)
và [`proposal-v1.md`](proposal-v1.md).

---

## 1. Paper ↔ code

| Mục trong paper | Module / file | Trạng thái |
| --- | --- | --- |
| §3 Problem formulation `S = (I, T, H)`, `P(Q \| I,T,H,L)` | `treevqg/schema.py` (`UiTree`), `treevqg/templates.py` (`LevelContext`) | ✅ MVP |
| §5.1 bước 1 — parse HTML/A11y tree | `treevqg/parse.py` | ✅ DOM tree (chưa phải A11y/Playwright) |
| §4.3 / §5.1 bước 2 — 3-level partitioning | `treevqg/levels.py` | ✅ theo depth + interactive descendants |
| §5.1 bước 3 — LMM generation + contrastive filter | `treevqg/templates.py` | ⚠️ MVP dùng luật; LMM/filter là Ngày 4–6 |
| Dataset synthesis | `treevqg/build.py` | ✅ JSONL + `stats.json` |
| **Bench v1 (6 type câu hỏi)** | `treevqg/bench.py`, `bench_eval.py`, `visualize.py` | ✅ 120 row `test_task` + runner Qwen (see [`bench-v1.md`](bench-v1.md)) |
| H2 clarification track | `treevqg/clarify.py`, `clarify_audit.py`, `clarify_metrics.py` | ✅ v0 (`test_task`; see [`clarify.md`](clarify.md)) |
| §5.2 BLEU-4 / METEOR / ROUGE-L / CIDEr / DEHN | `metrics.py` | ⚠️ có BLEU-4, ROUGE-L, chrF, answerability; METEOR/CIDEr là optional |
| Human rating (AMT) | `docs/treevqg/plan/08-human-validation.md` | 🔜 Ngày 8 (protocol + script) |
| Evaluation protocol | `docs/treevqg/plan/10-eval-protocol.md` | 🔜 Ngày 10 |
| Baselines | `docs/treevqg/plan/11-baselines.md` | 🔜 Ngày 11 |
| Dataset audit | `docs/treevqg/plan/09-dataset-audit.md` | 🔜 Ngày 9 |
| Splits & leakage | `docs/treevqg/plan/12-splits-leakage.md` | 🔜 Ngày 12 |
| Release package | `docs/treevqg/plan/13-release-package.md` | 🔜 Ngày 13 |
| §4.1 Structural Transformer Encoder | — | ⏸️ ngoài phạm vi (optional) |
| §4.2 Vision Encoder | — | ⏸️ ngoài phạm vi (optional) |
| §4.3 Hierarchical Anchor Controller | — | ⏸️ ngoài phạm vi (optional) |
| §4.4 CE + Dual Contrastive + Center loss | — | ⏸️ ngoài phạm vi (optional) |
| Train | — | ⏸️ ngoài phạm vi (optional) |

> Pipeline phẳng cũ (`data/vqg.py`, `m2w-eval`) vẫn giữ làm **baseline** để so sánh; không
> xoá.

---

## 2. Luồng dữ liệu

```
data/raw/data/<split>/*.json            actions[*].cleaned_html, pos_candidates
        │  m2w-download (có sẵn)
        ▼
data/processed/multimodal/<split>/      examples.jsonl + images/*.jpg
        │  m2w-mm-export (có sẵn)
        ▼
        ├────────────── join theo action_uid ──────────────┐
        ▼                                                   ▼
treevqg/parse.py                                    treevqg/levels.py
HTML -> UiTree                                      3 anchor: L1/L2/L3
        └──────────────────┬────────────────────────────────┘
                           ▼
                 treevqg/templates.py
          câu hỏi + đáp án cho từng level
                           │
                           ▼
data/processed/treevqg/<split>/examples.jsonl
        │  m2w-build-treevqg
        ├─ m2w-eval-treevqg  -> outputs/treevqg_eval_<split>/{predictions,metrics}.json
        ├─ audit (Ngày 9)    -> outputs/treevqg_audit/
        ├─ leakage (Ngày 12) -> outputs/treevqg_leakage/
        └─ release (Ngày 13) -> treevqg-v0/{examples,dataset_card,checksums}
```

---

## 3. Một dòng dữ liệu

```json
{
  "id": "task1:0::L1",
  "level": "L1",
  "input": "You are shown a screenshot ... UI tree ...",
  "target": "What text is shown on the button the user needs for the task \"Book a flight\"?",
  "answer": "Search flights",
  "image": "data/processed/multimodal/test_task/images/test_task_task1_00.jpg",
  "tree": {
    "root": 0,
    "anchor": 7,
    "nodes": [
      {"id": 0, "parent": null, "tag": "document", "role": "page", "label": "",
       "clickable": false, "bbox": null, "depth": 0, "preorder": 0, "postorder": 9,
       "attrs": {}}
    ]
  },
  "meta": {
    "category": "L1", "level": "L1", "level_name": "element",
    "hint": "text", "answer_type": "text", "answer_source": "screenshot",
    "anchor_id": 7, "anchor_tag": "button", "anchor_label": "Search flights",
    "anchor_depth": 5, "tree_nodes": 10, "full_tree_nodes": 42,
    "annotation_id": "task1", "action_uid": "...", "split": "test_task"
  }
}
```

Điểm quan trọng: `tree` là **điều kiện cấu trúc** cho benchmark và cho model sau này;
`input` là bản outline rút gọn của chính tree đó, nên baseline text/API vẫn dùng được ngay.
`meta.category = level` để `metrics.py` tự động tách L1/L2/L3.

---

## 4. Vì sao level chọn theo *tỉ lệ depth*?

Paper ghi leaf ở depth 8–12, container 4–8 — đó là depth của **Accessibility Tree**.
Mind2Web cung cấp **DOM đã prune**, depth nông và thay đổi theo site. `levels.resolve_bands`
thử band tuyệt đối trước; nếu band đó rỗng, nó rescale theo `max_depth` của chính cây.
Nhờ vậy định nghĩa ("lá sâu" vs "container giữa") giữ nguyên, nhưng không bị 0 mẫu trên
trang ngắn.

---

## 5. Giới hạn đã biết của MVP

1. **BBox không có cho mọi node.** `cleaned_html` không chứa toạ độ; chỉ node nào có
   `bounding_box_rect` / `bbox` mới có `bbox`. Vì vậy câu hỏi `region` (L1) chỉ sinh khi
   may mắn có box. Cách sửa: render bằng Playwright (Ngày 5) hoặc chấp nhận coverage thấp
   và ghi vào dataset card.
2. **Câu hỏi do luật sinh**, chưa đa dạng như GPT-4o/Qwen2-VL. Đây là chủ ý để MVP
   deterministic và miễn phí; Ngày 4 thay bằng LMM + filter.
3. **L3 dùng trajectory** (số bước đã xong), không chỉ ảnh. Đúng với formulation
   `P(Q|I,T,H,L)`; nhưng cần thêm câu hỏi an toàn ("thao tác này có huỷ tài khoản không?")
   ở giai đoạn sau.
4. **A11y tree thật** (role/name/state chuẩn) chưa có; parser hiện suy ra role từ tag +
   ARIA. Ngày 5 sẽ chuẩn hoá schema theo A11y.
5. **Chưa có human validation, protocol, leakage report.** Đây là các Ngày 8–12 và là điều
   kiện để gọi đây là benchmark.

---

## 6. Xem thêm

- [`proposal-v1.md`](proposal-v1.md) — **proposal hiện hành** (18/11/2026): task definition,
  taxonomy 6 type, metric, baseline, threats, kế hoạch 6 tuần.
- [`benchmark-only-plan.md`](benchmark-only-plan.md) — **kế hoạch benchmark-only chi tiết,
  không train**: prompt v2, validator, answerer, model matrix, metric, human eval, gate.
- [`bench-v1.md`](bench-v1.md) — tài liệu `m2w-build-bench` / `m2w-visualize-bench`: CLI,
  schema, kết quả chạy, gallery.
- [`bench-demo-3-review.md`](bench-demo-3-review.md) — review `outputs/bench_eval_demo_3`:
  Qwen2.5-VL-7B sinh câu hỏi yếu ở container/sibling, lỗi prompt + metric, hướng sửa.
- [`proposal.md`](proposal.md) — proposal gốc (`docs/document.pdf`) ở dạng markdown, kèm
  bảng đối chiếu proposal ↔ code và ghi chú khi viết paper (đã được `proposal-v1.md` thay
  thế về mặt hướng làm, giữ lại để tra nguồn).
- [`h1-h2-guide.md`](h1-h2-guide.md) — **đọc đầu tiên**: so sánh H1 vs H2, lệnh chạy đầy
  đủ, output, file cần đọc, lỗi thường gặp và cheat sheet.
- [`clarify.md`](clarify.md) — H2 TreeVQG-Clarify: clarification dataset, audit, Ask-F1 /
  information-gain evaluation.
- [`related-work.md`](related-work.md) — literature map, gap đo được, và hướng
  clarification-first (khuyến nghị).
- [`novelty-check.md`](novelty-check.md) — quy trình kiểm tra "hướng này có ai làm chưa",
  query bank, kết quả pass đầu (18/11/2026) và cách viết novelty statement.
- [`directions.md`](directions.md) — đánh giá 3 hướng ứng viên (tree-conditioned / active
  clarification / consequence), prior art từng type câu hỏi, và plan 100 mẫu.
- [`mvp.md`](mvp.md) — phạm vi MVP, lệnh chạy, tiêu chí hoàn thành.
- [`plan.md`](plan.md) — mục lục kế hoạch; mỗi ngày là một file riêng trong [`plan/`](plan/).
- [`plan/10-eval-protocol.md`](plan/10-eval-protocol.md) — protocol + metric của benchmark.
- [`plan/09-dataset-audit.md`](plan/09-dataset-audit.md) — audit trước khi release.
- [`plan/optional-method/`](plan/optional-method/) — method track, ngoài phạm vi.
