# Báo cáo lựa chọn framework huấn luyện

**Dự án:** `mind2web-vqg` — sinh câu hỏi trực quan (VQG) trên ảnh chụp màn hình Mind2Web,
và trong tương lai: huấn luyện RL cho GUI agent.
**Ngày:** 21/10/2026 · **Trạng thái:** quyết định đã triển khai cho giai đoạn SFT.

---

## 0. Tóm tắt quyết định

| Thành phần | Chọn | Vai trò |
| --- | --- | --- |
| **Trainer** (SFT → DPO → GRPO) | **ms-swift** | Chạy `swift sft` / `swift rlhf`, merge LoRA, một pipeline cho cả 3 giai đoạn |
| **Môi trường & reward** (chỉ khi lên RL online) | **cua** (`cua-bench` + `cua-bench-rl`) | Sandbox, task, verifier, rollout trajectory |
| **Đường tắt khi cần thử nhanh** | unsloth | Chạy thử trên Colab/T4 vài giờ, không dùng cho kết quả chính |
| **Chỉ khi có multi-GPU** | axolotl | Full fine-tune / FSDP2 / DPO quy mô lớn |
| ~~cua làm trainer~~ | **không** | Trainer của nó chạy trên Tinker (dịch vụ ngoài), không phải trainer local |

**Một câu:** bốn repo không cùng một trục — `ms-swift`/`unsloth`/`axolotl` là **trainer**,
`cua` là **environment**. Câu hỏi đúng không phải "chọn cái nào" mà "ghép trainer nào với
environment nào", và đáp án cho cả hai giai đoạn là **ms-swift + cua**.

---

## 1. Bối cảnh và ràng buộc

### 1.1 Bài toán

- **Bây giờ:** multimodal SFT. Đầu vào là ảnh chụp màn hình + task của người dùng; đầu ra là
  **một câu hỏi** có đáp án đọc được trên màn hình (`data/vqg.py`). Nhãn là tự sinh, không
  cần người gán.
- **Tương lai:** agent nhìn màn hình, chọn action, học từ **reward** (task success / element
  khớp). Đây là RL, không phải SFT.

### 1.2 Ràng buộc kỹ thuật (lấy từ repo và quy định lab)

| Ràng buộc | Ảnh hưởng đến lựa chọn |
| --- | --- |
| 1 GPU 24 GB cho việc thông thường (card 1) | Bắt buộc QLoRA 4-bit cho model 9B; online RL gần như không khả thi |
| **Cấm `flash-attn`** trên server | Framework phải chạy tốt với SDPA; các "tối ưu" dựa trên flash-attn mất giá trị |
| Model nền: Qwen3.5-9B (native multimodal) | Ưu tiên framework hỗ trợ Qwen sớm và đúng template ảnh |
| Dữ liệu nhỏ (~vài nghìn screenshot → ~1–2 vạn example) | Tốc độ train không phải nút thắt; **độ đúng của pipeline dữ liệu** mới là |
| Ảnh full-page 1280 × tới ~12k px | Token ảnh chi phối VRAM/thời gian hơn cả framework |
| Code hiện có: JSONL trung lập, eval bằng `transformers` (`models/vlm.py`) | Trainer phải xuất được **HF checkpoint** để `m2w-eval` đọc lại |
| Dataset không được commit, weights ở `/mnt/data/hf-cache` | Cần đường dẫn tuyệt đối, không hard-code |

### 1.3 Điều kiện thành công

1. Train được trên **một** GPU 24 GB, không cần `flash-attn`.
2. Kết quả merge thành model HF thường, `m2w-eval` chấm được mà không sửa code.
3. Không phải viết lại dataset khi đổi trainer hoặc khi thêm RL.
4. Chạy lại được: mọi hyperparameter nằm trong YAML, lệnh thật được lưu lại.

---

## 2. Bài toán thực chất có ba tầng

Sai lầm phổ biến là coi 4 repo trên là 4 lựa chọn ngang nhau. Chúng nằm ở các tầng khác nhau:

```
┌────────────────┐   ┌──────────────────────┐   ┌───────────────────────────┐
│  1. DỮ LIỆU    │   │  2. TRAINER          │   │  3. ENVIRONMENT / REWARD   │
│                │   │                      │   │                            │
│ JSONL trung    │──▶│ SFT / LoRA / DPO /   │◀─▶│ sandbox, task, verifier,   │
│ lập + ảnh      │   │ GRPO, merge, export  │   │ rollout, trajectory        │
│                │   │                      │   │                            │
│ đã có trong    │   │ ms-swift             │   │ cua-bench / cua-bench-rl   │
│ repo           │   │ unsloth / axolotl    │   │                            │
└────────────────┘   └──────────────────────┘   └───────────────────────────┘
```

- SFT và offline preference (DPO) **không cần** tầng 3.
- RL online **bắt buộc** có tầng 3, vì reward phải đến từ môi trường.
- Tầng 1 phải **trung lập** để đổi tầng 2 bất cứ lúc nào. Đây là lý do `data/swift.py` tồn
  tại: nó là nơi **duy nhất** biết schema của ms-swift.

---

## 3. Bốn ứng viên và vai trò thật của chúng

| Repo | Thực chất là gì | Dùng cho dự án này ở đâu |
| --- | --- | --- |
| `unslothai/unsloth` | Trainer tối ưu kernel: nhanh 2–5×, tốn ít VRAM, **single-GPU** | Thử nhanh; không phải nền cho RL |
| `axolotl-ai-cloud/axolotl` | Trainer cấu hình bằng YAML, **multi-GPU / FSDP2**, nhiều phương pháp | Khi có cluster và cần full-FT |
| `modelscope/ms-swift` | Trainer + toàn pipeline: SFT, DPO, GRPO, merge, deploy; **hỗ trợ Qwen rất sớm** | **Trainer chính** |
| `trycua/cua` | Hạ tầng computer-use agent: sandbox/VM, driver, benchmark, **env cho RL** | **Tầng 3**, chỉ cần khi lên RL online |

Ghi chú về `cua`: README của `cua-bench-rl` ghi rõ nó gồm *parallel environment workers*
(mỗi env một FastAPI server), *multi-turn dataloader*, *replay buffer* và **một GRPO trainer
chạy trên Tinker**. Tức là phần chạy local trên GPU của mình là môi trường; phần trainer gắn
với dịch vụ ngoài. Vì vậy `cua` không thay được `ms-swift` trong vai trainer.

---

## 4. Tiêu chí đánh giá

Chia thành **ràng buộc cứng** (vi phạm là loại) và **tiêu chí mềm** (cộng điểm).

### 4.1 Ràng buộc cứng

| # | Ràng buộc | Vì sao cứng |
| --- | --- | --- |
| H1 | Chạy được trên 1 GPU 24 GB | Không có GPU khác |
| H2 | Không phụ thuộc `flash-attn` | Quy định lab |
| H3 | Hỗ trợ **multimodal SFT** với ảnh local | Toàn bộ task là ảnh |
| H4 | Xuất được HF checkpoint / LoRA adapter | `m2w-eval` đọc bằng `transformers` |
| H5 | Đọc được JSONL + đường dẫn ảnh tuyệt đối | Dữ liệu đã ở dạng này |
| H6 | Không khóa dữ liệu vào một schema riêng | Phải đổi trainer/RL sau này |

### 4.2 Tiêu chí mềm

| # | Tiêu chí | Trọng số |
| --- | --- | --- |
| S1 | Đường đi SFT → DPO → GRPO trong cùng một hệ | cao (mục tiêu 2 giai đoạn) |
| S2 | Hỗ trợ Qwen3.5 / template ảnh đúng | cao |
| S3 | Có sẵn rollout / reward plugin cho RL agent | cao |
| S4 | Cấu hình tái lập được (YAML), log rõ | trung bình |
| S5 | Tốc độ / VRAM tối ưu | trung bình (data nhỏ) |
| S6 | Cài đặt nhẹ, ít xung đột dependency | thấp (tách env được) |
| S7 | Tài liệu, cộng đồng, ví dụ multimodal | trung bình |

---

## 5. Bảng so sánh

Ký hiệu: ✅ đáp ứng · ⚠️ đáp ứng có điều kiện · ❌ không đáp ứng.

| Tiêu chí | ms-swift | unsloth | axolotl | cua |
| --- | --- | --- | --- | --- |
| H1 · 1×24 GB (9B multimodal) | ✅ QLoRA 4-bit, docs nêu ~9 GB cho 7B | ✅ tốt nhất (tiết kiệm VRAM nhất) | ❌/⚠️ QLoRA 7B VLM đã rất nặng; 9B khó vừa | — (không phải trainer) |
| H2 · không `flash-attn` | ✅ SDPA mặc định, flash-attn optional | ⚠️ chạy được nhưng mất phần lớn lợi thế | ✅ | — |
| H3 · multimodal SFT | ✅ 400+ MLLM | ✅ nhưng phụ thuộc model đã được patch | ✅ (LLaVA/Qwen-VL/Pixtral…) | — |
| H4 · xuất HF/LoRA | ✅ `swift export` | ✅ `save_pretrained_merged` | ✅ | — |
| H5 · JSONL + ảnh local | ✅ format `messages` + `images` | ⚠️ phải tự dựng `Dataset` + collator | ⚠️ phải khai báo `type: multimodal` + template | — |
| H6 · dữ liệu trung lập | ✅ (nhờ `data/swift.py`) | ✅ | ✅ | — |
| S1 · SFT→DPO→GRPO | ✅ cùng CLI, cùng dataset | ⚠️ GRPO single-turn, không có env loop | ⚠️ GRPO dựa trên TRL, không có env GUI | — |
| S2 · Qwen3.5 | ✅ nằm trong danh sách hỗ trợ | ⚠️ chờ patch | ⚠️ chờ cập nhật | — |
| S3 · rollout/reward cho agent | ✅ plugin reward, multi-turn scheduler, engine vLLM/SGLang | ❌ | ❌ | ✅ **đây là thế mạnh chính** |
| S4 · tái lập | ✅ YAML + lưu command | ⚠️ notebook/script | ✅ YAML | ⚠️ task là code Python |
| S5 · tốc độ | ~1× (chuẩn) | **2–5×** | ~1× | — |
| S6 · cài đặt | ⚠️ nặng (modelscope, deepspeed, trl…) | ⚠️ pin chặt | ⚠️ nặng | ⚠️ cần sandbox/VM |
| S7 · tài liệu | ✅ nhiều ví dụ multimodal, có bản EN | ✅ tốt | ✅ tốt | ⚠️ mới, đang đổi nhanh |

> Các con số tốc độ/VRAM của bên thứ ba (ví dụ "QLoRA Qwen2-VL 7B ≈ 38 GB") là **tham khảo**,
> đo trên cấu hình khác (batch, `max_length`, độ phân giải ảnh). Không dùng chúng để chốt
> thay cho việc đo trên chính card của mình.

---

## 6. Quyết định

**Trainer: ms-swift.** Lý do theo thứ tự quan trọng:

1. **Đúng ràng buộc cứng.** Multimodal SFT + QLoRA + SDPA, xuất HF checkpoint, đọc JSONL
   local. Không cần `flash-attn`.
2. **Đi được hết lộ trình.** SFT → DPO → GRPO trong cùng CLI và cùng format dữ liệu. Khi
   chuyển sang RL, không phải convert checkpoint hay viết lại loader.
3. **Qwen-native.** Qwen3.5 có trong danh sách hỗ trợ; template ảnh và token đặc biệt đúng
   ngay, ít lỗi "model trả lời ngớ ngẩn vì sai template" — lỗi rất khó phát hiện bằng loss.
4. **Có sẵn phần RL khó nhất:** reward function dạng plugin, multi-turn scheduler, engine
   rollout vLLM/SGLang, DeepSpeed khi có thêm GPU.
5. **Không đánh đổi bằng tốc độ**, vì data nhỏ: 2–5× của unsloth tiết kiệm vài giờ, trong khi
   một lần sai template/sai cột dữ liệu tốn vài ngày.

**Environment: cua, ở giai đoạn sau.** Không cài bây giờ. Điều cần làm ngay là **không thiết
kế reward theo kiểu chỉ một trainer làm được**, và giữ dữ liệu trung lập.

---

## 7. Vì sao không chọn các phương án còn lại

### 7.1 unsloth

- **Điểm mạnh thật:** nhanh nhất và ít VRAM nhất trên một GPU; `FastVisionModel` chạy tốt các
  VLM đã được patch.
- **Vì sao không làm nền:** (a) model mới như Qwen3.5 có thể chưa có patch, khi đó phải rơi về
  `transformers` thuần và mất toàn bộ lợi ích; (b) dependency pin chặt, dễ xung đột trong một
  env dùng chung; (c) GRPO của unsloth hướng single-turn/verifiable reward (math, code), không
  có vòng environment cho GUI agent; (d) single-GPU, không lên được khi có thêm card.
- **Dùng đúng chỗ:** khi cần thử một ý tưởng trong 2 giờ trên T4/Colab, chấp nhận kết quả chỉ
  để tham khảo.

### 7.2 axolotl

- **Điểm mạnh thật:** YAML tái lập tốt, FSDP2/DeepSpeed, full fine-tune và DPO/GRPO trong một
  config — lựa chọn đúng cho nhóm nhiều GPU.
- **Vì sao không chọn bây giờ:** trên **một** card 24 GB, QLoRA cho VLM 9B là quá sát giới hạn
  (benchmark công khai cho QLoRA 7B VLM đã ở mức hàng chục GB); cấu hình multimodal nhiều bước
  hơn; tốc độ single-GPU thấp hơn unsloth. Không có environment/rollout cho agent.
- **Khi nào đổi:** nếu đề tài được cấp 4–8 GPU và cần full fine-tune. Vì dữ liệu trung lập,
  việc đổi chỉ là viết thêm một converter.

### 7.3 cua (làm trainer)

- Trainer của `cua-bench-rl` chạy trên Tinker; phần local là env worker + dataloader. Muốn
  train local bằng LoRA/GRPO trên card của lab thì vẫn phải có trainer riêng.
- **Giá trị thật:** sinh rollout, chấm reward, xuất trajectory (kể cả format `gui-r1` /
  `aguvis-stage-1`), chạy benchmark với `pass@k`. Đây chính là thứ thiếu khi lên RL online.

### 7.4 TRL `SFTTrainer` viết trong repo

Phương án "không framework" (đúng như skeleton `train.py` cũ gợi ý) hoàn toàn khả thi: ~100
dòng, kiểm soát 100%, không thêm dependency. Nhưng khi cần GRPO + rollout + reward, bạn sẽ
phải tự viết lại phần khó nhất — đúng phần ms-swift đã có. Vì vậy nó bị loại **không phải vì
sai**, mà vì không đi hết lộ trình.

---

## 8. Kiến trúc đã triển khai trong repo

```
data/processed/multimodal/<split>/examples.jsonl     ảnh + metadata action
        │  m2w-build-vqg  (data/vqg.py)              sinh câu hỏi tham chiếu
        ▼
data/processed/vqg/<split>/examples.jsonl             {input, target, answer, image, meta}
        │  m2w-swift-data  (data/swift.py)           CHỖ DUY NHẤT biết schema ms-swift
        ▼
data/processed/vqg/<split>/swift/{train,val}.jsonl   messages + images (đường dẫn tuyệt đối)
        │  m2w-train  (train.py) → swift sft
        ▼
outputs/train/<run>/vX/checkpoint-N                  LoRA adapter
        │  swift export --merge_lora true
        ▼
outputs/models/<run>/                                HF model
        │  m2w-eval  (evaluate.py, backend vlm/)
        ▼
outputs/eval_<split>/{predictions.json,metrics.json}
```

| File | Nhiệm vụ |
| --- | --- |
| `src/mind2web_vqg/data/swift.py` | Converter + chia train/val theo task + lọc ảnh thiếu + `stats.json` |
| `src/mind2web_vqg/train.py` | Dựng lệnh `swift sft` / `swift export`, chạy, lưu lệnh, tìm checkpoint |
| `configs/train_swift.yaml` | Toàn bộ hyperparameter cho một lần chạy |
| `tests/test_swift.py` | 25 test: converter, group split, command builder, checkpoint |
| `docs/train-framework.md` | Báo cáo này |

### 8.1 Ba quyết định thiết kế đáng chú ý

1. **Split theo `annotation_id`, không theo từng dòng.** Các action liền nhau của một task
   dùng chung page state; chia theo dòng sẽ đưa ảnh gần như trùng vào cả train và val, làm
   metric đẹp giả tạo. Một task là một nhóm, nhóm không bị chẻ đôi.
2. **Ảnh ghi đường dẫn tuyệt đối.** JSONL được tạo trên laptop rồi copy sang server; đường dẫn
   tương đối sẽ hỏng âm thầm. `--image-root` cho phép remap khi ổ đĩa khác.
3. **ms-swift chạy như subprocess, không import.** Repo giữ `uv sync` chỉ với đồ inference;
   stack train (modelscope, deepspeed, trl…) sống trong env riêng. Hệ quả: `uv sync` không bao
   giờ bị kéo theo xung đột phiên bản, và `--dry-run` vẫn chạy được trên máy không có GPU.

### 8.2 Các lệnh

```bash
# 0) một lần: lấy dữ liệu ảnh + dựng VQG (chạy local hoặc trên server)
uv run m2w-download-mm --splits train
uv run m2w-mm-export --split train --limit 0          # 0 = toàn bộ split
uv run m2w-build-vqg  --split train                   # bỏ --limit = toàn bộ

# 1) env train riêng (không đụng vào env inference của repo)
uv venv .venv-swift --python 3.11
. .venv-swift/bin/activate
uv pip install ms-swift -U

# 2) dựng JSONL + xem lệnh, chưa cần GPU
uv run m2w-swift-data --split train --val-fraction 0.05
uv run m2w-train --config configs/train_swift.yaml --dry-run

# 3) train thật (nhớ screen + card 1 theo quy định lab)
screen -S "<servername>_vqg_train"
CUDA_VISIBLE_DEVICES=1 uv run m2w-train --config configs/train_swift.yaml

# 4) đánh giá model đã merge
uv run m2w-eval --model vlm/outputs/models/qwen35-9b-vqg
uv run m2w-metrics --split test_task --round-trip
```

Nếu ms-swift ở env khác, không cần activate:

```bash
uv run m2w-train --config configs/train_swift.yaml \
  --swift-bin .venv-swift/bin/swift
```

---

## 9. Lộ trình ba giai đoạn

### Giai đoạn 0 — SFT (bây giờ)

- Huấn luyện VQG bằng LoRA/QLoRA. Chia val theo task để theo dõi overfit.
- **Điều kiện hoàn thành:** model merge được, `m2w-eval` chạy, val loss giảm rồi đi ngang
  (không tăng liên tục), và chất lượng câu hỏi được chấm bằng metric offline + round-trip.

### Giai đoạn 1 — RL offline, không cần environment

- Mind2Web đã có `pos_candidates` / `neg_candidates` cho mỗi step → ghép thành cặp
  **chosen/rejected** → DPO/ORPO multimodal bằng `swift rlhf --rlhf_type dpo`.
- Không cần browser, không cần rollout, chạy vừa 24 GB. Negative là hard negative do người gán,
  nên tín hiệu học mạnh hơn sample ngẫu nhiên.
- **Điều kiện chuyển:** DPO vượt SFT trên cùng bộ eval; nếu không, vấn đề nằm ở dữ liệu
  preference, không phải ở thuật toán.

### Giai đoạn 2 — RL online (GRPO + reward từ môi trường)

- Cần: env song song + verifier + rollout engine. Đây là chỗ `cua-bench` vào
  (`cb run ... --attempts N`, `summary.json` có `pass_at_k`, `trajectory.json`).
- **Thực tế về chi phí:** mỗi step là một ảnh full-page, một episode 5–10 step, cộng rollout
  vLLM. 9B GRPO online trên **một** card 24 GB gần như không khả thi. Ba hướng:
  1. policy nhỏ hơn (2B–4B) cho RL, giữ model lớn để đánh giá;
  2. thuê multi-GPU theo giờ cho vài experiment;
  3. dùng `cua-bench-rl` + Tinker (không cần GPU local).
- **Có thể bỏ qua hoàn toàn** nếu Giai đoạn 1 đã đủ cho câu hỏi nghiên cứu — đây là lựa chọn
  hợp lý, không phải thất bại.

### Quyết định cần chốt sớm: không gian action

| Lựa chọn | Reward | Hợp với |
| --- | --- | --- |
| **Element index** (chọn trong `pos_candidates`) | exact match, ổn định | Mind2Web offline, DPO, 24 GB |
| **Toạ độ** (point/bbox trên ảnh) | IoU / khoảng cách, nhiễu hơn | GUI agent thật, cần nhiều GPU |

Đề xuất: **element index** cho Giai đoạn 0–1; chỉ chuyển sang toạ độ khi có multi-GPU. Chốt
muộn sẽ phải làm lại dataset và reward.

---

## 10. Rủi ro và cách giảm thiểu

| Rủi ro | Dấu hiệu | Giảm thiểu |
| --- | --- | --- |
| ms-swift đổi tên tham số giữa version | `unrecognized arguments` | `--dry-run` để xem lệnh; `--extra-args` để vá; pin version trong env train |
| QLoRA khác tên giữa 3.x và 4.x | `--quant_method` bị từ chối | Dùng `extra_args: ["--quantization_bit", "4"]` cho swift 3.x |
| OOM trên 24 GB | CUDA OOM ngay step đầu | Giảm `max_pixels` → 640k, `batch_size: 1`, tăng `grad_accum`; tắt `packing` |
| Ảnh full-page bị downscale mất chữ | Model hỏi/trả lời sai chữ trên nút | Crop quanh `target_bbox` khi build dataset, hoặc tăng `max_pixels` |
| Overfit vì data nhỏ | val loss tăng sau epoch 1 | `epochs: 2`, `eval_steps: 200`, giữ checkpoint tốt nhất |
| Lệch category (EDA) | `target_region` áp đảo | `data.max_per_category` theo bảng sampling budget của EDA |
| Leak train/val | metric val cao bất thường | Đã xử lý: split theo `annotation_id` |
| Ảnh thiếu sau khi copy dữ liệu | trainer chết giữa chừng | Converter lọc + đếm vào `stats.json`; `--image-root` để remap |
| Model chưa được ms-swift hỗ trợ | lỗi template/token lạ | Kiểm tra `swift sft --help`; fallback TRL `SFTTrainer` (dữ liệu đã trung lập) |
| Tưởng fine-tune có ích nhưng không | loss giảm, metric không tăng | Luôn chạy baseline trước (mục 11) |

---

## 11. Làm sao biết "train có ích"

Loss giảm chỉ chứng minh model học thuộc train. Để bảo vệ kết luận trong báo cáo:

1. **Ba baseline, cùng một bộ test:**
   - prompt + API (`api/gpt-4o-mini`),
   - base model chưa fine-tune (`vlm/Qwen/Qwen3.5-9B`),
   - model sau fine-tune (`vlm/outputs/models/...`).
2. **Metric offline:** format hợp lệ, diversity, ROUGE-L/chrF so với câu hỏi tham chiếu
   (`metrics.py`).
3. **Metric quan trọng nhất — round-trip:** lấy câu hỏi model sinh ra, cho một model khác trả
   lời trên ảnh, so với đáp án vàng. Câu hỏi hay là câu hỏi **trả lời được**.
4. **Không báo cáo số trên split đã dùng để chọn hyperparameter.** Chọn trên `val` (carve từ
   train), báo cáo trên `test_task` / `test_website` / `test_domain`.
5. **Ghi lại lệnh thật.** `outputs/train/<run>/train_command.txt` và `train_meta.json` được
   sinh tự động — dán vào phụ lục để tái lập.

---

## 12. Việc cần làm tiếp

- [ ] Chạy `m2w-swift-data` trên `train` thật, đối chiếu `stats.json` với bảng sampling budget
      của EDA (kỳ vọng: ba category lệch nhau rõ).
- [ ] Đo VRAM thực tế ở `max_pixels` 1M và 640k để chốt cấu hình.
- [ ] Thêm baseline API + base model vào bảng kết quả **trước** khi train.
- [ ] (Giai đoạn 1) Script dựng cặp `pos/neg` → DPO từ `examples.jsonl`.
- [ ] (Giai đoạn 2) Chỉ khi cần: dựng offline Mind2Web env từ `render_html.py` (đã có sẵn
      Playwright) hoặc dùng `cua-bench`.

---

## Phụ lục A — Format dữ liệu

### A.1 Đầu vào (đã có)

`data/processed/vqg/<split>/examples.jsonl`:

```json
{"id": "task1:0::target_label",
 "input": "You are shown a screenshot ... focusing on the text or label ...\nThe user's task is: ...",
 "target": "What text is shown on the button the user needs for the task \"...\"?",
 "answer": "Search",
 "image": "/abs/path/images/task1_00.jpg",
 "meta": {"category": "target_label", "answer_source": "screenshot",
          "annotation_id": "task1", "split": "train", "website": "...", "domain": "..."}}
```

### A.2 Đầu ra cho ms-swift

`data/processed/vqg/<split>/swift/train.jsonl`:

```json
{"messages": [
   {"role": "user", "content": "<image>You are shown a screenshot ..."},
   {"role": "assistant", "content": "What text is shown on the button ...?"}],
 "images": ["/abs/path/images/task1_00.jpg"]}
```

`<image>` là placeholder ms-swift thay bằng token ảnh của model. `--with-answer` thêm hai lượt
nữa (hỏi → đáp), dùng khi muốn model trả lời được câu hỏi của chính nó.

---

## Phụ lục B — Hyperparameter khởi điểm và lý do

| Tham số | Giá trị | Lý do |
| --- | --- | --- |
| `method` | `qlora` | 9B bf16 ≈ 18 GB chỉ riêng weight; 4-bit còn ~5–6 GB, đủ chỗ cho activation ảnh |
| `batch_size` / `grad_accum` | 1 / 16 | Batch hiệu dụng 16 mà không cần VRAM của batch 16 |
| `lr` | 1e-4 | Chuẩn cho LoRA; full fine-tune nên 1e-5…2e-5 |
| `epochs` | 2 | Data nhỏ; 3 epoch thường đã overfit |
| `max_length` | 4096 | Text + token ảnh |
| `max_pixels` | ~1M | Giữ được chữ trên trang dài; giảm khi OOM |
| `lora_rank` / `alpha` | 16 / 32 | alpha = 2×rank là điểm khởi đầu ổn định |
| `target_modules` | `all-linear` | Có lợi cho VLM; nếu VRAM chật, giới hạn ở `q_proj,k_proj,v_proj,o_proj` |
| `gradient_checkpointing` | `true` | Đổi thời gian lấy VRAM; bắt buộc ở 24 GB |
| `save_steps` / `eval_steps` | 200 | ~vài chục lần đánh giá cho một split vừa |

---

## Phụ lục C — Nguồn tham chiếu

Sơ cấp (README/docs của chính các repo, truy cập 21/10/2026):

- ms-swift — <https://github.com/modelscope/ms-swift> · docs EN: <https://swift.readthedocs.io/en/latest/>
- cua — <https://github.com/trycua/cua> · `cua-bench` / `cua-bench-rl` trong `libs/`
- unsloth — <https://github.com/unslothai/unsloth>
- axolotl — <https://github.com/axolotl-ai-cloud/axolotl>

Thứ cấp (số liệu tốc độ/VRAM, chỉ để tham khảo, không dùng để chốt):

- Spheron, *Axolotl vs Unsloth vs TorchTune: Best LLM Fine-Tuning Frameworks in 2026*.
- MarkTechPost, *Unsloth vs Axolotl vs TRL vs LLaMA-Factory* (07/2026).

Nội bộ dự án: `src/mind2web_vqg/data/vqg.py`, `src/mind2web_vqg/eda.py`,
`src/mind2web_vqg/models/vlm.py`, `README.md` mục 5–8.
