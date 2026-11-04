# PLAN CHỐT — QVLA → Distillation → TinyML → ESP32

> Kế hoạch phát triển bài báo: tái lập QVLA (độ chính xác) + nén/quantize + chưng cất (distillation)
> xuống TinyML đưa lên ESP32-S3 để điều khiển chuyển động realtime, tối ưu chi phí.

## Mục tiêu

1. Tái lập **baseline QVLA** (độ chính xác) → Colab A100.
2. Đo **realtime** trên thiết bị thấp (GTX 1060 / Jetson / ESP32) bằng model nhỏ → trọng tâm bài báo.
3. Đóng gói thành **full pipeline server→edge** tối ưu chi phí.

## Quyết định đã khóa

| Hạng mục | Chốt |
|---|---|
| Không train lại | QVLA là inference-only ✅ |
| Accuracy | Colab **A100**, `libero_spatial` trước, calib từ **LIBERO init-states** |
| Realtime | Local **GTX 1060** + model nhỏ (distilled int8 / 4-bit) |
| Teacher movement | **PPO goal-conditioned** trên `Rx238GymEnv` (position control, 17DOF) |
| Student | **proprio + IMU + goal**, MLP/GRU nhỏ, int8 |
| Đích | GTX 1060 server + Jetson + **ESP32-S3** |
| Đẩy code lên Colab | `git clone` upstream QVLA (nested repo → không clone được từ repo cha) |

## Kiến trúc

```
User (text/voice) → [PC GTX1060: VLA lượng tử + language] ~1-10Hz → goal vector
                   → [ESP32-S3: policy distilled int8] 50-100Hz → 17 servo
```

Điểm mấu chốt: **movement realtime chạy local trên chip $5**, không phụ thuộc WiFi;
VLA chỉ ra lệnh cấp cao.

## Milestones

### M0 — Dọn ổ local
- Xóa model HF không dùng (`~/.cache/huggingface/hub`, 6.36GB) + `D:\OllamaModels` (5.2GB) ⟶ ~8–10GB.
- Trỏ `HF_HOME` sang ổ lớn.

### M1 — Tái lập QVLA (Colab A100)
- **Deliverable**: `proxy.pt`, `greedy_bits.json`, log eval spatial, VRAM/bit-hist.

### M2 — Harness realtime local (`paper/harness/latency.py`)
- Đo latency/step, action-chunk, tokens/s, VRAM, p50/p95; breakdown vision/LLM/action-head.
- So fp16 vs QVLA-fake-quant cùng avg-bit → chứng minh **fake-quant ≠ speedup thật**.

### M3 — Teacher goal-conditioned (`paper/teacher/train_goal_ppo.py`)
- Mở rộng `Rx238GymEnv` với `cmd=[vx,vy,wz,head_yaw]`; train PPO; lưu `models/teacher_rx238/`.

### M4 — Distillation (`paper/distill/train_student.py`)
- Teacher → student MLP/GRU; KD loss (MSE action + feature/logit matching); domain randomization.
- Metric: % success giữ được, params, size.

### M5 — Quantize student (`paper/deploy/quantize_student.py`)
- PTQ int8 → QAT → export TFLite Micro/ESP-DL/ONNX.
- Metric: size, MACs, Δacc.

### M6 — Firmware ESP32 (`features/firmware/Humanoid17/PolicyRunner.{h,cpp}`)
- Task `policy` chạy int8 @50–100Hz, giữ nguyên Safety/watchdog.
- Metric: latency µs, Hz, jitter, RAM/flash.

### M7 — Viết bài + ablation
- Ablation: teacher, KD temp, int8 vs int4, PTQ vs QAT, có/không QVLA.

## M1 chi tiết (thao tác Colab)

1. `git clone https://github.com/AutoLab-SAI-SJTU/QVLA.git` + LIBERO.
2. Install: `pip install -e openvla-oft`, `transformers==4.40.1` (fork), `flash-attn==2.5.5`,
   LIBERO + reqs, `MUJOCO_GL=egl`, tensorflow.
3. Tải ckpt `moojink/openvla-7b-oft-finetuned-libero-spatial` (local dir) vào Drive.
4. Cell tạo `calib.jsonl`: render `agentview_image` từ init-states + `task.language` (~40–60 mẫu).
5. Chạy 4 bước: `sensitivity → assign_gates → inject_fake_w → run_eval`
   (smoke test `--max_layers 5`, `num_trials_per_task 1` trước).
6. Lưu artifact lên Drive; kéo bản nhẹ về `paper/results/`.

## Deliverable & metric

| Tầng | Metric |
|---|---|
| VLA | success / VRAM / latency |
| Distill | %success / params |
| TinyML | size (KB) / MACs |
| ESP32 | µs / Hz / jitter / RAM |
| Hệ thống | e2e latency + cost |

## Rủi ro

| Rủi ro | Giảm thiểu |
|---|---|
| 7B không fit GTX1060 | Không chạy 7B realtime local; dùng model nhỏ (đã chốt) |
| Ổ 2.8GB | M0 dọn; ckpt để Drive |
| Sim torque vs servo | Dùng `Rx238GymEnv` (position control, 17DOF) |
| Fake-quant không giảm VRAM | Nêu rõ; phase realtime dùng kernel thật + prune 0-bit |

## Repo layout mới (không đụng upstream)

```
paper/
  notebooks/qvla_repro.ipynb
  scripts/make_calib_libero.py
  harness/latency.py
  teacher/train_goal_ppo.py
  distill/train_student.py
  deploy/quantize_student.py
  deploy/esp32_export.py
  results/
features/firmware/Humanoid17/PolicyRunner.{h,cpp}
```
