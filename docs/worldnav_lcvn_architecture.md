# Kiến trúc tổng — WorldNav / LCVN (RoboWorld 2026 Track 1)

- **Trạng thái**: Draft v2 — đã sửa sau rà soát kiến trúc (2026-11-09)
- **Ngày**: 2026-11-09
- **Phạm vi**: Competition WorldNav Track 1 (demo realtime robot tách sang giai đoạn sau 30/11)
- **Repo**: `robot-graduated-openVLA`
- **Deadline competition**: 2026-11-30

### Thay đổi so với v1

| # | v1 | v2 | Lý do |
|---|---|---|---|
| 1 | Waypoint thưa → decode dense bước 0.10 m | **Pose tuyệt đối trên lưới thời gian gốc** (T ≤ ~26) | ATE/RPE so theo **chỉ số bước**; bước 0.1 m lệch chỉ số → mất điểm ATE/RPE |
| 2 | Greedy + optional feature-WM rerank | **MBR decoding theo metric chính thức** | Tối ưu trực tiếp kỳ vọng điểm, không cần train thêm |
| 3 | Feature-WM: cos(DINOv2, CLIP-text) | WM chỉ cho bài báo; nếu làm thì cùng không gian (SigLIP) hoặc critic contrastive | v1 so 2 không gian embedding khác nhau |
| 4 | HF `generate` tuần tự | **vLLM batched** (+ ablation regression head kiểu OpenVLA-OFT) | ~30k episode, sinh tuần tự mất 12–25 h/split |
| 5 | Wrap ψ sau parse | **Giữ yaw liên tục (unwrapped)** + deadband yaw | `predicted_yaw` không được canonicalize → turn giả ±2π, rung yaw bị phạt HTF |
| 6 | — | **Length shrink** tune trên val | FRF phạt đi thừa nặng hơn đi thiếu |
| 7 | NaVILa = teacher/comparison | NaVILa = **baseline so sánh (tuỳ chọn)** | Teacher kém hơn ground truth không thêm được gì |
| 8 | Baseline: heuristic + retrieval ảnh | + **retrieval theo text** + **VLM không ảnh** | Lower bound mạnh + đo đóng góp của ảnh |
| 9 | Demo realtime nằm trong timeline | **Tách ra sau 30/11** | Chưa có GPU cho robot, chưa map scale |

Bản v1 lưu tại scratch của conversation (không nằm trong repo).

---

## 1. Mục tiêu

1. Xây dựng một **open-loop navigation agent** cho benchmark LCVN/WorldNav.
2. Input: **một ảnh RGB ban đầu** + **một instruction**.
3. Output: **toàn bộ trajectory tương lai** dưới dạng chuỗi action local `[dx, dy, dyaw]`.
4. Tối ưu trực tiếp metric chính thức, ưu tiên `FullRouteFidelity` và `HeadingTurnFidelity`.
5. Sau competition: tái sử dụng model cho demo robot (VLM 1–2 Hz, controller 50 Hz).

---

## 2. Bài toán và ràng buộc

### 2.1. WorldNav open-loop

- Chỉ có **một lần quan sát ban đầu**. Không có feedback, không có ảnh trung gian.
- Model phải “tưởng tượng” toàn bộ route từ ảnh + instruction.
- Real-time **không được tính điểm**.
- Submission là danh sách action local, không phải ảnh tương lai.

### 2.2. Dataset

Nguồn: HuggingFace `fly1113/LCVN`.

| Split | Trajectories | Instructions | Kích thước tar |
|---|---:|---:|---:|
| `train` | 28,813 | 86,439 | 57.6 GB |
| `val_seen` | 3,602 | 10,806 | 7.41 GB |
| `val_unseen` | 1,500 | 4,500 | 20.3 GB |
| `test` | 5,101 | 15,303 | — |
| **Tổng** | **39,016** | **117,048** | **85.3 GB** |

- Mỗi trajectory có 3 instruction styles: **concise**, **intricate**, **landmark-grounded**.
- Phase 1 dùng `val_seen` + `val_unseen`; Phase 2 dùng `test`.
- `traj_data.pkl`: `position (T,2)`, `yaw (T,)` global; số ảnh = T (`navigation.py`).
- LCVN-Uni rollout tối đa `max_steps = 26` → giả định T ≤ ~27 pose (**cần verify**).

### 2.3. Metric (theo `demonstration.py` chính thức)

```text
score_i = FRF_i · (1 + HTF_i)/2 · [0.70 + 0.10·SR_i + 0.10/(1+ATE_i) + 0.10/(1+RPE_i)]
Score   = 100/N · Σ score_i
```

| Thành phần | Cách tính thực tế | Hệ quả thiết kế |
|---|---|---|
| **FRF** (nhân trực tiếp) | Fréchet giữa 2 đường XY / `span` reference, × `min(1, L_ref / L_pred)` | Không phụ thuộc số bước. **Đi thừa bị phạt 2 lần**, đi thiếu chỉ qua Fréchet |
| **HTF** (hệ số 0.5–1) | So yaw theo **arc-length** + so **dấu và vị trí** từng đoạn quay | Yaw rung trái/phải → turn giả sai dấu → phạt toàn phần. `predicted_yaw` **không** canonicalize |
| **ATE / RPE** (≤ 20%) | So `pred[j]` với `ref[j]` **theo chỉ số bước**; pred ngắn hơn thì lặp pose cuối | **Số bước + độ dài bước phải khớp reference** |
| **SR** (10%) | `‖p_last − goal‖ < max(avg_step, 1.5)` | Ít quan trọng |

Bất đối xứng độ dài (đường thẳng, đúng hướng, tỉ lệ k = L_pred / L_ref):

| k | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 |
|---|---|---|---|---|---|
| FRF | 0.80 | 0.90 | 1.00 | 0.82 | 0.67 |

→ Khi không chắc, **dự đoán hơi ngắn** có lợi hơn hơi dài.

### 2.4. Ràng buộc tính toán

- Local machine: **không GPU**, 19 GB RAM, 195 GB disk.
- Training + inference: **Colab Pro A100 40GB**; checkpoint lưu Google Drive.
- Dataset 85.3 GB → **stream-extract** thay vì giải nén toàn bộ.
- Không có official LCVN checkpoint; fine-tune từ base VLM.
- Inference: ~15.3k episode (Phase 1) + ~15.3k (Phase 2), × K nếu MBR.

---

## 3. Quyết định kiến trúc

| Hạng mục | Chốt v2 |
|---|---|
| Bài toán | Open-loop full-trajectory prediction |
| Main model | **Qwen2.5-VL-3B-Instruct** + LoRA (thử Qwen3-VL-4B nếu setup ≤ 0.5 ngày) — *chờ chốt* |
| Biểu diễn trajectory | **Pose tuyệt đối `(x, y, ψ)` trong frame local ban đầu, trên lưới thời gian gốc** |
| Độ dài | Model dự đoán `T` (số bước) — đóng vai trò stop |
| Đơn vị | **Chuẩn hoá theo bước trung vị của source**: `(x / s_src, y / s_src)`, `ψ` radian unwrapped; nhân lại `s_src` khi decode |
| Output head | **Cả 2 hướng để kiểm thử**: **Head A (text)** + **Head B (regression head kiểu OFT)** |
| Decoding | **MBR theo metric chính thức** trên K sample của VLM + greedy + (tuỳ chọn) candidate từ retrieval |
| Cross-style pooling | Chỉ bật như thực nghiệm phụ nếu Terms trên CodaBench không cấm; **luôn giữ bản độc lập từng episode** để nộp an toàn |
| Hậu xử lý | Nhân lại `s_src`, deadband yaw, length shrink α, clamp theo source |
| Instruction styles | Train **joint** cả 3 styles |
| Source conditioning | Tên source + `s_src` trong prompt; **bắt buộc có classifier source từ ảnh** cho Phase 2 (`LCVN_test_00001` ẩn tên source) |
| Ảnh | **256×256** (native); ablation 448 |
| Inference engine | **vLLM** batched |
| World model | Không nằm trong đường chính; chỉ cho bài báo |
| NaVILa | Baseline so sánh (tuỳ chọn) |
| LCVN-WM / AC / Uni | Không train (không có ckpt, quá đắt) |
| Local scorer | Wrap `demonstration.py` |
| Code mới | Thư mục `worldnav/`, không sửa upstream `LCVN/` |

### Không làm trong bản chính

- Không decode thành bước dense cố định (0.1 m).
- Không dùng NaVILa 8B làm main model hay teacher.
- Không train pixel-level diffusion world model.
- Không dùng feature-WM reranking cho submission chính.
- Không dựa vào feedback loop.

### Lý do loại các mô hình cũ (đã rà soát)

| Mô hình | Kết luận | Lý do chính |
|---|---|---|
| OpenVLA-7B | Loại | Manipulation, 7-DoF EE. Tái sử dụng **ý tưởng OFT regression head** |
| QVLA | Loại khỏi competition | Code gắn với prismatic; realtime không chấm. Để dành cho bài báo |
| NaVILa-8B | Chỉ baseline | Action rời rạc 25 cm/15°, không có `dy`; domain indoor; cần 8 frame (open-loop chỉ có 1) |
| LCVN-WM | Loại | Không ckpt, 4×A100, chỉ sinh ảnh không sinh action |
| LCVN-AC | Loại | Phụ thuộc LCVN-WM |
| LCVN-Uni | Loại | Không ckpt; ~784 token ảnh × 26 bước/episode → inference bất khả thi. Giữ ý tưởng bin theo source + stop |
| RT-MBVLA | Hoãn | Thiết kế cho R2R closed-loop, 6–8 tuần+ |

---

## 4. Kiến trúc tổng quan

```mermaid
flowchart TD
    A["0.jpg + instruction + source"] --> B["Qwen2.5-VL-3B + LoRA"]
    B -->|"Head A: text"| C["T + T pose tuyệt đối (x,y,ψ) trên lưới gốc"]
    B -->|"Head B: regression (ablation)"| C
    C --> D["K sample + greedy (vLLM)"]
    D --> E["MBR theo metric chính thức"]
    E --> F["Hậu xử lý: unwrap/deadband yaw, length shrink, clamp"]
    F --> G["pose → local dx, dy, dyaw"]
    G --> H["Local scorer (demonstration.py)"]
    G --> I["Submission JSON → CodaBench"]
```

### Luồng train

```text
train tar ──► stream-extract ──► manifest (pose local trên lưới gốc) ──► Qwen2.5-VL LoRA ──► ckpt (Drive)
                                         │
                                         └──► local scorer / val_seen, val_unseen
```

### Luồng inference

```text
val/test ──► vLLM (K sample + greedy) ──► parse ──► MBR ──► hậu xử lý ──► actions ──► JSON
```

---

## 5. Biểu diễn trajectory

### 5.1. Hệ tọa độ local

- Gốc `(0, 0)` tại pose đầu; trục `x` hướng robot nhìn; trục `y` bên trái.
- `ψ`: heading tương đối, radian, CCW dương, **liên tục (không wrap)**.

### 5.2. Global → local + chuẩn hoá theo bước của source

```text
X0, Y0 = position[0];  ψ0 = yaw[0]
x_t = ( cos(ψ0)(X_t − X0) + sin(ψ0)(Y_t − Y0)) / s_src
y_t = (−sin(ψ0)(X_t − X0) + cos(ψ0)(Y_t − Y0)) / s_src
ψ_t = unwrap(Ψ_t − ψ0)           # cộng dồn wrap(Ψ_{t} − Ψ_{t−1})
```

Trong đó `s_src` là **độ dài bước trung vị** của source (tính từ tập `train`).
Khi decode ra mét: nhân lại `(x_t, y_t)` với `s_src`.
Nhờ vậy mọi source đều có bước trung bình ≈ `1.0` đơn vị, model không phải gánh chênh lệch tỉ lệ ~10× giữa `stanford` (~0.18 m) và `tartan_drive` (~2 m).

### 5.3. Vì sao pose tuyệt đối trên lưới gốc

"Waypoint vs per-step" thực chất là 2 trục độc lập:

| Trục | Lựa chọn |
|---|---|
| Toạ độ | **Tuyệt đối** (không cộng dồn sai số) vs gia số |
| Lưới thời gian | Thưa vs **gốc của dataset** (khớp ATE/RPE, độ dài bước tự nhiên) |

Chọn **tuyệt đối + lưới gốc**:

- Không cộng dồn sai số như per-step delta.
- ATE/RPE khớp chỉ số; `T` thay cho token stop.
- Chi phí ~T × 3 số ≈ 300–450 token (sẽ tối ưu format ở 7.4).

Không đưa pose `(0,0,0)` vào output; output là `p_1 … p_{T−1}`.

### 5.4. Pose → action local (submission)

Với mỗi cặp pose liên tiếp `p_{t−1} → p_t`:

```text
Δx = x_t − x_{t−1};  Δy = y_t − y_{t−1}
dx_t   =  cos(ψ_{t−1}) Δx + sin(ψ_{t−1}) Δy
dy_t   = −sin(ψ_{t−1}) Δx + cos(ψ_{t−1}) Δy
dyaw_t = ψ_t − ψ_{t−1}          # ψ liên tục → dyaw nhỏ, không nhảy ±2π
```

### 5.5. Tích phân action để kiểm tra

```text
X_{t+1} = X_t + cos(ψ_t) dx_t − sin(ψ_t) dy_t
Y_{t+1} = Y_t + sin(ψ_t) dx_t + cos(ψ_t) dy_t
ψ_{t+1} = ψ_t + dyaw_t
```

Round-trip `reference global → local pose → actions → integrate` phải khớp `< 1e-6`
(không còn sai số rời rạc hoá vì không resample).

---

## 6. Data pipeline

### 6.1. Stream-extract

Chỉ extract `0.jpg` + `traj_data.pkl` mỗi trajectory. (WM/bài báo: thêm frame tương lai cho subset.)

### 6.2. Parse `traj_data.pkl`

```python
{
    "position": list[(x, y)],   # global
    "yaw": list[float],         # global, radian
    "instruction": str | dict,  # cần verify (3 styles)
    "delta": ...,               # global per-step — KHÔNG dùng trực tiếp
    "language_action": ...      # cần verify
}
```

Tự tính pose local từ `position` + `yaw`.

### 6.3. Instruction styles

- `instruction` là dict 3 key → 3 sample/trajectory.
- Mỗi style là folder riêng → sample theo folder.
- `episode_id` chứa style → map từ `episode_id`.

### 6.4. Source detection (và bài toán ẩn source ở Phase 2)

Theo `LCVN/lcvn-uni/scripts/action_utils.py`:

- Path chứa `/{name}/` cho `tartan_drive`, `recon`, `scand`, `sacson`, `stanford`.
- Nếu không: `jackal_*` → `recon`; `random_mdps_*` → `scand`; `Jan-`…`Dec-` → `sacson`; `no*`/`sim*` → `stanford`; còn lại → `lcvn`.
- **Quan trọng cho Phase 2**: theo README chính thức, thư mục test có dạng `LCVN_test_00001` (ẩn tên source), trong khi ta cần `s_src` để nhân lại đơn vị mét. Giải pháp:
  1. Train một **bộ phân loại source từ ảnh `0.jpg`** (linear probe trên feature vision hoặc cho VLM xuất token `<src>recon</src>` đầu tiên) — camera/môi trường của 5 dataset khác nhau rất rõ nên độ chính xác dự kiến > 98%.
  2. Hoặc lấy **vector trung bình có trọng số** `s = Σ p(src|img) · s_src` khi nhân lại sang mét.

### 6.5. Action ranges (`DATASET_RANGES`, per-step global)

| Source | `dxy` | `dyaw` |
|---|---|---|
| `tartan_drive` | `[-2.05, 2.05]` | `[-0.17, 0.17]` |
| `recon` | `[-2.46, 2.46]` | `[-1.87, 1.87]` |
| `scand` | `[-0.7879, 0.8518]` | `[-0.48, 0.48]` |
| `sacson` | `[-1.35, 1.35]` | `[-2.82, 2.82]` |
| `stanford` | `[-0.18, 0.18]` | `[-0.63, 0.63]` |
| `lcvn` (default) | `[-2.46, 2.46]` | `[-2.82, 2.82]` |

Vì giờ output nằm trên lưới gốc, range này **áp dụng được** để clamp per-step (dùng `‖(dx,dy)‖` và `|dyaw|`).

### 6.6. Manifest (JSONL mỗi split)

```json
{
  "episode_id": "recon/jackal_.../0",
  "split": "val_seen",
  "image": "/path/to/0.jpg",
  "instruction": "Turn left at the ...",
  "style": "intricate",
  "source": "recon",
  "T": 18,
  "reference_global": [[X, Y, yaw], "..."],
  "reference_local": [[x, y, psi], "..."],
  "route_length": 12.34,
  "average_step_length": 0.72
}
```

Thống kê theo source (tính từ train, dùng cho prompt + prior): median `T`, median step length, median route length.

### 6.7. Augmentation (đề xuất, ablation)

- **Mirror**: lật ảnh ngang ⇔ `y → −y`, `ψ → −ψ`, đổi `left ↔ right` trong instruction. Gấp đôi dữ liệu, cân bằng trái/phải.
- Không augment hình học khác (làm sai quan hệ ảnh–route).

### 6.8. Ảnh

256×256 native; normalize theo processor Qwen2.5-VL; ablation 448.

---

## 7. Model

### 7.1. Base model

- **Qwen2.5-VL-3B-Instruct** (`transformers` + `qwen-vl-utils`).
- Vision encoder frozen ở bản đầu; LoRA ở LLM (+ merger nếu underfit).
- Fallback: unfreeze vision, Qwen2.5-VL-7B hoặc Qwen3-VL-4B.

### 7.2. LoRA

- Targets: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
- `r = 16–32`, `alpha = 2r`, `dropout = 0.05`, bf16, gradient checkpointing, flash-attn 2 nếu có.

### 7.3. Prompt

```text
Task: open-loop navigation. Predict the full future trajectory from the initial view.
Frame: x forward, y left (meters); yaw CCW (radians, continuous), all relative to the start pose.
Output: number of steps T, then T-1 poses, one per original time step.
Source: {source}  | typical step: {med_step:.2f} m | typical route: {med_route:.1f} m | typical T: {med_T}
Instruction: {instruction}
```

### 7.4. Output grammar (Head A)

```text
<T>5</T>
<p>0.82 0.01 0.00</p>
<p>1.65 0.03 0.02</p>
<p>2.30 0.40 0.61</p>
<p>2.55 1.10 1.20</p>
```

- Parser regex: `<p>\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*</p>`.
- Ablation format để giảm token: centimet/miliradian số nguyên (`82 1 0`).
- Số pose parse được ≠ `T−1` → tin số pose thực tế, log lỗi.
- Parse thất bại → fallback retrieval baseline.

### 7.5. Loss

- Head A: causal LM, mask prompt (`labels = -100`), loss trên `<T>` + các pose.
- Head B (ablation): `T_max` learnable query → MLP → `(x, y, ψ, valid)`; loss `L1(pose)·valid + BCE(valid)`. Tham khảo `QVLA/openvla-oft/prismatic/models/action_heads.py`.

### 7.6. Hyperparameters dự kiến

| Tham số | Giá trị |
|---|---|
| Image size | 256×256 |
| Max sequence length | 1024 |
| Batch | 8 (grad accum 2–4) |
| LR | `1e-4` (LoRA), cosine, warmup 3% |
| Epochs | 1–3 |
| Precision | bf16 |
| Checkpoint | mỗi 500–1000 step → Drive |
| Seed | 42 |

---

## 8. Training plan

| Stage | Nội dung | Tiêu chí qua |
|---|---|---|
| 0 — Overfit | 100 sample, 50–100 step | Loss → ~0, parse 100%, round-trip đúng |
| 1 — Subset | 5–10k sample cân bằng source/style, 1–2 epoch | Vượt retrieval baseline trên 300 ep val_seen |
| 2 — Full | Toàn bộ train | Eval val_seen + val_unseen |
| 3 — Ablation | 256 vs 448; có/không source; có/không ảnh; mirror aug; format số; Head B | Chọn theo local score |

---

## 9. Inference, decoding và hậu xử lý

### 9.1. Engine

- **vLLM** với LoRA adapter (hoặc merge), batch lớn.
- Head B: một forward pass, batch thường.

### 9.2. MBR decoding (+ kết hợp retrieval & cross-style)

```text
C_vlm = {greedy} ∪ {K sample từ VLM, temperature 0.7, top-p 0.9}     # K = 8
C_ret = {top-M trajectory từ tập train có instruction giống nhất}    # M = 3 (tuỳ chọn)
C     = C_vlm ∪ C_ret

best = argmax_{c ∈ C}  mean_{c' ∈ C, c' ≠ c}  score(pred=c, ref=c')
```

- `score` = metric chính thức (FRF · HTF-factor · bracket).
- **Vì sao gộp thêm `C_ret` (retrieval)**:
  - Khi VLM tự tin, 8 mẫu trong `C_vlm` chụm lại quanh một hướng → tự thắng áp đảo 3 mẫu retrieval.
  - Khi VLM lúng túng (tản mát mỗi mẫu một hướng) hoặc sinh lỗi cú pháp, các mẫu retrieval (vốn là đường đi thật, mượt và đúng độ dài) sẽ làm "mỏ neo" kéo điểm trung bình về hướng hợp lý.
  - Có thể chỉ cho `C_ret` làm **người chấm** (`c'`) hoặc vừa chấm vừa làm ứng viên (`c`) — kiểm thử trên val.
- **Cross-style pooling (chỉ bật nếu Terms trên CodaBench cho phép)**: nếu 3 episode có `0.jpg` giống hệt nhau (cùng mã băm SHA256), gộp ứng viên của cả 3 instruction lại thành `3K` mẫu rồi chạy MBR một lần. Luôn xuất song song **bản độc lập từng episode** làm bản nộp chính an toàn.
- Fréchet trong FRF có chi phí đáng kể → nếu chậm dùng xấp xỉ (discrete Fréchet trên ≤ 30 điểm) để chọn, metric đầy đủ để báo cáo.
- Ablation K ∈ {1, 4, 8, 16}, M ∈ {0, 3}.

### 9.3. Hậu xử lý

1. Parse; bỏ pose NaN/trùng.
2. Yaw liên tục; `dyaw ∈ (−π, π)`.
3. **Deadband yaw**: dao động `|Δψ| < δ` (δ ≈ 2°) có dấu xen kẽ → 0.
4. **Length shrink**: scale pose quanh gốc theo `α ∈ [0.85, 1.0]`, tune trên val (theo source nếu cần).
5. Clamp per-step theo `DATASET_RANGES` của source.
6. Pose → action local (5.4).

### 9.4. Submission JSON (cần verify với example ZIP)

```json
{
  "split": "val_seen",
  "episodes": [
    {"episode_id": "recon/jackal_.../0", "actions": [[0.82, 0.01, 0.00], [0.83, 0.02, 0.02]]}
  ]
}
```

Cần verify: tên file, `episode_id`, field `split`, thứ tự episode.

---

## 10. Local evaluation

### 10.1. Scorer

Wrap `demonstration.py` (SR, ATE, RPE, FRF, HTF, composite). Verify cách scorer tạo `predicted_yaw` từ action (cộng dồn? wrap?).

### 10.2. Harness — `worldnav/eval/local_scorer.py`

```text
load_manifest(split); load_prediction_json(path)
for episode: pred = integrate_actions(actions) ; metrics = score(pred, reference_local)
aggregate theo split / style / source ; xuất breakdown FRF/HTF/ATE/RPE/SR
```

### 10.3. Baselines

| # | Baseline | Mục đích |
|---|---|---|
| 1 | Heuristic keyword | Validate scorer + format |
| 2 | **Retrieval theo text** (embed instruction, kNN trong train cùng source, MBR trên k láng giềng) | Lower bound mạnh |
| 3 | Retrieval ảnh + text | So đóng góp ảnh trong retrieval |
| 4 | VLM **không ảnh** | Đo đóng góp của ảnh |
| 5 | VLM đầy đủ | Main |
| 6 | NaVILa zero-shot (tuỳ chọn) | Comparison cho bài báo |

### 10.4. CodaBench smoke test

Sau baseline 1/2, nộp **1 lần** để verify format và độ lệch local vs official.

---

## 11. CodaBench / Submission

- Competition: `https://www.codabench.org/competitions/18185/`
- Phase 1: `val_seen` 10,806 + `val_unseen` 4,500 episode; 5 submission/ngày, 200 tổng.
- Phase 2: `test` 15,303 episode; test data: `https://drive.google.com/drive/folders/1QWGsRBB8KlS_v9Jf0S51C3SpKltL_ZPL?usp=sharing`
- Best score được giữ. Chỉ nộp sau khi local scorer + format ổn.

---

## 12. World model (ngoài đường chính — cho bài báo)

Chỉ làm nếu submission chính đã ổn định.

- Feature extractor **cùng không gian ảnh–text**: SigLIP/CLIP (không trộn DINOv2 với CLIP-text).
- Hoặc thay WM bằng **critic contrastive** `s(trajectory, instruction, f0)` train với negative = trajectory của instruction khác cùng scene / mirror sai.
- Dùng làm thêm một term trong MBR: `score_total = MBR + λ·critic`.
- Không cải thiện val → bỏ khỏi submission.

---

## 13. Demo realtime (sau 30/11)

| Vấn đề | Trạng thái |
|---|---|
| GPU chạy VLM cho robot | Thiếu (local không GPU; Colab trễ mạng) → laptop GPU / Jetson / server LAN |
| Scale | LCVN bước 0.2–2 m; RX238 humanoid bước nhỏ → map tỉ lệ + giới hạn vận tốc |
| Camera | Humanoid thấp, rung → domain gap |
| Closed-loop | Demo được replan receding-horizon 1 Hz |
| Low-level | PPO 50 Hz + TinyML/ESP32 theo `docs/qvla_distill_tinyml_plan.md` |
| Quant | AWQ/bnb 4-bit chuẩn (QVLA nếu làm bài báo) |

Chuyển đổi: pose → `v = Δp/dt, ω = Δψ/dt` → interpolate 50 Hz → controller. Clamp vận tốc, watchdog, stop khẩn cấp.

---

## 14. Code layout

```text
worldnav/
  configs/        data.yaml, model_qwen25vl3b.yaml, train_lora.yaml, eval.yaml
  data/           prepare_lcvn.py, lcvn_dataset.py, geometry.py, augment.py, source_stats.py
  models/         prompt.py, parser.py, regression_head.py (ablation)
  train/          train_vlm.py
  eval/           local_scorer.py, metric.py (wrap demonstration.py), evaluate.py,
                  mbr.py, postprocess.py, generate_submission.py
  baselines/      heuristic.py, retrieval.py
  infer/          vllm_infer.py
  scripts/        smoke_test.sh, run_train.sh, run_eval.sh
  tests/          test_geometry.py, test_parser.py, test_scorer.py, test_mbr.py, test_postprocess.py
```

Không sửa: `LCVN/`, `NaVILA/`, `QVLA/`.

---

## 15. Tests

### Unit

1. `global → local pose → actions → integrate` khớp `< 1e-6`.
2. Yaw unwrapped: trajectory quay > π không tạo `dyaw` ±2π.
3. Parser: hợp lệ / thiếu pose / số lỗi / rỗng.
4. Scorer synthetic: identical → 100; lệch vị trí → ATE↑; rung yaw → HTF↓; đi thừa → FRF↓; **bước sai mật độ → ATE/RPE↑ (regression test cho lỗi v1)**.
5. MBR: candidate trùng ref nhận điểm cao nhất; chọn đúng "trung tâm".
6. Mirror augment: mirror 2 lần = identity.

### Integration

1. Overfit 100 sample. 2. Generate 10 episode → scorer. 3. Validate JSON schema. 4. CodaBench smoke test.

---

## 16. Timeline

| Thời gian | Việc chính | Deliverable |
|---|---|---|
| **Nov 10** | Step 0: inspect pkl + example ZIP; thống kê T/step theo source | Format spec, manifest schema |
| **Nov 11–12** | Data pipeline + geometry + tests | Manifest train/val |
| **Nov 13** | Local scorer + heuristic + retrieval text | Baseline score |
| **Nov 14** | CodaBench smoke test; setup vLLM trên Colab | Xác nhận format, engine |
| **Nov 15–21** | VLM overfit → subset → full | Checkpoint, local eval |
| **Nov 22–25** | MBR + hậu xử lý + ablation; Phase 1 submissions | Best val score |
| **Nov 26–27** | Head B / critic (nếu kịp) | Ablation |
| **Nov 28–30** | Phase 2 test inference + final | Final JSON/ZIP |

---

## 17. Rủi ro và giảm thiểu

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| Không có official checkpoint | Cao | Fine-tune 3B; subset trước |
| Format `episode_id`/style chưa rõ | Cao | Step 0 |
| Inference quá chậm (30k ep × K) | Cao | vLLM; giảm K; Head B |
| Scale route sai (đi thừa/thiếu) | Cao | Source stats trong prompt, MBR, length shrink |
| Local scorer lệch official | TB | Smoke test sớm |
| Colab A100 hết giờ | TB | Checkpoint Drive, resume, subset |
| 3B underfit | TB | 448, unfreeze vision, 7B / Qwen3-VL |
| Overfit seen scenes | TB | Eval val_unseen, mirror aug |
| T > 26 ở một số source | Thấp | Verify ở Step 0; tăng `T_max` / max tokens |

---

## 18. Open questions

1. Phân bố `T` và step length theo source (xác nhận lưới gốc ≤ ~26).
2. Cấu trúc 3 instruction styles trong pkl.
3. `episode_id` test có lộ source không.
4. Scorer chính thức tạo `predicted_yaw` từ action thế nào.
5. vLLM + Qwen2.5-VL / Qwen3-VL trên Colab A100.
6. Example submission ZIP: tên file, schema.
7. Phase 2 test data: format có giống val không.

---

## 19. References

### Competition / toolkit

- Track repo: `https://github.com/roboworld2026/track1`
- Metric: `https://raw.githubusercontent.com/roboworld2026/track1/main/demonstration.py`
- CodaBench: `https://www.codabench.org/competitions/18185/`
- Challenge site: `https://f1y1113.github.io/worldnav-challenge/`

### Dataset

- `https://huggingface.co/datasets/fly1113/LCVN`; script `LCVN/download_data.sh`

### Local code tham khảo

- `LCVN/lcvn-uni/scripts/action_utils.py` — source ranges, detection.
- `LCVN/lcvn-uni/scripts/navigation.py` — đọc `traj_data.pkl`.
- `LCVN/lcvn-uni/scripts/metrics.py` — ATE/RPE (index-aligned).
- `LCVN/lcvn-uni/scripts/customize_trainer.py` — rollout, `max_steps = 26`.
- `QVLA/openvla-oft/prismatic/models/action_heads.py` — regression head tham khảo.
- `docs/qvla_distill_tinyml_plan.md` — hướng realtime/robot.

---

## 20. Tóm tắt một dòng

> Qwen2.5-VL-3B + LoRA dự đoán **pose tuyệt đối trên đúng lưới thời gian gốc** từ một ảnh + instruction,
> chọn kết quả bằng **MBR theo metric chính thức**, hậu xử lý theo cấu trúc metric (yaw mượt, hơi ngắn),
> chạy inference bằng vLLM, và chỉ nộp CodaBench sau khi local scorer khớp.
