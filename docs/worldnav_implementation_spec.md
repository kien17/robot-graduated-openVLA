# Đặc tả triển khai `worldnav/` (Hand-off cho OpenCode)

- **Kiến trúc gốc**: [worldnav_lcvn_architecture.md](file:///media/kien/Data/Research/robot-graduated-openVLA/docs/worldnav_lcvn_architecture.md)
- **Nguyên tắc cứng**:
  1. **Không sửa** bất kỳ file nào trong `LCVN/`, `NaVILA/`, `QVLA/`, `features/`, `prismatic/`.
  2. Mọi code mới đặt trong thư mục `worldnav/` ở root repo.
  3. Máy local **không có GPU** và **không cài sẵn PyTorch** → các module xử lý hình học, parser, metric, hậu xử lý, MBR, heuristic baseline và unit test ở **Phase A chỉ dùng Python chuẩn + `numpy`** để chạy test ngay trên máy local. Các module cần `torch` / `transformers` / `vllm` (Phase B, C) sẽ chạy trên Colab A100.

---

## Tổng quan thứ tự làm việc (4 Phase)

```text
Phase A (Local, chỉ numpy/stdlib — LÀM NGAY):
  A1. worldnav/eval/metric.py          (chấm điểm chính thức từ demonstration.py)
  A2. worldnav/data/geometry.py        (global ↔ local pose ↔ local actions, chuẩn hoá s_src)
  A3. worldnav/models/parser.py        (format & parse chuỗi <src>...<T>...<p>...)
  A4. worldnav/eval/postprocess.py     (deadband yaw, length shrink, clamp theo source)
  A5. worldnav/eval/mbr.py             (hội đồng bầu chọn MBR: VLM + Retrieval)
  A6. worldnav/tests/test_phase_a.py   (unit test kiểm chứng toàn bộ A1–A5)

Phase B (Data & Baselines — chạy local/Colab khi có tar/ZIP):
  B1. worldnav/data/inspect_step0.py   (đọc thử tar & example ZIP, thống kê s_src, T)
  B2. worldnav/data/prepare_lcvn.py    (stream-extract 0.jpg + traj_data.pkl → manifest JSONL)
  B3. worldnav/data/augment.py         (mirror ngang ảnh + đảo dấu y, ψ + đổi left↔right)
  B4. worldnav/baselines/heuristic.py  (bắt keyword → sinh trajectory)
  B5. worldnav/baselines/retrieval.py  (TF-IDF / embedding câu lệnh → lấy top-M đường đi thật)
  B6. worldnav/eval/local_scorer.py & generate_submission.py (chấm manifest & đóng gói ZIP)

Phase C (Model Training — chạy trên Colab A100):
  C1. worldnav/models/prompt.py        (tạo prompt + target cho Qwen2.5-VL)
  C2. worldnav/data/lcvn_dataset.py    (PyTorch Dataset cho cả Head A và Head B)
  C3. worldnav/train/train_head_a.py   (LoRA SFT sinh chuỗi text <src><T><p>...)
  C4. worldnav/models/regression_head.py & train_head_b.py (Head B kiểu OpenVLA-OFT: learnable queries → MLP → L1 + BCE)
  C5. worldnav/models/source_cls.py    (bộ phân loại source từ 0.jpg cho Phase 2 test)

Phase D (Inference & Ensembling — chạy trên Colab A100):
  D1. worldnav/infer/vllm_infer.py     (chạy batch vLLM sinh K=8 mẫu cho Head A)
  D2. worldnav/infer/head_b_infer.py   (chạy batch forward pass cho Head B)
  D3. worldnav/infer/run_pipeline.py   (gộp ứng viên Head A + Head B + Retrieval → MBR → postprocess → xuất 2 bản JSON: chuẩn độc lập & cross-style)
```

---

## Chi tiết từng file cần viết ở Phase A (Làm ngay trên máy local)

### File 1: `worldnav/__init__.py` (rỗng)

### File 2: `worldnav/eval/metric.py`
**Mục đích**: Chứa nguyên bản các hàm chấm điểm của cuộc thi (`demonstration.py`) + hàm tích phân từ `actions` sang `predicted_xy, predicted_yaw` + hàm tính điểm tổng hợp `compute_episode_score`.

**Yêu cầu hàm & chữ ký (signatures)**:
```python
def integrate_local_actions(
    actions: list[list[float]],
    initial_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[list[tuple[float, float]], list[float]]:
    """
    Input:
      actions: [[dx, dy, dyaw], ...] trong frame local hiện tại của từng bước.
      initial_pose: (x0, y0, yaw0), mặc định (0, 0, 0).
    Quy tắc tích phân (T+1 điểm từ T bước action):
      x_{t+1}   = x_t + cos(yaw_t) * dx_t - sin(yaw_t) * dy_t
      y_{t+1}   = y_t + sin(yaw_t) * dx_t + cos(yaw_t) * dy_t
      yaw_{t+1} = yaw_t + dyaw_t   # KHÔNG wrap ở đây để giữ tính liên tục cho HTF
    Return:
      predicted_xy:  [(x0, y0), (x1, y1), ..., (x_T, y_T)]
      predicted_yaw: [yaw0, yaw1, ..., yaw_T]
    """

def success_rate(predicted_xy, goal_xy, average_step_length: float) -> int: ...
def absolute_trajectory_error(predicted_xy, reference_xy) -> float: ...
def relative_pose_error(predicted_xy, reference_xy) -> float: ...
def full_route_fidelity(predicted_xy, reference_xy) -> float: ...
def heading_and_turn_fidelity(predicted_xy, predicted_yaw, reference_xy, reference_yaw) -> float: ...

def compute_episode_metrics(
    predicted_xy: list[tuple[float, float]],
    predicted_yaw: list[float],
    reference_xy: list[tuple[float, float]],
    reference_yaw: list[float],
    average_step_length: float | None = None,
    fast_frechet: bool = False,
) -> dict[str, float]:
    """
    Nếu average_step_length là None: tự tính từ reference_xy:
      total_ref_len / max(1, len(reference_xy) - 1)
    Nếu fast_frechet=True (dùng khi chạy MBR cần tốc độ):
      dùng discrete Fréchet trên đường đã downsample tối đa 30 điểm thay cho bracketed_frechet_scaled.
    Công thức composite:
      score = FRF * (1.0 + HTF) / 2.0 * (0.70 + 0.10 * SR + 0.10 / (1.0 + ATE) + 0.10 / (1.0 + RPE))
    Return dict:
      {"sr": ..., "ate": ..., "rpe": ..., "frf": ..., "htf": ..., "score": score * 100.0}
    """
```
> **Lưu ý**: Copy chính xác phần thân 5 hàm gốc từ `demonstration.py` (đã lưu trong `session-ses_e4be.md` dòng 14348–14685).

---

### File 3: `worldnav/data/geometry.py`
**Mục đích**: Chuyển đổi toạ độ giữa Global ↔ Local Pose (trên lưới gốc, có chuẩn hoá theo `s_src`) ↔ Local Actions `[dx, dy, dyaw]`.

**Bảng hằng số mặc định trong file**:
```python
# Giá trị khởi tạo từ DATASET_RANGES của LCVN; sẽ được cập nhật chính xác từ tập train ở Step 0
DEFAULT_SOURCE_STEP_SCALE: dict[str, float] = {
    "tartan_drive": 1.00,
    "recon": 0.80,
    "scand": 0.45,
    "sacson": 0.50,
    "stanford": 0.12,
    "lcvn": 0.60,
}

DATASET_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "tartan_drive": {"dxy": (-2.05, 2.05), "dyaw": (-0.17, 0.17)},
    "recon":        {"dxy": (-2.46, 2.46), "dyaw": (-1.87, 1.87)},
    "scand":        {"dxy": (-0.7879, 0.8518), "dyaw": (-0.48, 0.48)},
    "sacson":       {"dxy": (-1.35, 1.35), "dyaw": (-2.82, 2.82)},
    "stanford":     {"dxy": (-0.18, 0.18), "dyaw": (-0.63, 0.63)},
    "lcvn":         {"dxy": (-2.46, 2.46), "dyaw": (-2.82, 2.82)},
}
```

**Yêu cầu hàm**:
```python
def detect_source_from_id(episode_or_path: str) -> str:
    """Port logic từ LCVN/lcvn-uni/scripts/action_utils.py."""

def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Đưa góc về [-pi, pi): np.arctan2(np.sin(angle), np.cos(angle))."""

def unwrap_angles(yaws: list[float] | np.ndarray) -> np.ndarray:
    """Giữ chuỗi góc liên tục: yaw_0, rồi cộng dồn wrap_angle(yaw_t - yaw_{t-1})."""

def global_to_local_poses(
    positions_xy: np.ndarray,   # shape (T, 2)
    yaws: np.ndarray,           # shape (T,)
    step_scale: float = 1.0,    # s_src; nếu = 1.0 thì trả về mét thật
) -> np.ndarray:
    """
    Return mảng shape (T, 3) gồm [x_local / step_scale, y_local / step_scale, psi_unwrapped],
    trong đó hàng 0 luôn là [0.0, 0.0, 0.0].
    Công thức:
      dx_g = X_t - X_0; dy_g = Y_t - Y_0; psi_0 = yaws[0]
      x_t  = ( cos(psi_0) * dx_g + sin(psi_0) * dy_g) / step_scale
      y_t  = (-sin(psi_0) * dx_g + cos(psi_0) * dy_g) / step_scale
      psi  = unwrap_angles(yaws) - psi_0
    """

def local_poses_to_actions(
    poses_local: np.ndarray,    # shape (T, 3), hàng 0 là (0,0,0), đã nhân lại s_src (đơn vị mét)
) -> list[list[float]]:
    """
    Chuyển chuỗi T pose (gồm cả gốc (0,0,0) ở index 0) thành T-1 bước action local [dx, dy, dyaw].
    Với mỗi t từ 0 đến T-2:
      Δx   = x_{t+1} - x_t
      Δy   = y_{t+1} - y_t
      dx   =  cos(psi_t) * Δx + sin(psi_t) * Δy
      dy   = -sin(psi_t) * Δx + cos(psi_t) * Δy
      dyaw = wrap_angle(psi_{t+1} - psi_t)
    """

def scale_normalized_poses(poses_norm: np.ndarray, step_scale: float) -> np.ndarray:
    """Nhân cột x, y (cột 0, 1) với step_scale; giữ nguyên cột psi (cột 2)."""
```

---

### File 4: `worldnav/models/parser.py`
**Mục đích**: Định dạng chuỗi target cho Head A và parse chuỗi do VLM sinh ra về mảng pose.

**Quy ước format chuỗi**:
```text
<src>recon</src>
<T>5</T>
<p>1.02 0.01 0.00</p>
<p>2.06 0.04 0.02</p>
<p>2.88 0.50 0.61</p>
<p>3.19 1.38 1.20</p>
```
*(Gồm `T-1` thẻ `<p>`, không ghi pose gốc `(0,0,0)` vì luôn cố định; toạ độ `x, y` trong `<p>` là toạ độ **đã chia cho `s_src`**).*

**Yêu cầu hàm**:
```python
def format_target_string(
    poses_norm: np.ndarray,   # shape (T, 3), hàng 0 là (0,0,0)
    source: str = "lcvn",
    decimals: int = 2,
) -> str:
    """Xuất chuỗi đúng format trên từ hàng 1..T-1 của poses_norm."""

def parse_prediction_string(
    text: str,
    default_source: str = "lcvn",
    max_poses: int = 64,
) -> dict:
    """
    Dùng regex bắt:
      - source trong <src>...</src> (nếu thiếu dùng default_source)
      - T_decl trong <T>...</T> (nếu thiếu dùng len(poses) + 1)
      - tất cả các thẻ <p> x y psi </p> (chấp nhận cả số âm, số thực, khoảng trắng thừa)
    Tự động ghép hàng [0.0, 0.0, 0.0] lên đầu để tạo mảng poses_norm shape (T_actual, 3).
    Return:
      {
        "valid": bool,               # True nếu parse được ít nhất 1 thẻ <p>
        "source": str,
        "declared_T": int | None,
        "poses_norm": np.ndarray,    # shape (N+1, 3), đã có (0,0,0) ở đầu
      }
    """
```

---

### File 5: `worldnav/eval/postprocess.py`
**Mục đích**: Hậu xử lý mảng pose/action để tối ưu trực tiếp các thành phần của công thức điểm (HTF và FRF).

**Yêu cầu hàm**:
```python
def apply_yaw_deadband(poses: np.ndarray, deadband_rad: float = math.radians(2.0)) -> np.ndarray:
    """
    Loại bỏ hiện tượng yaw rung trái/phải liên tiếp gây phạt nặng trong _turn_cost của HTF.
    Duyệt qua các gia số dpsi_t = psi_{t+1} - psi_t:
      Nếu |dpsi_t| < deadband_rad và dpsi_t * dpsi_{t-1} < 0 (đổi dấu liên tiếp):
        gán psi_{t+1} = psi_t.
    """

def apply_length_shrink(poses: np.ndarray, shrink_factor: float = 0.95) -> np.ndarray:
    """
    Vì FRF phạt đi thừa nặng gấp đôi đi thiếu, co nhẹ toạ độ (x, y) theo hệ số shrink_factor in (0, 1]:
      poses[:, :2] *= shrink_factor (giữ nguyên yaw).
    """

def clamp_actions_by_source(
    actions: list[list[float]],
    source: str,
    margin: float = 1.15,
) -> list[list[float]]:
    """
    Clamp dx, dy vào DATASET_RANGES[source]['dxy'] * margin
    và dyaw vào DATASET_RANGES[source]['dyaw'] * margin.
    """

def postprocess_poses_to_actions(
    poses_norm: np.ndarray,
    source: str,
    step_scale: float | None = None,
    deadband_deg: float = 2.0,
    shrink_factor: float = 0.95,
    clamp_margin: float = 1.15,
) -> list[list[float]]:
    """
    Pipeline đầy đủ:
      1. Lấy step_scale (nếu None thì tra DEFAULT_SOURCE_STEP_SCALE[source]).
      2. Nhân lại s_src: poses_m = scale_normalized_poses(poses_norm, step_scale).
      3. Unwrap cột yaw của poses_m.
      4. apply_yaw_deadband(poses_m, radians(deadband_deg)).
      5. apply_length_shrink(poses_m, shrink_factor).
      6. actions = local_poses_to_actions(poses_m).
      7. actions = clamp_actions_by_source(actions, source, clamp_margin).
      8. Nếu danh sách rỗng thì trả về [[0.0, 0.0, 0.0]].
    """
```

---

### File 6: `worldnav/eval/mbr.py`
**Mục đích**: Thực hiện bầu chọn Minimum Bayes Risk (MBR) giữa các đường đi ứng viên (từ Head A, Head B, và Retrieval).

**Yêu cầu hàm**:
```python
def select_best_trajectory_mbr(
    candidates_actions: list[list[list[float]]],
    candidates_weights: list[float] | None = None,
    fast_frechet: bool = True,
) -> dict:
    """
    Input:
      candidates_actions: danh sách M ứng viên, mỗi ứng viên là chuỗi action [[dx, dy, dyaw], ...].
      candidates_weights: trọng số tin cậy của từng ứng viên (ví dụ VLM=1.0, Retrieval=0.7).
    Cách tính:
      1. Tích phân tất cả M ứng viên sang (xy_m, yaw_m) bằng integrate_local_actions.
      2. Với mỗi ứng viên i:
           utility_i = sum_{j != i} w_j * compute_episode_metrics(
               xy_i, yaw_i, xy_j, yaw_j, fast_frechet=fast_frechet
           )["score"] / sum_{j != i} w_j
      3. Chọn i* = argmax_i utility_i.
    Return:
      {
        "best_index": int,
        "best_actions": list[list[float]],
        "utilities": list[float],
      }
    """
```

---

### File 7: `worldnav/tests/test_phase_a.py`
**Mục đích**: Bộ test tự động kiểm tra toàn bộ Phase A bằng `pytest` hoặc `python3 -m unittest`.

**Các test bắt buộc**:
1. `test_roundtrip_geometry`: Tạo một đường cong tổng hợp `(X_t, Y_t, Ψ_t)` dài 15 bước (có đoạn quay góc vượt qua `π` để test unwrap) → `global_to_local_poses(step_scale=0.8)` → `scale_normalized_poses(0.8)` → `local_poses_to_actions` → `integrate_local_actions`. Kiểm tra sai số giữa pose tích phân lại và pose local ban đầu `< 1e-6`, điểm `compute_episode_metrics` đạt `100.0`.
2. `test_step_density_bug_regression`: Dùng cùng một đường đi mẫu, nhưng nếu chia nhỏ thành bước 0.10 m (như kiến trúc v1 cũ) thì `ATE` và `RPE` bị tăng vọt so với giữ nguyên lưới bước gốc — chứng minh bằng số việc giữ lưới gốc là đúng.
3. `test_length_asymmetry`: Kiểm tra với cùng sai lệch 20%, dự đoán ngắn hơn (`k = 0.8`) cho điểm `FRF` cao hơn dự đoán dài hơn (`k = 1.2`).
4. `test_yaw_deadband_improves_htf`: Tạo một đường thẳng nhưng cộng nhiễu răng cưa `±1.5°` vào yaw ở mỗi bước → kiểm tra trước khi lọc `HTF` bị tụt mạnh, sau khi qua `apply_yaw_deadband` thì `HTF` hồi phục về `~1.0`.
5. `test_parser_format_and_fault_tolerance`: Kiểm tra `format_target_string` → `parse_prediction_string` khớp hoàn toàn; kiểm tra chuỗi bị cắt cụt hoặc thiếu thẻ `<src>` vẫn parse được các thẻ `<p>` hợp lệ.
6. `test_mbr_with_retrieval_anchor`: Tạo 5 ứng viên VLM chụm quanh đường đúng + 2 ứng viên nhiễu đi lạc + 2 ứng viên Retrieval gần đường đúng → kiểm tra `select_best_trajectory_mbr` chọn đúng ứng viên nằm ở tâm cụm đúng.

---

## Chi tiết Phase B (Data, Baselines & Submission — làm ngay sau khi Phase A pass test)

### File 8: `worldnav/data/inspect_step0.py`
Script CLI chạy trên tập `val_seen.tar` (stream không cần giải nén hết ra ổ cứng bằng thư viện chuẩn `tarfile` ở chế độ `r|*')` và file `example_submission.zip` (nếu có):
- In cấu trúc thực tế của `traj_data.pkl` (kiểu dữ liệu của `instruction`, `position`, `yaw`, `delta`).
- Tính và lưu file `worldnav/configs/source_stats.json` gồm: `median_step_length (s_src)`, `median_route_length`, `median_T`, `p95_T` cho từng source (`recon`, `scand`, `tartan_drive`, `sacson`, `stanford`).
- Kiểm tra xem các episode trong `val` / `test` có dùng chung ảnh `0.jpg` (bằng SHA256) không.

### File 9: `worldnav/data/prepare_lcvn.py`
Đọc `.tar` bằng streaming, chỉ trích xuất `0.jpg` và `traj_data.pkl`, chuyển đổi sang pose local chuẩn hoá bằng `geometry.py`, tách 3 kiểu instruction thành 3 dòng trong manifest JSONL (`train.jsonl`, `val_seen.jsonl`, `val_unseen.jsonl`).

### File 10: `worldnav/baselines/heuristic.py` & `retrieval.py`
- `heuristic.py`: đọc câu lệnh, bắt các mẫu số học (`"(\d+(?:\.\d+)?)\s*(?:m|meters)"`, `"turn (left|right)"`, `"slightly"`, `"sharply"`) để dựng chuỗi pose trên lưới trung vị của source.
- `retrieval.py`: dùng `TfidfVectorizer` (hoặc `numpy` BM25 thuần nếu không có `sklearn`, và thêm lựa chọn embedding `sentence-transformers` khi chạy trên Colab) để tìm top-M câu lệnh giống nhất trong `train.jsonl` (ưu tiên cùng source), trả về chuỗi action thật của chúng để:
  1. Làm baseline độc lập nộp smoke-test lên CodaBench.
  2. Cấp `C_ret` (M=3 ứng viên mỏ neo) cho hàm `select_best_trajectory_mbr`.

---

## Chi tiết Phase C & D (Train Head A + Head B & Inference trên Colab)

### File 11: `worldnav/train/train_head_a.py`
- Load `Qwen/Qwen2.5-VL-3B-Instruct` bằng `transformers` + `peft` (LoRA `r=32, alpha=64` vào `q,k,v,o,gate,up,down_proj`).
- Mask toàn bộ token của prompt (`labels = -100`), chỉ tính Cross-Entropy loss trên chuỗi `<src>...</src>\n<T>...</T>\n<p>...</p>`.

### File 12: `worldnav/models/regression_head.py` & `worldnav/train/train_head_b.py`
- Thiết kế lấy cảm hứng từ `QVLA/openvla-oft/prismatic/models/action_heads.py`:
  - Khởi tạo `T_max = 32` vector query học được (`nn.Parameter(torch.randn(32, hidden_size))`), nối vào cuối chuỗi input của LLM.
  - Lấy hidden states ở layer cuối tại 32 vị trí đó đưa qua một MLP 3 lớp (có Residual + LayerNorm) xuất ra `4` giá trị mỗi bước: `(x_norm, y_norm, psi, stop_logit)`.
  - Loss: `SmoothL1Loss` trên `(x_norm, y_norm, psi)` tại các bước `< T` + `BCEWithLogitsLoss` trên `stop_logit` (bằng 1 từ bước `T-1` trở đi).
  - Cho phép sinh K mẫu cho MBR bằng cách bật **MC Dropout** ở MLP head hoặc kết hợp các checkpoint.

### File 13: `worldnav/infer/run_pipeline.py`
- Nhận đầu vào là manifest của `val_seen`, `val_unseen`, hoặc `test`.
- Thu thập ứng viên từ:
  - Head A (K=8 mẫu qua vLLM + 1 mẫu greedy),
  - Head B (1 mẫu deterministic + K=4 mẫu MC-dropout),
  - Retrieval (M=3 mẫu từ tập train).
- Chạy `select_best_trajectory_mbr` → `postprocess_poses_to_actions`.
- Xuất ra 2 bộ file nộp:
  - `submissions/independent/{val_seen,val_unseen,test}.json` (bản nộp chính, độc lập 100% từng episode).
  - `submissions/cross_style/{val_seen,val_unseen,test}.json` (bản gộp ứng viên theo mã băm ảnh `0.jpg` — dùng để ablation hoặc nộp nếu điều khoản cho phép).

