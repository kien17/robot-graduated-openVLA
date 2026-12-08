# BÁO CÁO TIẾN ĐỘ ĐỒ ÁN & PHÂN TÍCH KỸ THUẬT CHUYÊN SÂU
## Đề tài: Nghiên cứu, Tái hiện và Tích hợp Mô hình Thị giác - Ngôn ngữ - Hành động (NaVILA) điều khiển Robot Humanoid 17-DOF RX238 trong Môi trường Vật lý MuJoCo

---

# PHẦN I: BÁO CÁO TIẾN ĐỘ (THEO MẪU BÁO CÁO GIẢNG VIÊN HƯỚNG DẪN)

## 1. Thông tin chung

* **Tên đồ án / đề tài:** Nghiên cứu và Phát triển Hệ thống Điều khiển Robot Humanoid 17 bậc tự do (RX238) dựa trên Mô hình Thị giác - Ngôn ngữ - Hành động phân cấp (NaVILA / OpenVLA) kết hợp Học tăng cường (PPO) và Chưng cất tri thức hướng tới Nhúng biên (ESP32-S3).
* **Thông tin thực hiện:**
  * Họ tên sinh viên / Nhóm sinh viên:  .... *(cập nhật đầy đủ họ tên & MSSV từng thành viên)*
  * Mã số sinh viên (MSSV): *[Điền MSSV]*
  * Lớp / Khóa: *[Điền Lớp]* — Ngành: Khoa học Máy tính (Trường ĐH Bách Khoa - ĐHQG TP.HCM)
* **Giảng viên hướng dẫn:** *[Ghi rõ Học hàm/Học vị + Họ tên Giảng viên hướng dẫn]*
* **Thời điểm báo cáo:** Báo cáo tiến độ định kỳ — Ngày 12 tháng 11 năm 2026 *(Giai đoạn hoàn tất mô hình hóa RX238 17-DOF, tái hiện & tinh chỉnh LoRA mô hình NaVILA trên A100 và tích hợp điều khiển vòng kín trên MuJoCo)*.

---

## 2. Tóm tắt kế hoạch tổng quan

### 2.1. Mục tiêu của đồ án
Xây dựng một hệ thống điều khiển hoàn chỉnh từ nhận thức đa phương thức (Thị giác + Ngôn ngữ tự nhiên) đến điều khiển chuyển động khớp servo thời gian thực cho **Robot Humanoid RX238 17 bậc tự do (17-DOF)** theo kiến trúc phân cấp 2 tầng (Two-Level Hierarchical VLA):
1. **Tầng 1 — Hoạch định điều hướng cấp cao (High-Level Vision-Language Planner):** Tái hiện và tinh chỉnh (LoRA SFT) mô hình **NaVILA** (`LLaMA-3-8B` + `SigLIP-SO400M-Patch14-384`), nhận chuỗi **8 khung hình lịch sử & hiện tại** từ camera góc nhìn thứ nhất (`head_cam` trên đầu robot) cùng câu lệnh ngôn ngữ tự nhiên để suy luận ra quyết định điều hướng định lượng (đi thẳng $25/50/75\text{ cm}$, rẽ trái/phải $15^\circ/30^\circ/45^\circ$, dừng hoặc thực hiện cử chỉ).
2. **Tầng 2 — Điều khiển vận động cấp thấp (Low-Level Locomotion & Kinematics Policy):** Chuyển đổi lệnh điều hướng từ NaVILA thành vector vận tốc mục tiêu $\mathbf{c} = [v_x, v_y, \omega_z]$ hoặc quỹ đạo khớp, điều khiển 17 khớp servo (16× MG995 + 1× MG90) ở tần số **50 Hz** thông qua chính sách Học tăng cường **Goal-Conditioned PPO** và bộ sinh quỹ đạo động học trên môi trường vật lý **MuJoCo**, đồng bộ hóa song ánh với phần cứng thực tế qua vi điều khiển **ESP32-S3** và mạch **PCA9685**.

### 2.2. Tiến độ tổng thể (Timeline)

| Giai đoạn | Thời gian | Nội dung công việc chính | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Giai đoạn 1 (M1)** | Tuần 1 – Tuần 3 | Thiết kế cơ khí, chuẩn hóa cấu hình 17-DOF (`robot_config.yaml`), xây dựng firmware ESP32-S3 (`Humanoid17`, `Calib17`), giao thức WebSocket JSON (`protocol.md`) và các module nền tảng AI (Memory, Safety, Event Bus, Language Pipeline Qwen2.5-1.5B). | **Hoàn thành (100%)** |
| **Giai đoạn 2 (M2)** | Tuần 4 – Tuần 5 | Đo đạc CAD, hiệu chỉnh xung thực tế 17 servo (`calib_17dof.json`), viết công cụ sinh tự động mô hình vật lý MuJoCo (`gen_mjcf.py` $\rightarrow$ `rx238_humanoid.xml`), hoàn thiện lõi mô phỏng `Rx238Sim` 50 Hz (Camera đầu + IMU 3 chế độ) và kiểm thử đơn vị (Unit Tests). | **Hoàn thành (100%)** |
| **Giai đoạn 3 (M3)** | Tuần 6 – Tuần 7 | **Tái hiện mô hình NaVILA trên GPU A100**, xây dựng pipeline sinh dữ liệu đa khung hình từ sim (`make_p0_data.py`), đăng ký dataset mixture `rx238`, xử lý tương thích FlashAttention-2/SDPA, chạy **Smoke Inference** và huấn luyện **LoRA SFT** trên dữ liệu RX238. | **Hoàn thành (100%)** |
| **Giai đoạn 4 (M4)** | Tuần 7 – Tuần 8 | Xây dựng hệ thống **NaVILA FastAPI Inference Server** trên Colab A100 kết nối qua đường hầm TCP `bore.pub` về máy trạm local chạy **MuJoCo 3D Interactive Benchmark** (`rx238_interactive_benchmark.py`) và thiết lập môi trường huấn luyện đi bộ **PPO** (`Rx238WalkingEnv`). | **Hoàn thành (95%)** |
| **Giai đoạn 5 (M5)** | Tuần 9 – Tuần 11 | Mở rộng quy mô huấn luyện PPO Goal-Conditioned (1M–10M steps) để thay thế hoàn toàn cơ chế dịch chuyển thân (root delta teleport) bằng động lực học tiếp xúc chân thuần túy; mở rộng tập dữ liệu SFT NaVILA trong cảnh có vật cản. | **Đang thực hiện** |
| **Giai đoạn 6 (M6)** | Tuần 12 – Bảo vệ | Lượng tử hóa (Quantization QVLA) & Chưng cất tri thức (Knowledge Distillation) từ PPO Teacher sang mạng Student MLP/GRU nhỏ (Int8) nhúng lên ESP32-S3 (`PolicyRunner`), đánh giá toàn diện Sim-to-Real và hoàn thiện cuốn luận văn + slide bảo vệ. | **Kế hoạch tiếp theo** |

---

## 3. Nội dung đã thực hiện (Thành tựu & Minh chứng cụ thể)

Tính đến thời điểm báo cáo hiện tại, nhóm đã hoàn thành trọn vẹn các hạng mục cốt lõi liên quan đến **Robot RX238** và **Mô hình NaVILA**:

### 3.1. Hoàn thiện Mô hình Vật lý MuJoCo & Hiệu chỉnh Động học 17-DOF cho RX238
* **Đồng bộ hóa phần cứng – mô phỏng (Single Source of Truth):**
  * Xây dựng firmware `features/firmware/Calib17/Calib17.ino` trên ESP32-S3 phát WiFi SoftAP (`OttoAI-Calib`), cho phép hiệu chỉnh trực quan từng servo trên trình duyệt và xuất trực tiếp ra file `features/configs/calib_17dof.json` (lưu `pulse_home`, `pulse_min`, `pulse_max`, `direction` cho 16 kênh PCA9685 `0x40` và kênh thứ 17 `neck_yaw` trên `ledc_gpio18`).
  * Chuẩn hóa thông số hình học và khối lượng thực tế từ bản vẽ CAD trong `models/rx238_geometry.json`: tổng chiều cao **0.364m – 0.410m**, tổng khối lượng **1.85 kg** (thân 1.10 kg, đùi 0.14 kg×2, cẳng chân 0.12 kg×2, bàn chân 0.12 kg×2, cánh tay 0.07 kg×2, cẳng tay 0.06 kg×2, hông 0.05 kg×2, đầu 0.08 kg), sử dụng 16 servo **MG995** (mô-men xoắn cực đại $1.08\text{ N}\cdot\text{m}$, $kp_{\text{leg}}=12.0$, $kp_{\text{arm}}=4.0$) và 1 servo **MG90** ở cổ ($0.14\text{ N}\cdot\text{m}$, $kp_{\text{neck}}=1.5$).
* **Trình biên dịch tự động MJCF (`features/firmware/tools/gen_mjcf.py`):**
  * Tự động đọc `calib_17dof.json` và `rx238_geometry.json`, tính toán chính xác tensor quán tính đường chéo (`diaginertia`) cho từng khối hình học (hộp chữ nhật `inertia_box`, hình trụ đầu cầu `inertia_capsule`, hình cầu `inertia_sphere`) và xuất ra file `models/rx238_humanoid.xml` (204 dòng XML chuẩn MuJoCo).
  * **Sửa lỗi hình học bàn tay & quỹ đạo vẫy tay (Commit `2a6578b`):** Hiệu chỉnh lại ma trận hướng của bàn tay trái/phải sao cho lòng bàn tay hướng vào trong thân ở tư thế Home (`palm_normal = [0, -1, 0]` cho tay trái và `[0, +1, 0]` cho tay phải), đồng thời tinh chỉnh quỹ đạo vẫy tay phải (`generate_wave`) luôn vươn ra ngoài vai, không va chạm với thân. Đã viết và vượt qua 100% các bài kiểm thử tự động trong `features/tests/test_rx238_hands.py` và `features/tests/test_rx238_wave.py`.
* **Lõi mô phỏng `Rx238Sim` (`features/simulation/rx238_sim.py`):**
  * Vòng lặp điều khiển chuẩn **50 Hz** (`timestep = 0.002s`, `frame_skip = 10`, $\Delta t = 0.02\text{s}$).
  * Ánh xạ song ánh hai chiều chính xác giữa góc khớp (radian) và xung điều khiển phần cứng PCA9685 (`rad_to_tick` và `tick_to_rad`) tương đối quanh `pulse_home`, với sai số khứ hồi (round-trip error) $\le 10^{-16}\text{ rad}$.
  * Tích hợp camera góc nhìn thứ nhất trên đầu robot (`head_cam`, trường nhìn `fovy = 65°`, độ phân giải `224×224 RGB`, xuất ảnh mảng `uint8` hoặc nén JPEG ~3.4 KB) và cảm biến **IMU MPU6050 3 chế độ** (`perfect`, `realistic` có nhiễu Gaussian + gyro bias, và `firmware` mô phỏng đúng thuật toán tích phân gyro của ESP32 để chẩn đoán hiện tượng trôi góc).

### 3.2. Tái hiện Mô hình NaVILA, Tinh chỉnh LoRA SFT và Triển khai Server Suy luận trên GPU A100
* **Tái hiện đầy đủ kiến trúc NaVILA (`NaVILA/` & `reports/p0_navila_rx238_mujoco_integration_report.md`):**
  * Triển khai thành công mô hình đa phương thức **NaVILA** (`a8cheng/navila-llama3-8b-8f`) trên hạ tầng Google Colab **NVIDIA A100-SXM4-40GB** (Python 3.10, PyTorch 2.3.0+cu121, FlashAttention-2 v2.5.8, DeepSpeed 0.14.5, Transformers 4.37.2, PEFT 0.9.0).
  * Cấu trúc mô hình gồm: **SigLIP Vision Tower** (`google/siglip-so400m-patch14-384`, chọn đặc trưng `cls_patch`), bộ chiếu **Multimodal Downsample Projector** (`mlp_downsample`, nén chiều từ `4608` xuống `4096`), và mô hình ngôn ngữ lớn **LLaMA-3-8B** xử lý chuỗi **8 khung hình liên tiếp** (7 frame lịch sử + 1 frame hiện tại).
* **Tùy biến mã nguồn NaVILA và Sinh tập dữ liệu huấn luyện từ MuJoCo (`make_p0_data.py`):**
  * Viết script `features/simulation/make_p0_data.py` điều khiển RX238 trong MuJoCo thực hiện chuyển động quét cổ (`neck_yaw` từ $-20^\circ$ đến $+20^\circ$), trích xuất chuỗi 8 frame FPV (`224×224`), đóng gói video `clip.mp4` và sinh tập dữ liệu `annotations.json` (50 mẫu lệnh – hành động tuân thủ tuyệt đối biểu thức chính quy Regex của `navila_trainer.py`).
  * Tích hợp dataset mixture mới mang tên `"rx238"` (`dataset_type="vlnce"`) vào `NaVILA/llava/data/datasets_mixture.py` tương thích hoàn toàn với `LazyVLNCEDataset` (kiểm chứng đầu vào qua `colab/p0_check_dataset.py`: tensor `input_ids` kích thước `(114,)`, tensor `image` kích thước `(8, 3, 384, 384)` kiểu `float32`).
  * Khắc phục triệt để lỗi cứng nhắc về cơ chế Attention trong mã nguồn gốc của NaVILA bằng cách bổ sung biến môi trường `NAVILA_ATTN_IMPL` (`flash_attention_2` / `sdpa` / `eager`) trong `NaVILA/llava/train/train.py` và `NaVILA/llava/model/language_model/builder.py`, đồng thời tạo cơ chế mock `flash_attn` an toàn cho `InternVisionTower`.
* **Kết quả thực nghiệm Suy luận (Smoke Inference) & Huấn luyện LoRA SFT trên A100:**
  * **Suy luận Zero-shot (`colab/p0_smoke_infer.py`):** Nạp trọng số `a8cheng/navila-llama3-8b-8f` trong **~53.0 giây**; suy luận trên 8 frame MuJoCo với câu lệnh *"Move forward 50 cm."* cho ra kết quả chính xác: `"The next action is move forward 50 cm."`, độ trễ **1.79 giây** (1790 ms), bộ nhớ VRAM tiêu thụ cực đại **17.43 GiB**.
  * **Huấn luyện LoRA SFT (`NaVILA/scripts/train/sft_lora_rx238.sh`):** Cấu hình LoRA ($r=64, \alpha=16, \text{dropout}=0.05$, bật `lora_llm=True` và `tune_mm_projector=True`, độ chính xác `bf16`, learning rate $2\times 10^{-4}$ cosine). Quá trình huấn luyện hội tụ mượt mà, hàm mất mát (**Training Loss**) giảm mạnh từ **1.1728** xuống **0.5136** (cuối epoch đạt ~0.2, trung bình `train_loss = 0.402`). Trọng số LoRA (`adapter_model.safetensors` + `non_lora_trainables.bin`) sau khi nạp gộp (merge) với mô hình gốc suy luận chính xác với độ trễ **1.82 giây**.

### 3.3. Xây dựng Kiến trúc Điều khiển Tương tác Thời gian thực (Cloud A100 Server $\leftrightarrow$ Local MuJoCo 3D Benchmark) & Huấn luyện PPO
* **Server Suy luận NaVILA (`colab/navila_server.py` & `colab/p0_navila_server.ipynb`):**
  * Đóng gói NaVILA thành dịch vụ REST API (FastAPI + Uvicorn) với 2 endpoint `/health` và `/act`, tiếp nhận 8 khung hình nén Base64 JPEG từ mô phỏng MuJoCo, tự động chèn khung hình đệm (black frame padding) nếu thiếu, chạy suy luận LLaMA-3-8B và xuất kết quả qua đường hầm TCP công khai **`bore.pub`** (vượt qua rào cản yêu cầu thẻ tín dụng của ngrok).
* **Môi trường Mô phỏng Tương tác & Tự động Đánh giá (`features/simulation/rx238_interactive_benchmark.py`):**
  * Thiết kế kiến trúc **Single-Threaded Simulation Loop (858 dòng code)** tách biệt hoàn toàn luồng nhập lệnh CLI (chạy trên daemon thread đẩy lệnh vào `queue.Queue`) và luồng vật lý + đồ họa MuJoCo 3D Viewer (chạy duy nhất trên Main Thread ở 50 Hz), **loại bỏ 100% lỗi xung đột bộ nhớ `mj_copyDataVisual: attempting to copy mjData while stack is in use`**.
  * Xây dựng bộ phân giải `VLAPromptParser`, bộ sinh quỹ đạo `RX238MotionGenerator` (hỗ trợ 8 nhóm hành vi: `move_forward`, `turn_left`, `turn_right`, `wave`, `bow`, `squat`, `home`, `stop`), bảng **Terminal Benchmark Dashboard** 3 phần (VLA Metrics, Telemetry 17 khớp kèm xung PWM, và Odometry/IMU/Stability) cùng chế độ **Auto Benchmark Suite** kiểm thử liên hoàn 7 tác vụ chuẩn.
* **Môi trường & Huấn luyện Đi bộ Học tăng cường (`rx238_walking_env.py` & `train_rx238_ppo.py`):**
  * Thiết kế môi trường `Rx238WalkingEnv` chuẩn Gymnasium với không gian quan sát **64 chiều** và không gian hành động **17 chiều** (độ lệch góc khớp $\Delta\theta$ quanh tư thế đứng chuẩn), tích hợp **Domain Randomization** và hàm thưởng **10 thành phần** bám vận tốc mục tiêu $[v_x, v_y, \omega_z]$.
  * Thực hiện huấn luyện thử nghiệm PPO (`MlpPolicy [256, 256]`) lưu tại `models/checkpoints_rx238/final_model.zip`, tốc độ đạt **115–117 FPS**, điểm thưởng trung bình (Mean Reward) tăng từ **629.81** (step 1,000) lên **645.08** (step 2,000), độ dài episode tăng từ **147.3** lên **152.3 steps**.

---

## 4. Các vấn đề đang gặp phải và khó khăn (Rào cản) — Tổng hợp từ quá trình Brainstorming

### 4.1. Những việc chưa hoàn thành hoặc chậm tiến độ so với kế hoạch
1. **Chưa tích hợp trực tiếp được pipeline Lượng tử hóa (QVLA) vào mô hình NaVILA:**
   * Mặc dù nhóm đã tải và khảo sát toàn bộ mã nguồn `QVLA` (`sensitivity_hessian_proxy.py`, `assign_gates_from_sensitivity.py`, `inject_fake_w.py`), việc chạy lượng tử hóa trực tiếp trên `NaVILA-LLaMA3-8B-8f` hiện đang tạm dừng ở bước thiết kế bộ chuyển đổi (Adapter) do sự khác biệt lớn về kiến trúc giữa OpenVLA và NaVILA.
2. **Chưa đạt được tần số suy luận thời gian thực (1–2 Hz cho VLA) trên phần cứng giới hạn:**
   * Mô hình NaVILA 8B hiện chỉ chạy được trên GPU Cloud A100 với độ trễ `~1.79s – 1.82s` (~0.55 Hz), cộng thêm độ trễ truyền 8 khung hình qua đường hầm `bore.pub` (~150–300 ms), chưa đạt ngưỡng mục tiêu `1 – 2 Hz` và hoàn toàn chưa thể nạp lên GPU cá nhân (GTX 1060 6GB VRAM).
3. **Chính sách đi bộ PPO trên `Rx238WalkingEnv` chưa thay thế hoàn toàn được bộ nội suy động học:**
   * Policy PPO 17-DOF mới dừng ở giai đoạn huấn luyện khởi tạo (`final_model.zip`) và bản 9.8M steps trước đó mới đi thẳng được trung bình `0.304m`. Khi thực hiện chuỗi lệnh phức tạp trong `rx238_interactive_benchmark.py`, hệ thống vẫn phải kết hợp cử động khớp với phép dịch chuyển vị trí gốc (`root_delta`) để tránh robot bị ngã khi chuyển trạng thái đột ngột.
4. **Tập dữ liệu huấn luyện/hiệu chuẩn từ mô phỏng RX238 còn nhỏ và chưa hoàn thiện Sim API / MCP Server:**
   * Bộ dữ liệu `data/p0_rx238` mới chỉ gồm **50 mẫu smoke-test** được trích xuất trong cảnh mặt phẳng trống, và công cụ tự động hóa thu thập dữ liệu / lấy kết quả huấn luyện qua giao thức chung (**Sim API / MCP Server** mà nhóm đã thiết kế trong `env_api.py` và `sim_api_server.py`) chưa được triển khai hoàn tất.
5. **Chưa chạy được bộ đánh giá chuẩn VLN-CE (R2R / RxR trên Habitat) của NaVILA:**
   * Do rào cản về cấu hình Git Submodule và dung lượng dữ liệu cảnh 3D Matterport3D/Habitat quá lớn trên Google Colab, nhóm mới đánh giá NaVILA trên tập dữ liệu trích xuất từ MuJoCo của RX238 chứ chưa tái lập được bảng điểm chuẩn VLN-CE (`SR`, `SPL`, `NE`, `OS`).

### 4.2. Phân tích nguyên nhân chi tiết (Từ quá trình nghiên cứu mã nguồn & Brainstorming)

* **Rào cản 1 — Bất tương thích kiến trúc cốt lõi giữa QVLA (OpenVLA-style) và NaVILA (LLaVA-style):**
  * *Khác biệt về cấu trúc đặt tên Module (Module Naming Mismatch):* Toàn bộ mã nguồn của `QVLA` được viết cứng (hardcoded) cho kiến trúc `Prismatic / OpenVLA`, chỉ quét các tầng có tiền tố `language_model.*` và `vision_backbone.*`, đồng thời loại trừ `projector.*`, `action_head` và `language_model.lm_head`. Trong khi đó, `NaVILA` sử dụng kiến trúc `LlavaLlamaForCausalLM` với ba nhánh `self.llm`, `self.vision_tower` (`SigLIP`) và `self.mm_projector` (`mlp_downsample`), dẫn đến việc script của QVLA không nhận diện được bất kỳ tầng nào của NaVILA nếu không viết lại bộ lọc module.
  * *Bất cập trong định nghĩa "Action Sensitivity" cho mô hình xuất văn bản:* Qua phân tích sâu tệp `sensitivity_hessian_proxy.py`, nhóm phát hiện mã nguồn công bố của QVLA thực chất chỉ tính xấp xỉ Hessian/OBS dựa trên hiệp phương sai đầu vào ($\mathbf{H} = \mathbf{X}\mathbf{X}^T$, dùng $\text{diag}(\mathbf{H}^{-1})$) để gán cổng bit $\{0, 2, 4, 8, 16\}$ chứ **không hề tính đạo hàm theo sai số hành động (not action-aware)** như mô tả lý thuyết. Hơn nữa, khác với OpenVLA xuất ra 7 token hành động liên tục qua `action_head`, NaVILA xuất ra một câu văn bản hoàn chỉnh (*"The next action is move forward 50 cm."*). Nhóm chưa thống nhất được giải pháp thuật toán tối ưu: nên tính độ nhạy (sensitivity) trên toàn bộ các token của câu trả lời, hay chỉ tính trọng số nhạy cảm tại đúng các vị trí token quyết định hướng và độ lớn (`forward, left, right, stop, 15, 25, 30, 45, 50, 75`)?
  * *Fake-Quantization không giúp giảm VRAM hay tăng tốc thực tế:* Script `inject_fake_w.py` của QVLA chỉ lượng tử hóa giả lập (làm tròn trọng số rồi lưu ngược lại dưới dạng `fp16`/`bf16`) để đo độ sụt giảm độ chính xác trên benchmark `LIBERO`, hoàn toàn **không giảm mức chiếm dụng 17.43 GiB VRAM và không giảm độ trễ 1.79s**. Để chạy thời gian thực trên phần cứng thấp, bắt buộc phải chuyển sang lượng tử hóa thực (`W4A16` / `W8A16` dùng kernel AWQ/bitsandbytes) hoặc chưng cất mô hình.

* **Rào cản 2 — Sự lệch pha giữa không gian hành động rời rạc của NaVILA và bộ điều khiển tầng thấp của RX238:**
  * *Khác biệt phần cứng cảm biến so với NaVILA gốc (`legged-loco`):* Trong bài báo NaVILA gốc, chính sách PPO tầng thấp (`rsl_rl` MLP `[512, 256, 128]` trên robot Unitree Go2/H1) dựa vào lịch sử trạng thái khớp có encoder chính xác và **bản đồ độ cao địa hình 2.5D từ cảm biến LiDAR Unitree L1**. Ngược lại, robot **RX238 17-DOF** sử dụng 17 động cơ servo RC (MG995/MG90) điều khiển vòng hở qua mạch PCA9685 (không có encoder đọc góc thực tế), không có LiDAR mà chỉ có duy nhất 1 camera đầu `head_cam` và 1 cảm biến IMU MPU6050.
  * *Bài toán Nội suy Hành động / Quỹ đạo (Action & Trajectory Interpolation):* NaVILA chỉ phát lệnh rời rạc theo từng bước lớn (tiến $25/50/75\text{ cm}$, rẽ $15^\circ/30^\circ/45^\circ$ — trong cấu hình VLN-CE là `FORWARD_STEP_SIZE = 0.25m`, `TURN_ANGLE = 15°`). Khi chuyển xuống vòng lặp 50 Hz của RX238, nếu thay đổi lệnh vận tốc $[v_x, v_y, \omega_z]$ đột ngột dạng hàm nấc (step function) mà không có bộ nội suy chuyển tiếp mượt mà (velocity ramping / spline trajectory interpolation), mô-men quán tính của phần thân trên ($1.10\text{ kg}$ trên tổng số $1.85\text{ kg}$) sẽ làm robot mất thăng bằng và ngã ngay lập tức.

* **Rào cản 3 — Thiếu hụt Dữ liệu Hiệu chuẩn (Domain Gap) và Rào cản Kỹ thuật Hạ tầng / Firmware:**
  * *Bài toán chọn nguồn dữ liệu Calibration / Fine-tuning (Domain Gap):* Nếu lấy khung hình từ tập **R2R / RxR (Habitat)** thì cảnh quan trong nhà rất phong phú và đúng với phân phối tiền huấn luyện của NaVILA, nhưng chiều cao đặt camera (tầm mắt người $\sim 1.5\text{m}$) khác biệt hoàn toàn với góc nhìn sát mặt đất của robot RX238 (cao chỉ $0.364\text{m}$). Ngược lại, nếu lấy khung hình render từ **MuJoCo của RX238** thì đúng góc nhìn camera thực tế ($z \approx 0.35\text{m}$, $\text{FOV}_y = 65^\circ$), nhưng môi trường MuJoCo hiện tại quá đơn điệu, chưa đủ đặc trưng thị giác để hiệu chuẩn ma trận Hessian hoặc huấn luyện điều hướng phức tạp.
  * *Xung đột kỹ thuật khi huấn luyện LoRA + DDP và Quản lý Submodule:* Trên Colab A100, khi bật đồng thời `gradient_checkpointing=True` với DDP để huấn luyện cả `mm_projector` và `lora_llm`, PyTorch 2.3.0 / PEFT 0.9.0 báo lỗi `RuntimeError: expected to mark a variable ready only once`. Ngoài ra, khi tách/gộp các nhánh Git (`Quantization-experiments` và `Fix/rx238_Geometry`), tệp `.gitmodules` bị mất ánh xạ tới `NaVILA` và `QVLA` (`fatal: no submodule mapping found`).
  * *Rào cản trên Firmware & Phần cứng thực tế:* Thuật toán đọc IMU trong `sensors.py` và firmware `Humanoid17` hiện mới chỉ tích phân vận tốc góc (gyro) ở 100 Hz mà bỏ qua gia tốc kế (accel), gây hiện tượng **trôi góc hướng (orientation drift)**; kênh số 9 trên PCA9685 bị lỗi phần cứng phải chuyển sang chân `GPIO9` (LEDC) với biên độ xung bị kẹp cứng ở `[200, 520]` ticks.

### 4.3. Các câu hỏi và nội dung cần xin ý kiến tư vấn / định hướng trực tiếp từ Giảng viên hướng dẫn
1. **Định hướng kiến trúc tích hợp Lượng tử hóa (QVLA) lên NaVILA:**
   * Vì mã nguồn QVLA gốc chỉ là *Fake Weight-Only Quantization* dựa trên Hessian đầu vào cho kiến trúc OpenVLA, Thầy định hướng nhóm nên:
     * *Phương án A (Đóng góp thuật toán):* Viết bộ chuyển đổi (Adapter) đưa QVLA sang cấu trúc `llm / vision_tower / mm_projector` của NaVILA, đồng thời thiết kế mới hàm **True Action-Token Sensitivity** (tính gradient/Fisher trực tiếp trên các logit của token hành động điều hướng `forward/left/right/25/50/75`) và giữ nguyên độ chính xác `fp16` cho tầng `lm_head`?
     * *Phương án B (Tối ưu thực thi hệ thống):* Áp dụng trực tiếp lượng tử hóa thực tế (`W4A16 / AWQ / bitsandbytes 4-bit`) cho NaVILA để giảm thực chất VRAM từ $17.43\text{ GiB}$ xuống $\sim 5.5\text{ GiB}$ (vừa với GPU tầm trung và tăng tốc suy luận lên $1 - 2\text{ Hz}$), kết hợp chưng cất chính sách tầng thấp xuống ESP32-S3?
2. **Định hướng giải quyết bài toán Nội suy Quỹ đạo (Action/Trajectory Interpolation) ở Tầng giữa:**
   * Để nối khoảng cách giữa lệnh rời rạc của NaVILA ($\sim 0.5\text{ Hz}$, bước nhảy $25\text{ cm}$ hoặc $15^\circ$) và vòng lặp điều khiển khớp $50\text{ Hz}$ của RX238, nhóm dự kiến xây dựng một tầng **Trajectory Interpolator** (nội suy đường cong vận tốc hình thang hoặc spline $\mathbf{c}(t) = [v_x(t), v_y(t), \omega_z(t)]$ kết hợp hàng đợi hành động `queue_actions`) trước khi đưa vào mạng PPO. Thầy đánh giá hướng thiết kế tầng trung gian này đã hợp lý chưa?
3. **Định hướng về Nguồn dữ liệu Hiệu chuẩn (Calibration) & Đánh giá Benchmark:**
   * Trong điều kiện tài nguyên tính toán hiện tại (Google Colab Pro A100), nhóm nên chọn kịch bản đánh giá nào làm trọng tâm:
     * *Kịch bản 1:* Xây dựng thêm các phòng và vật cản 3D ngay trong môi trường **MuJoCo của RX238** để vừa thu thập dữ liệu hiệu chuẩn đúng góc nhìn camera thấp ($0.364\text{m}$), vừa đánh giá khép kín cả Tầng 1 (NaVILA) lẫn Tầng 2 (PPO 17-DOF)?
     * *Kịch bản 2:* Tải thêm tập dữ liệu chuẩn **VLN-CE (R2R / RxR)** để đánh giá riêng độ chính xác điều hướng của NaVILA (`SR`, `SPL`, `NE`) sau khi lượng tử hóa/tinh chỉnh, song song với bài kiểm thử chuyển động trên RX238?
4. **Mức độ ưu tiên giữa Huấn luyện PPO tự cân bằng thuần túy và Điều khiển lai (Hybrid Kinematics + PPO):**
   * Việc huấn luyện PPO cho robot 2 chân 17-DOF không có LiDAR đi bộ quãng đường dài $>1\text{m}$ đòi hỏi thời gian huấn luyện lớn (10M–20M steps). Thầy cho phép nhóm sử dụng phương pháp **Hybrid Residual Control** (dùng quỹ đạo động học chuẩn làm nền `nominal_posture` và dùng mạng PPO học phần hiệu chỉnh cân bằng $\Delta\theta$ dựa trên phản hồi IMU) để đảm bảo robot vừa đi vững vừa dễ chuyển giao xuống phần cứng thật không?
5. **Về việc xây dựng Sim API / MCP Server phục vụ huấn luyện tự động:**
   * Nhóm có nên dành thời gian hoàn thiện lớp `sim_api_server.py` (HTTP/MCP wrapper bọc quanh `Rx238Sim`) để phục vụ thu thập dữ liệu tự động, hay nên tập trung toàn bộ thời gian còn lại vào việc nâng cao chất lượng mô hình NaVILA + PPO?

---

## 5. Kế hoạch công việc tiếp theo (Plan)

### 5.1. Phân công nhiệm vụ và tiến độ dự kiến

Bảng dưới đây trình bày các hạng mục công việc, phân công trách nhiệm cho từng thành viên và thời hạn hoàn thành dự kiến trong giai đoạn tiếp theo:

| STT | Nội dung công việc | Phụ trách | Thời hạn |
| :-: | :--- | :---: | :---: |
| **1** | Huấn luyện PPO Goal-Conditioned; cải thiện khả năng đi bộ, giữ thăng bằng, bám vận tốc và tích hợp chính sách vào môi trường MuJoCo. | Kiên | Tuần 9–10 |
| **2** | Mở rộng cảnh mô phỏng, xây dựng tập dữ liệu điều hướng và tiếp tục tinh chỉnh LoRA NaVILA. | Bảo, Kiên | Tuần 9–10 |
| **3** | Xây dựng module microphone và Speech-to-Text, tích hợp tiếp nhận lệnh bằng giọng nói vào hệ thống điều khiển. | Bảo | Tuần 10 |
| **4** | Hoàn thiện giao tiếp ESP32-S3, cải tiến xử lý IMU, hiệu chỉnh servo và kiểm thử các hành động cơ bản trên robot RX238 thực tế. | Lộc | Tuần 10–11 |
| **5** | Tích hợp hệ thống NaVILA–PPO, thực hiện các kịch bản điều hướng và đánh giá kết quả trong MuJoCo. | Kiên, Bảo | Tuần 11 |
| **6** | Thử nghiệm điều khiển robot thực bằng văn bản và giọng nói, đối chiếu kết quả giữa mô phỏng và phần cứng. | Cả nhóm | Tuần 11–12 |
| **7** | Nghiên cứu khả năng chưng cất chính sách PPO và lượng tử hóa mô hình hướng tới ESP32-S3 nếu điều kiện cho phép. | Kiên, Lộc | Tuần 11–12 |
| **8** | Tổng hợp kết quả thực nghiệm, hoàn thiện báo cáo, mã nguồn, video minh họa và slide bảo vệ. | Cả nhóm | Tuần 12 |

### 5.2. Kết quả dự kiến

Sau khi hoàn thành các công việc trên, nhóm dự kiến đạt được các kết quả sau:
- Hoàn thiện chính sách PPO có khả năng điều khiển robot RX238 di chuyển ổn định trong MuJoCo dựa trên động lực học tiếp xúc, hướng tới quãng đường di chuyển lớn hơn 1 m.
- Xây dựng tập dữ liệu điều hướng mở rộng và mô hình NaVILA được tinh chỉnh, phục vụ các nhiệm vụ nhận biết mục tiêu và lựa chọn hành động trong môi trường mô phỏng có vật cản.
- Hoàn thiện hệ thống điều khiển phân cấp kết hợp NaVILA và chính sách PPO, cho phép chuyển đổi các quyết định điều hướng từ mô hình VLA thành chuyển động khớp của robot RX238.
- Xây dựng module điều khiển bằng giọng nói, hỗ trợ tiếp nhận câu lệnh từ microphone thông qua Speech-to-Text và tích hợp với hệ thống suy luận NaVILA.
- Bước đầu triển khai hệ thống điều khiển trên robot RX238 thực tế thông qua ESP32-S3, kiểm thử các hành động cơ bản và đánh giá khả năng đồng bộ giữa robot thật và mô hình mô phỏng MuJoCo.
- Xây dựng bộ kết quả đánh giá định lượng về độ chính xác điều hướng, thời gian suy luận, sai số bám vận tốc, độ ổn định chuyển động và hiệu quả tương tác bằng giọng nói.
- Hoàn thiện báo cáo đồ án, mã nguồn và các tài liệu minh chứng, phục vụ quá trình đánh giá và bảo vệ.

---
---

# PHẦN II: NỘI DUNG BÁO CÁO CHI TIẾT THEO CẤU TRÚC CHƯƠNG (TẬP TRUNG VÀO RX238 & MÔ HÌNH NAVILA)

> [!IMPORTANT]
> Phần dưới đây được biên soạn chi tiết theo đúng cấu trúc 8 phần của cuốn báo cáo đồ án (**Abstract** $\rightarrow$ **Chapter 1** đến **Chapter 5** $\rightarrow$ **References & Appendices**), tập trung phân tích sâu toàn bộ kiến trúc, thuật toán, cấu trúc dữ liệu, mã nguồn và kết quả thực nghiệm của hệ thống **Robot Humanoid RX238 17-DOF tích hợp mô hình NaVILA** đã được nhóm tái hiện và triển khai.

---

## ABSTRACT (Tóm tắt)

Điều khiển robot hình người (Humanoid Robot) thực hiện các tác vụ điều hướng và tương tác theo mệnh lệnh ngôn ngữ tự nhiên từ thị giác góc nhìn thứ nhất (Egocentric Vision-and-Language Navigation - VLN) là một bài toán đầy thách thức do khoảng cách lớn giữa tầng suy luận ngữ nghĩa cấp cao và tầng điều khiển động lực học đa bậc tự do cấp thấp. Trong báo cáo này, chúng tôi trình bày quá trình nghiên cứu, tái hiện và tích hợp mô hình Thị giác - Ngôn ngữ - Hành động **NaVILA** (`LLaMA-3-8B` kết hợp bộ mã hóa thị giác `SigLIP-SO400M-Patch14-384`) để điều khiển robot hình người **RX238 17 bậc tự do (17-DOF)** trong môi trường mô phỏng vật lý **MuJoCo** hướng tới chuyển giao sang phần cứng thực tế dùng vi điều khiển **ESP32-S3**.

Chúng tôi đề xuất kiến trúc điều khiển phân cấp hai tầng (Two-Level Hierarchical Control Architecture):
1. **Ở tầng cao**, mô hình NaVILA tiếp nhận chuỗi **8 khung hình lịch sử và hiện tại** ($224 \times 224$ RGB) từ camera gắn trên đầu robot (`head_cam`) cùng câu lệnh văn bản để sinh ra các quyết định hành động điều hướng định lượng tuân thủ cú pháp chuẩn. Chúng tôi đã xây dựng pipeline trích xuất dữ liệu từ MuJoCo, đăng ký tập dữ liệu `rx238` vào kiến trúc `LazyVLNCEDataset` và thực hiện tinh chỉnh **LoRA SFT** ($r=64, \alpha=16$) trên GPU NVIDIA A100-SXM4-40GB, giúp hàm mất mát hội tụ nhanh từ $1.1728$ xuống $0.5136$ với độ trễ suy luận trung bình **1.79 – 1.82 giây**.
2. **Ở tầng thấp**, các quyết định ngôn ngữ từ NaVILA được phân giải qua bộ `VLAPromptParser` và chuyển tới bộ điều khiển vận động **50 Hz** gồm bộ sinh quỹ đạo động học 17 khớp (`RX238MotionGenerator`) và chính sách Học tăng cường **Goal-Conditioned PPO** trên môi trường `Rx238WalkingEnv` (không gian quan sát 64 chiều, không gian hành động 17 chiều, hàm thưởng 10 thành phần). Toàn bộ hệ thống được kết nối thời gian thực từ máy chủ GPU A100 về môi trường tương tác 3D MuJoCo tại máy trạm thông qua giao thức FastAPI và đường hầm TCP `bore.pub`, đạt tỷ lệ hoàn thành **100% trên chuỗi 7 tác vụ kiểm thử chuẩn (Automated Benchmark Suite)** với sai số bám quỹ đạo khớp rất nhỏ ($\text{RMSE} < 0.05\text{ rad}$) và đảm bảo tính tương thích hoàn toàn với xung điều khiển phần cứng PCA9685.

---

## CHAPTER 1. INTRODUCTION (Giới thiệu)

### 1.1. Bối cảnh nghiên cứu (Background & Context)
Sự bùng nổ của các Mô hình Ngôn ngữ Lớn (LLMs) và Mô hình Thị giác - Ngôn ngữ (VLMs) đã mở ra kỷ nguyên mới cho lĩnh vực Trí tuệ Nhân thân (Embodied AI), đặc biệt là các mô hình **Vision-Language-Action (VLA)** như RT-2, OpenVLA và NaVILA. Thay vì thiết kế thủ công từng khối nhận diện vật thể, lập bản đồ (SLAM) và hoạch định đường đi riêng rẽ, các mô hình VLA cho phép robot trực tiếp chuyển đổi hình ảnh quan sát từ camera và câu lệnh ngôn ngữ tự nhiên của con người thành hành động điều khiển.

Tuy nhiên, phần lớn các nghiên cứu VLA hiện nay (như OpenVLA) chỉ tập trung vào tay máy công nghiệp cố định (Robotic Manipulation trên cánh tay 6-DOF/7-DOF) hoặc robot di động dùng bánh xe (Wheeled Robots). Khi áp dụng lên **Robot Hình người hai chân (Bipedal Humanoid Robot)** như nền tảng **RX238 17-DOF**, bài toán trở nên phức tạp hơn gấp nhiều lần:
* Robot hình người có động lực học phi tuyến cao, diện tích đa giác chân đế (support polygon) nhỏ, luôn có nguy cơ mất thăng bằng và ngã nếu xuất trực tiếp các góc khớp thô từ một mô hình ngôn ngữ lớn có tần số suy luận thấp ($0.5\text{ Hz} - 2\text{ Hz}$).
* Camera gắn trên đầu robot hình người (`head_cam`) liên tục rung lắc theo nhịp bước chân và góc quay cổ, đòi hỏi mô hình VLA phải có khả năng hiểu ngữ cảnh chuỗi thời gian đa khung hình (Multi-frame Video Context) thay vì chỉ nhìn một ảnh tĩnh đơn lẻ.

### 1.2. Vấn đề nghiên cứu & Động lực (Problem Statement & Motivation)
Để giải quyết mâu thuẫn giữa **khả năng suy luận ngữ nghĩa/thị giác sâu nhưng độ trễ cao của VLM (hàng giây)** và **yêu cầu điều khiển cân bằng/ổn định khớp thời gian thực ở tần số cao của robot hình người (50 Hz – 100 Hz)**, mô hình **NaVILA** (*Legged Robot Vision-Language-Action Model for Navigation*) đã giới thiệu cách tiếp cận phân cấp: sử dụng VLM xử lý chuỗi 8 khung hình lịch sử để phát lệnh điều hướng cấp trung gian bằng ngôn ngữ tự nhiên định lượng (ví dụ: *"The next action is move forward 50 cm."*), sau đó giao cho bộ điều khiển vận động tầng thấp thực thi.

Động lực của đồ án là **tái hiện hoàn chỉnh mô hình NaVILA**, thích nghi hóa (adapt & fine-tune) nó cho nền tảng phần cứng và mô phỏng **Robot Humanoid RX238 17-DOF** do nhóm tự phát triển (dựa trên vi điều khiển ESP32-S3, 2 mạch PCA9685 và 17 động cơ servo MG995/MG90), từ đó tạo ra một hệ thống khép kín cho phép điều khiển robot hình người bằng ngôn ngữ tự nhiên và thị giác góc nhìn thứ nhất.

### 1.3. Mục tiêu và Phạm vi nghiên cứu (Objectives & Scope)
* **Mục tiêu 1 (Mô hình hóa & Đồng bộ Phần cứng - Mô phỏng):** Xây dựng bản sao số (Digital Twin) chính xác của robot RX238 17-DOF trong MuJoCo (`rx238_humanoid.xml`), đồng bộ hóa từ dữ liệu hiệu chỉnh xung PWM thực tế (`calib_17dof.json`) và bản vẽ hình học CAD (`rx238_geometry.json`).
* **Mục tiêu 2 (Tái hiện & Tinh chỉnh NaVILA):** Triển khai kiến trúc NaVILA (`LLaMA-3-8B` + `SigLIP-SO400M`), xây dựng tập dữ liệu đa khung hình trích xuất từ camera đầu của RX238 trong MuJoCo, và thực hiện huấn luyện tinh chỉnh tham số hiệu quả (**LoRA SFT**) trên GPU A100.
* **Mục tiêu 3 (Tích hợp Hệ thống Phân cấp 2 Tầng & Đánh giá):** Thiết kế kiến trúc Client-Server kết nối mô hình NaVILA trên Cloud GPU A100 với vòng lặp điều khiển 50 Hz (Kinematics + PPO Walking Policy) tại máy trạm MuJoCo, kèm theo hệ thống đo lường Benchmark thời gian thực.
* **Phạm vi báo cáo hiện tại:** Tập trung toàn bộ vào nền tảng robot RX238 17-DOF, môi trường mô phỏng MuJoCo, quá trình tái hiện/tinh chỉnh mô hình NaVILA và huấn luyện chính sách đi bộ PPO (chưa bao gồm các thử nghiệm mở rộng trên tập dữ liệu LCVN giai đoạn sau).

---

## CHAPTER 2. BACKGROUND & RELATED WORK (Cơ sở lý thuyết & Nghiên cứu liên quan)

### 2.1. Từ OpenVLA đến NaVILA: Sự tiến hóa của Mô hình VLA cho Robot Di chuyển bằng Chân
* **OpenVLA (Kim et al., 2024):** Kết hợp bộ mã hóa thị giác kép (DINOv2 + SigLIP) với mô hình ngôn ngữ LLaMA-2-7B để ánh xạ trực tiếp từ 1 ảnh RGB + câu lệnh sang 7 token hành động rời rạc ($\Delta x, \Delta y, \Delta z, \Delta\text{roll}, \Delta\text{pitch}, \Delta\text{yaw}, \text{gripper}$). Mặc dù rất hiệu quả cho cánh tay robot, OpenVLA gặp hạn chế lớn khi áp dụng cho robot hình người 17-DOF vì: (1) chỉ nhận 1 khung hình đơn lẻ nên thiếu thông tin lịch sử chuyển động (temporal memory), và (2) việc rời rạc hóa trực tiếp 17 góc khớp ở tần số thấp gây giật cục và làm ngã robot.
* **NaVILA (Cheng et al., 2024):** Giải quyết triệt để vấn đề trên bằng cách tách biệt không gian suy luận của VLM và không gian điều khiển cơ học:
  1. **Đầu vào đa khung hình (Multi-frame Visual Context):** Thay vì 1 ảnh, NaVILA nhận một chuỗi **8 khung hình RGB** gồm 7 khung hình quan sát trong quá khứ và 1 khung hình hiện tại, giúp mô hình nhận biết được tiến trình di chuyển và góc quay vừa thực hiện.
  2. **Không gian hành động ở mức ngôn ngữ định lượng (Language-Space Mid-Level Actions):** Đầu ra của LLaMA-3-8B trong NaVILA là các câu lệnh điều hướng chuẩn hóa về khoảng cách ($25, 50, 75\text{ cm}$) và góc quay ($15^\circ, 30^\circ, 45^\circ$), vừa tận dụng tối đa khả năng suy luận không gian của LLM vừa dễ dàng kết nối với bất kỳ bộ điều khiển vận động tầng thấp nào (PPO hoặc Kinematics).

### 2.2. Động học & Động lực học Robot Humanoid 17-DOF trong MuJoCo
Hệ phương trình động lực học của robot hình người RX238 trong môi trường vật lý MuJoCo (Multi-Joint dynamics with Contact) được biểu diễn trong tọa độ suy rộng $\mathbf{q} \in \mathbb{R}^{n_q}$ ($n_q = 7 + 17 = 24$, gồm 3 vị trí gốc $[x, y, z]$, 4 quaternion hướng thân $[q_w, q_x, q_y, q_z]$ và 17 góc khớp $\boldsymbol{\theta} \in \mathbb{R}^{17}$) và vận tốc suy rộng $\mathbf{v} \in \mathbb{R}^{n_v}$ ($n_v = 6 + 17 = 23$):

$$\mathbf{M}(\mathbf{q})\dot{\mathbf{v}} + \mathbf{c}(\mathbf{q}, \mathbf{v}) = \boldsymbol{\tau}_{\text{act}} + \mathbf{J}_c^T(\mathbf{q})\mathbf{f}_c$$

Trong đó $\mathbf{M}(\mathbf{q})$ là ma trận khối lượng - quán tính, $\mathbf{c}(\mathbf{q}, \mathbf{v})$ là vector lực Coriolis, ly tâm và trọng trường, $\mathbf{J}_c^T \mathbf{f}_c$ là lực phản hồi tiếp xúc từ mặt sàn lên hai đế bàn chân (`sole_left_geom`, `sole_right_geom`), và $\boldsymbol{\tau}_{\text{act}}$ là mô-men xoắn sinh ra bởi 17 cơ cấu chấp hành servo vị trí (Position Actuators):

$$\tau_i = k_{p, i} \cdot (\theta_{\text{target}, i} - \theta_i) - k_{d, i} \cdot \dot{\theta}_i, \quad \text{với } |\tau_i| \le \tau_{\max, i}$$

### 2.3. Tinh chỉnh tham số hiệu quả LoRA (Low-Rank Adaptation) và Học tăng cường PPO
* **LoRA (Hu et al., 2021):** Để tinh chỉnh mô hình NaVILA 8 tỷ tham số trên dữ liệu của robot RX238 mà không làm hỏng tri thức tiền huấn luyện và vừa vặn trên 1 GPU A100 40GB, ma trận trọng số $\mathbf{W}_0 \in \mathbb{R}^{d \times k}$ của các tầng chú ý (Attention projections) trong LLaMA-3-8B được đóng băng, chỉ huấn luyện hai ma trận hạng thấp $\mathbf{B} \in \mathbb{R}^{d \times r}$ và $\mathbf{A} \in \mathbb{R}^{r \times k}$ với hạng $r = 64 \ll \min(d, k)$:
  $$\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \frac{\alpha}{r} \mathbf{B}\mathbf{A}\mathbf{x}$$
* **Proximal Policy Optimization (PPO - Schulman et al., 2017):** Được sử dụng ở Tầng 2 để huấn luyện mạng chính sách $\pi_\phi(\mathbf{a}_t | \mathbf{s}_t)$ điều khiển 17 khớp bám theo vận tốc mục tiêu $\mathbf{c} = [v_x, v_y, \omega_z]$ thông qua hàm mục tiêu cắt ngưỡng (Clipped Surrogate Objective):
  $$\mathcal{L}^{\text{CLIP}}(\phi) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\phi)\hat{A}_t, \, \text{clip}(r_t(\phi), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right]$$

---

## CHAPTER 3. PROPOSED METHODOLOGY (Phương pháp đề xuất & Kiến trúc hệ thống)

### 3.1. Kiến trúc tổng thể Hệ thống Điều khiển Phân cấp RX238 – NaVILA

Hệ thống được thiết kế theo mô hình phân cấp 2 tầng kết hợp kiến trúc tính toán phân tán **Cloud GPU Server (Colab A100) $\leftrightarrow$ Local Simulation & Edge Hardware (PC MuJoCo / ESP32-S3)**:

```mermaid
flowchart TD
    subgraph T1["TẦNG 1: HOẠCH ĐỊNH THỊ GIÁC - NGÔN NGỮ (NaVILA SERVER TRÊN GPU A100)"]
        IMG["Bộ đệm 8 Khung hình FPV<br/>(head_cam 224x224 RGB: 7 lịch sử + 1 hiện tại)"] --> SIGLIP["Vision Encoder<br/>SigLIP-SO400M-Patch14-384 (cls_patch)"]
        SIGLIP --> PROJ["Multimodal Projector<br/>mlp_downsample (4608 -> 4096)"]
        CMD_IN["Câu lệnh Ngôn ngữ Tự nhiên<br/>(VD: 'Move forward 50 cm')"] --> PROMPT["Bộ tạo Prompt chuẩn LLaMA-3<br/>(8 token <image> + Task Instruction)"]
        PROJ --> LLM["Mô hình Ngôn ngữ Lớn<br/>LLaMA-3-8B + LoRA Adapter (r=64, alpha=16)"]
        PROMPT --> LLM
        LLM --> ACT_TXT["Đầu ra Ngôn ngữ Hành động Chuẩn hóa<br/>'The next action is move forward 50 cm.'"]
    end

    subgraph TUNNEL["GIAO TIẾP MẠNG (HTTP REST API / BORE TCP TUNNEL)"]
        ACT_TXT <-->|"POST /act (JSON Base64 Images -> Action Text)"| BORE["Đường hầm TCP bore.pub:XXXXX"]
    end

    subgraph T2["TẦNG 2: ĐIỀU KHIỂN VẬN ĐỘNG 17-DOF 50 HZ (MÁY TRẠM LOCAL MUJOCO & ESP32-S3)"]
        BORE --> PARSER["Bộ Phân giải Lệnh VLAPromptParser<br/>(Regex Matching & Trích xuất tham số)"]
        PARSER -->|"Chế độ 1: RL Policy"| PPO["Chính sách Đi bộ PPO (Rx238WalkingEnv)<br/>Obs: 64 chiều -> Action: 17 góc Δθ @ 50Hz"]
        PARSER -->|"Chế độ 2: Kinematics"| KIN["Bộ sinh Quỹ đạo Động học (RX238MotionGenerator)<br/>Walk / Turn / Wave / Bow / Squat / Home @ 50Hz"]
        PPO --> SIM["Lõi Mô phỏng Vật lý MuJoCo (Rx238Sim)<br/>17 Actuators + IMU 3 chế độ + head_cam"]
        KIN --> SIM
        SIM -->|"Trích xuất ảnh FPV 224x224"| IMG
        SIM <-->|"Ánh xạ song ánh rad_to_tick() / WebSocket"| HW["Phần cứng ESP32-S3 + 2x PCA9685<br/>16x MG995 + 1x MG90 + MPU6050"]
    end
```

---

### 3.2. Phân tích Chi tiết Kiến trúc Mô hình NaVILA được Tái hiện

Trong dự án, mô hình NaVILA (`a8cheng/navila-llama3-8b-8f`) được tái hiện từ mã nguồn `NaVILA/llava/` với 4 thành phần cốt lõi:

#### 3.2.1. Vision Encoder (`SigLIP-SO400M-Patch14-384`)
* Mỗi khung hình RGB đầu vào từ camera đầu robot có kích thước gốc $224 \times 224 \times 3$ được `SiglipImageProcessor` tiền xử lý (resize và chuẩn hóa về kích thước $384 \times 384 \times 3$, kiểu `float16`/`float32`).
* Với kích thước patch là $14 \times 14$, mỗi ảnh $384 \times 384$ tạo ra $(384 / 14)^2 = 27 \times 27 = 729$ visual tokens.
* Với chuỗi $N = 8$ khung hình (`num_video_frames = 8`), tensor ảnh đầu vào đưa vào Vision Tower có kích thước `(8, 3, 384, 384)`. Vision Tower trích xuất đặc trưng ở tầng áp chót với chế độ `mm_vision_select_feature = "cls_patch"`.

#### 3.2.2. Multimodal Projector (`mlp_downsample`)
* Nếu giữ nguyên toàn bộ token của 8 khung hình, chuỗi token thị giác sẽ rất dài và gây tốn bộ nhớ khi tính toán Self-Attention trong LLM. Do đó, NaVILA sử dụng kiến trúc **`mlp_downsample`** (`mm_projector_type: mlp_downsample`): gộp nhóm các patch lân cận theo không gian $2 \times 2$ (tăng chiều kênh lên $1152 \times 4 = 4608$) và chiếu qua mạng MLP hai tầng kèm hàm kích hoạt GELU để ánh xạ từ chiều `4608` về đúng chiều ẩn `4096` của LLaMA-3-8B.
* Nhờ cơ chế downsample này, mỗi khung hình chỉ còn khoảng $196$ visual tokens (tổng cộng 8 khung hình là ~1,568 tokens), giúp giảm 75% chi phí tính toán trên LLM mà vẫn bảo toàn cấu trúc không gian của cảnh.

#### 3.2.3. Cấu trúc Prompt Đa khung hình và LLM Backbone (`LLaMA-3-8B`)
* Trong cả quá trình huấn luyện (`LazyVLNCEDataset` tại [`NaVILA/llava/data/dataset.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/NaVILA/llava/data/dataset.py)) và suy luận ([`colab/navila_server.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/navila_server.py)), câu truy vấn đầu vào luôn được cấu trúc nghiêm ngặt gồm **7 thẻ `<image>\n` đại diện cho 7 khung hình lịch sử** và **1 thẻ `<image>\n` cho khung hình hiện tại**:
  ```text
  Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations <image>
  <image>
  <image>
  <image>
  <image>
  <image>
  <image>
  , and current observation <image>
  . Your assigned task is: "{instruction}" Analyze this series of images to decide your next action, which could be turning left or right by a specific degree, moving forward a certain distance, or stop if the task is completed.
  ```
* Chuỗi văn bản trên được đặt vào mẫu hội thoại `conv_templates["llama_3"]`. Hàm `tokenizer_image_token` thay thế mỗi vị trí `<image>` bằng chỉ số đặc biệt `IMAGE_TOKEN_INDEX = -200`. Khi đi vào hàm `prepare_inputs_labels_for_multimodal` của `LlavaLlamaForCausalLM`, các vị trí `-200` này được thay thế trực tiếp bằng các vector nhúng thị giác (visual embeddings) đầu ra của `mlp_downsample`.

#### 3.2.4. Không gian Hành động Đầu ra & Bộ Phân giải Regex (Action Parser)
* Mô hình sinh văn bản theo cơ chế giải mã tham lam tất định (`do_sample=False`, `temperature=0.0`, `max_new_tokens=64`) và dừng ngay khi gặp chuỗi kết thúc của LLaMA-3 (`<|eot_id|>`).
* Đầu ra của NaVILA tuân thủ các mẫu câu chuẩn hóa:
  * Tiến thẳng: `"The next action is move forward {25|50|75} cm."`
  * Rẽ trái: `"The next action is turn left {15|30|45} degree."`
  * Rẽ phải: `"The next action is turn right {15|30|45} degree."`
  * Dừng lại: `"The next action is stop."`
* Tại phía robot (`VLAPromptParser.parse_command` trong [`features/simulation/rx238_interactive_benchmark.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/rx238_interactive_benchmark.py#L268-L349)), bộ phân giải sử dụng biểu thức chính quy (Regex) để bóc tách loại hành động (`action_type`) và giá trị định lượng (`param` tính bằng mét hoặc độ), đồng thời mở rộng hỗ trợ cả các lệnh cử chỉ đặc thù của humanoid (`wave`, `bow`, `squat`, `home`) và đa ngôn ngữ (tiếng Anh / tiếng Việt).

---

### 3.3. Thiết kế Mô hình Vật lý Robot Humanoid RX238 17-DOF & Ánh xạ Phần cứng

#### 3.3.1. Bảng Phân bổ 17 Bậc Tự do (17-DOF Joint Mapping & Calibration)
Toàn bộ 17 khớp của RX238 được định nghĩa thống nhất trong [`features/configs/calib_17dof.json`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/configs/calib_17dof.json) và [`models/rx238_geometry.json`](file:///media/kien/Data/Research/robot-graduated-openVLA/models/rx238_geometry.json):

| Index | Tên khớp (`joint_name`) | Mô tả cơ học (Tiếng Việt) | Driver / Kênh | Trục xoay MuJoCo | Giới hạn cơ khí (`deg`) | Xung Home (`tick`) | Dải xung (`min` – `max`) | Hệ số $k_p$ ($\text{N}\cdot\text{m/rad}$) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `ankle_roll_left` | Cổ chân dưới (trái) | PCA9685 Ch.0 | $(1, 0, 0)$ Roll | $[-20^\circ, +20^\circ]$ | 385 | $350 - 430$ | 12.0 |
| **1** | `ankle_roll_right` | Cổ chân dưới (phải) | PCA9685 Ch.1 | $(1, 0, 0)$ Roll | $[-20^\circ, +20^\circ]$ | 475 | $380 - 500$ | 12.0 |
| **2** | `ankle_pitch_left` | Cổ chân trên (trái) | PCA9685 Ch.2 | $(0, 1, 0)$ Pitch | $[-30^\circ, +30^\circ]$ | 335 | $155 - 515$ | 12.0 |
| **3** | `ankle_pitch_right` | Cổ chân trên (phải) | PCA9685 Ch.3 | $(0, 1, 0)$ Pitch | $[-30^\circ, +30^\circ]$ | 405 | $170 - 520$ | 12.0 |
| **4** | `knee_pitch_left` | Đầu gối dưới (trái) | PCA9685 Ch.4 | $(0, 1, 0)$ Pitch | $[-5^\circ, +100^\circ]$ | 275 | $115 - 515$ | 12.0 |
| **5** | `knee_pitch_right` | Đầu gối dưới (phải) | PCA9685 Ch.5 | $(0, 1, 0)$ Pitch | $[-5^\circ, +100^\circ]$ | 485 | $115 - 515$ | 12.0 |
| **6** | `hip_pitch_left` | Đầu gối trên / Đùi (trái) | PCA9685 Ch.6 | $(0, -1, 0)$ Pitch | $[-40^\circ, +70^\circ]$ | 465 | $205 - 515$ | 12.0 |
| **7** | `hip_pitch_right` | Đầu gối trên / Đùi (phải) | PCA9685 Ch.7 | $(0, -1, 0)$ Pitch | $[-40^\circ, +70^\circ]$ | 285 | $145 - 515$ | 12.0 |
| **8** | `shoulder_pitch_left` | Bắp tay / Vai (trái) | PCA9685 Ch.8 | $(0, 1, 0)$ Pitch | $[-90^\circ, +90^\circ]$ | 375 | $105 - 515$ | 4.0 |
| **9** | `shoulder_pitch_right` | Bắp tay / Vai (phải) | PCA9685 Ch.9* | $(0, 1, 0)$ Pitch | $[-90^\circ, +90^\circ]$ | 460 | $150 - 600$ | 4.0 |
| **10** | `elbow_yaw_left` | Cánh tay (trái) | PCA9685 Ch.10 | $(1, 0, 0)$ Roll/Yaw | $[-90^\circ, +90^\circ]$ | 195 | $125 - 515$ | 4.0 |
| **11** | `elbow_yaw_right` | Cánh tay (phải) | PCA9685 Ch.11 | $(1, 0, 0)$ Roll/Yaw | $[-90^\circ, +90^\circ]$ | 455 | $150 - 505$ | 4.0 |
| **12** | `forearm_yaw_left` | Cổ tay / Cẳng tay (trái) | PCA9685 Ch.12 | $(1, 0, 0)$ Roll/Yaw | $[-90^\circ, +90^\circ]$ | 365 | $110 - 515$ | 4.0 |
| **13** | `forearm_yaw_right` | Cổ tay / Cẳng tay (phải) | PCA9685 Ch.13 | $(1, 0, 0)$ Roll/Yaw | $[-90^\circ, +90^\circ]$ | 285 | $110 - 515$ | 4.0 |
| **14** | `hip_yaw_left` | Hông xoay (trái) | PCA9685 Ch.14 | $(0, 0, 1)$ Yaw | $[-45^\circ, +45^\circ]$ | 475 | $220 - 510$ | 12.0 |
| **15** | `hip_yaw_right` | Hông xoay (phải) | PCA9685 Ch.15 | $(0, 0, 1)$ Yaw | $[-45^\circ, +45^\circ]$ | 295 | $170 - 510$ | 12.0 |
| **16** | `neck_yaw` | Cổ xoay ngang | LEDC GPIO18 | $(0, 0, 1)$ Yaw | $[-60^\circ, +60^\circ]$ | 380 | $150 - 600$ | 1.5 |

#### 3.3.2. Thuật toán Ánh xạ Song ánh Góc khớp $\leftrightarrow$ Xung phần cứng PCA9685
Do vị trí lắp đặt cơ khí thực tế của các servo trên khung nhôm không bao giờ nằm chính giữa tuyệt đối của dải xung $[p_{\min}, p_{\max}]$, lớp [`Rx238Sim`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/rx238_sim.py#L374-L417) định nghĩa biên độ xung khả dụng đối xứng quanh vị trí đứng chuẩn `pulse_home` ($p_{\text{home}, i}$):

$$\Delta p_{\text{span}, i} = \min\left( \max(0, \, p_{\text{home}, i} - p_{\min, i}), \; \max(0, \, p_{\max, i} - p_{\text{home}, i}) \right)$$

Với nửa biên độ góc cơ khí $\theta_{\text{half}, i} = \frac{1}{2}(\theta_{\max, i} - \theta_{\min, i})$ và chiều quay $d_i \in \{-1, +1\}$, công thức chuyển đổi từ góc mô phỏng $\theta_i \in [\theta_{\min, i}, \theta_{\max, i}]$ (radian) sang xung điều khiển $p_i$ (tick 12-bit của PCA9685 ở 50 Hz, $1\text{ tick} = \frac{20000}{4096} \approx 4.8828\,\mu\text{s}$) và ngược lại là:

$$p_i(\theta_i) = p_{\text{home}, i} + d_i \cdot \left(\frac{\theta_i}{\theta_{\text{half}, i}}\right) \cdot \Delta p_{\text{span}, i}, \qquad \theta_i(p_i) = \text{clip}\left(\frac{p_i - p_{\text{home}, i}}{d_i \cdot \Delta p_{\text{span}, i}}, -1, 1\right) \cdot \theta_{\text{half}, i}$$

Công thức này đảm bảo tính chất bất biến quan trọng: **$\theta_i = 0\text{ rad}$ trong MuJoCo luôn ánh xạ chính xác tuyệt đối về $p_{\text{home}, i}$ trên phần cứng thực tế.**

---

### 3.4. Thiết kế Môi trường Học tăng cường `Rx238WalkingEnv` & Hàm thưởng Đa mục tiêu

Để robot RX238 có thể tự bước đi theo lệnh vận tốc mục tiêu $\mathbf{c} = [v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}}]$ do tầng NaVILA truyền xuống, môi trường [`Rx238WalkingEnv`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/environments/rx238_walking_env.py) được thiết kế như sau:

* **Không gian Quan sát ($\mathcal{S} \subset \mathbb{R}^{64}$):** Vector phẳng 64 chiều được chuẩn hóa tỉ lệ:
  $$\mathbf{o}_t = \left[ (\boldsymbol{\theta}_t - \boldsymbol{\theta}_{\text{nom}})_{17}, \; 0.1\dot{\boldsymbol{\theta}}_{t, 17}, \; \mathbf{q}_{\text{imu}, 4}, \; 0.25\boldsymbol{\omega}_{\text{imu}, 3}, \; 0.1\mathbf{a}_{\text{imu}, 3}, \; \mathbf{a}_{t-1, 17}, \; \mathbf{c}_{3} \right] \in \mathbb{R}^{64}$$
* **Không gian Hành động ($\mathcal{A} = [-1, 1]^{17}$):** Mạng PPO xuất ra vector $\mathbf{a}_t \in [-1, 1]^{17}$, được nhân với vector hệ số biên độ riêng cho từng nhóm khớp $\mathbf{s}_{\text{scale}}$ (`0.20` rad cho cổ chân roll/hông yaw/tay, `0.35` rad cho cổ chân pitch/hông pitch, `0.45` rad cho đầu gối, `0.10` rad cho cổ) để tạo góc mục tiêu:
  $$\boldsymbol{\theta}_{\text{target}, t} = \text{clip}\left( \boldsymbol{\theta}_{\text{nom}} + \mathbf{a}_t \odot \mathbf{s}_{\text{scale}}, \; \boldsymbol{\theta}_{\min}, \; \boldsymbol{\theta}_{\max} \right)$$
* **Hàm thưởng 10 thành phần (10-Term Multi-Objective Reward Function):**
  $$R_t = r_{v_x} + r_{v_y} + r_{\omega_z} + r_{\text{upright}} + r_{\text{height}} + r_{\text{alive}} + r_{\text{smooth}} + r_{\text{action}} + r_{\text{vel}} + r_{\text{arm}}$$
  Trong đó:
  1. $r_{v_x} = 2.5 \exp\left(-\frac{(v_x - v_x^{\text{cmd}})^2}{0.04}\right)$: Thưởng bám vận tốc tiến (nhân Gaussian).
  2. $r_{v_y} = -3.0 (v_y - v_y^{\text{cmd}})^2$: Phạt trượt ngang.
  3. $r_{\omega_z} = 1.0 \exp\left(-\frac{(\omega_z - \omega_z^{\text{cmd}})^2}{0.05}\right)$: Thưởng bám vận tốc góc xoay hướng (yaw rate).
  4. $r_{\text{upright}} = 1.5 \max(0, \, 1 - 2(q_x^2 + q_y^2))$: Thưởng giữ thân thẳng đứng theo hình chiếu vector trọng trường $z_{\text{up}}$.
  5. $r_{\text{height}} = 1.0 \exp\left(-\frac{(z - z_{\text{target}})^2}{0.004}\right)$: Thưởng duy trì độ cao trọng tâm thân quanh $z_{\text{target}} = 0.227\text{ m}$.
  6. $r_{\text{alive}} = +0.8$: Phần thưởng sống sót mỗi bước thời gian không ngã.
  7. $r_{\text{smooth}} = -0.005 \|\mathbf{a}_t - \mathbf{a}_{t-1}\|_2^2$: Phạt giật khớp (tăng độ mượt).
  8. $r_{\text{action}} = -0.001 \|\mathbf{a}_t\|_2^2$: Phạt tiêu hao năng lượng điều khiển.
  9. $r_{\text{vel}} = -0.0001 \|\dot{\boldsymbol{\theta}}_t\|_2^2$: Phạt vận tốc góc khớp quá cao.
  10. $r_{\text{arm}} = -0.002 \|\mathbf{a}_{t, \text{arm}}\|_2^2$: Điều chuẩn chuyển động vung tay tự nhiên, tránh vung tay hỗn loạn.
* **Điều kiện dừng sớm (Early Termination):** Episode kết thúc ngay nếu robot ngã ($z < 0.14\text{ m}$ hoặc $z > 0.35\text{ m}$) hoặc nghiêng thân quá $\sim 40^\circ$ ($z_{\text{up}} < 0.65$).

---

## CHAPTER 4. IMPLEMENTATION & PRELIMINARY RESULTS (Các bước triển khai & Kết quả thực nghiệm)

### 4.1. Quy trình 6 Bước Triển khai Tái hiện và Tích hợp NaVILA trên RX238

Toàn bộ quá trình triển khai được thực hiện tuần tự qua **6 bước kỹ thuật** rõ ràng, có mã nguồn kiểm chứng tại kho lưu trữ của dự án:

#### Bước 1: Khởi tạo Mô hình Vật lý MuJoCo & Kiểm chuẩn Động học RX238 17-DOF
1. Chạy script [`features/firmware/tools/gen_mjcf.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/firmware/tools/gen_mjcf.py) để tổng hợp `calib_17dof.json` + `rx238_geometry.json` thành file mô hình [`models/rx238_humanoid.xml`](file:///media/kien/Data/Research/robot-graduated-openVLA/models/rx238_humanoid.xml).
2. Thực thi bài tự kiểm tra `python features/simulation/rx238_sim.py`:
   * Xác nhận mô hình có $n_q = 24$, $n_v = 23$, $n_u = 17$ cơ cấu chấp hành, tổng khối lượng $1.850\text{ kg}$, tần số điều khiển $50.0\text{ Hz}$.
   * Sau 250 bước đứng yên ở tư thế Home (5 giây mô phỏng), robot đứng hoàn toàn ổn định tại độ cao gốc $z = 0.227\text{ m}$, cảm biến IMU báo gia tốc trọng trường chuẩn $[0, 0, -9.81]\text{ m/s}^2$, camera đầu `head_cam` xuất ảnh `(224, 224, 3) uint8` có độ sáng trung bình `mean ~ 81.0`, dung lượng nén JPEG `3,403 bytes`.
3. Chạy bộ kiểm thử đơn vị `unittest` ([`test_rx238_hands.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/tests/test_rx238_hands.py) và [`test_rx238_wave.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/tests/test_rx238_wave.py)) xác nhận hướng lòng bàn tay và quỹ đạo vẫy tay chính xác.

#### Bước 2: Sinh Tập dữ liệu Đa khung hình từ Môi trường Mô phỏng (`make_p0_data.py`)
1. Thực thi [`features/simulation/make_p0_data.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/make_p0_data.py) để đưa robot về tư thế Home (`go_home(settle_steps=200)`), sau đó điều khiển khớp cổ `neck_yaw` quét góc từ $-20^\circ$ đến $+20^\circ$ qua 8 bước và ghi lại 8 khung hình FPV `frames/frame_0.jpg ... frame_7.jpg` cùng video `clip.mp4` (2.0 FPS).
2. Sinh tệp nhãn `annotations.json` gồm 50 bản ghi tuân thủ định dạng của `LazyVLNCEDataset`:
   ```json
   {
     "video_id": "p0_000",
     "frames": ["frames/frame_0.jpg", "frames/frame_1.jpg", "...", "frames/frame_7.jpg"],
     "q": "Move forward 50 cm.",
     "a": "The next action is move forward 50 cm."
   }
   ```
3. Bao phủ cả 5 nhóm hành động điều hướng chuẩn: đi thẳng $50\text{ cm}$, rẽ trái $30^\circ$, rẽ phải $15^\circ$, đi thẳng $75\text{ cm}$ và dừng lại (`stop`).

#### Bước 3: Thiết lập Môi trường Cloud GPU A100 & Tùy biến Mã nguồn NaVILA
1. Khởi tạo môi trường trên Google Colab **A100-SXM4-40GB** thông qua script [`colab/p0_bootstrap.sh`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/p0_bootstrap.sh): tạo môi trường ảo Python 3.10 bằng `uv`, cài đặt PyTorch `2.3.0+cu121`, `flash_attn-2.5.8`, `deepspeed==0.14.5` (`DS_BUILD_OPS=0`), `transformers==4.37.2`, `peft==0.9.0`, và ghi đè các tệp tùy biến từ `NaVILA/llava/train/transformers_replace/*` vào thư viện `transformers`.
2. **Sửa đổi mã nguồn NaVILA để tích hợp RX238:**
   * Trong `NaVILA/llava/data/datasets_mixture.py`: Đăng ký dataset `"rx238"` với `dataset_type="vlnce"`, đọc biến môi trường `RX238_DATA_ROOT` trỏ tới `annotations.json` và thư mục ảnh.
   * Trong `NaVILA/llava/train/train.py` và `NaVILA/llava/model/language_model/builder.py`: Bổ sung xử lý linh hoạt biến môi trường `NAVILA_ATTN_IMPL` (`flash_attention_2`, `sdpa`, `eager`), xóa các thuộc tính `_attn_implementation` gây xung đột trên Transformers 4.37 khi khởi tạo LLaMA-3.
3. Chạy [`colab/p0_check_dataset.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/p0_check_dataset.py) để xác nhận `LazyVLNCEDataset` nạp thành công mẫu dữ liệu RX238: `len(dataset) = 50`, `input_ids.shape = (114,)`, `image.shape = (8, 3, 384, 384)`, nhãn mục tiêu giải mã khớp 100% với câu trả lời mẫu.

#### Bước 4: Thực hiện Smoke Inference & Tinh chỉnh LoRA SFT trên A100
1. **Chạy Suy luận Pretrained (`colab/p0_smoke_infer.py`):** Nạp trực tiếp checkpoint `a8cheng/navila-llama3-8b-8f`, đưa 8 khung hình MuJoCo của RX238 vào và kiểm tra đầu ra.
2. **Chạy Huấn luyện LoRA SFT (`NaVILA/scripts/train/sft_lora_rx238.sh`):** Kích hoạt LoRA trên nhánh LLM (`lora_llm=True`, $r=64, \alpha=16, \text{dropout}=0.05$) kết hợp tinh chỉnh bộ chiếu đa phương thức (`tune_mm_projector=True`), huấn luyện trên tập dữ liệu `rx238` với độ chính xác `bf16` và bộ lập lịch learning rate cosine ($2 \times 10^{-4}$).
3. **Kiểm chứng Merge LoRA:** Nạp lại checkpoint LoRA vừa lưu (`adapter_model.safetensors` + `non_lora_trainables.bin`) chồng lên mô hình nền `a8cheng/navila-llama3-8b-8f` thông qua hàm `load_pretrained_model(..., model_base=...)` và kiểm tra suy luận.

#### Bước 5: Triển khai Server Suy luận NaVILA qua Bore Tunnel & Kết nối MuJoCo 3D Interactive Benchmark
1. Trên Colab A100, khởi chạy [`colab/p0_navila_server.ipynb`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/p0_navila_server.ipynb) (hoặc [`colab/navila_server.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/navila_server.py)) mở FastAPI server tại cổng `8000` và xuất cổng công khai qua `bore local 8000 --to bore.pub`.
2. Trên máy trạm local, khởi chạy [`features/simulation/rx238_interactive_benchmark.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/rx238_interactive_benchmark.py) kết nối tới địa chỉ `http://bore.pub:XXXXX`:
   * Mỗi khi người dùng nhập lệnh (hoặc chạy `benchmark`), máy local chụp 8 khung hình từ `head_cam`, mã hóa Base64 JPEG và gửi HTTP POST tới `/act`.
   * Nhận câu trả lời từ NaVILA trên A100, phân giải qua `VLAPromptParser`, sinh quỹ đạo 17 khớp và hiển thị chuyển động trực tiếp trên cửa sổ 3D MuJoCo Viewer cùng bảng Dashboard trên Terminal.

#### Bước 6: Huấn luyện và Tích hợp Chính sách Đi bộ PPO (`train_rx238_ppo.py`)
1. Chạy [`features/simulation/train_rx238_ppo.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/train_rx238_ppo.py) (và notebook [`colab/p0_train_ppo.ipynb`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/p0_train_ppo.ipynb)) để huấn luyện mạng Actor-Critic MLP `[256, 256]` điều khiển 17 khớp của RX238 trong `Rx238WalkingEnv`.
2. Tích hợp tùy chọn `--ppo-policy models/checkpoints_rx238/final_model.zip` vào `rx238_interactive_benchmark.py` để khi NaVILA phát lệnh `"move_forward"`, hệ thống có thể sử dụng trực tiếp mạng nơ-ron PPO để suy luận góc khớp ở 50 Hz.

---

### 4.2. Kết quả Thực nghiệm Sơ bộ & Phân tích Định lượng

#### 4.2.1. Kết quả Thực nghiệm Mô hình NaVILA (Inference & LoRA SFT trên NVIDIA A100-40GB)

| Hạng mục Đánh giá | Thông số / Cấu hình | Kết quả Đạt được | Đánh giá Kỹ thuật |
| :--- | :--- | :--- | :---: |
| **Thời gian nạp mô hình (Model Load Time)** | `a8cheng/navila-llama3-8b-8f` (`fp16`, `device_map="auto"`) | **53.0 giây** | Nhanh, nạp ổn định toàn bộ SigLIP + Projector + LLaMA-3-8B |
| **Độ trễ suy luận (Pretrained Inference Latency)** | 8 frames ($224\times224\rightarrow384\times384$) + Prompt LLaMA-3 | **1.79 giây** ($1,790\text{ ms}$) | Phù hợp cho tầng hoạch định điều hướng cấp cao (~0.55 Hz) |
| **Độ trễ suy luận sau khi gộp LoRA (LoRA Merged)** | Base 8B + LoRA Adapter ($r=64, \alpha=16$) | **1.82 giây** ($1,820\text{ ms}$) | Độ trễ gần như không đổi (+0.03s) sau khi merge trọng số |
| **Bộ nhớ GPU tiêu thụ cực đại (Peak VRAM)** | Batch size = 1, 8 video frames, `fp16` | **17.43 GiB / 40.0 GiB** | Chiếm ~43.5% VRAM của A100, còn dư ~22.5 GiB cho huấn luyện |
| **Sự hội tụ của hàm mất mát (LoRA SFT Loss)** | 10 steps smoke test, `lr=2e-4`, `bf16`, `tune_mm_projector=True` | **1.1728 $\rightarrow$ 0.5136** (`train_loss = 0.402`) | Giảm **56.2%** ngay trong đợt chạy ngắn, không tràn bộ nhớ |
| **Độ chính xác cú pháp đầu ra (Format Compliance)** | Kiểm tra với Regex Parser của `navila_trainer.py` | **100% (50/50 mẫu)** | Xuất chuẩn `"The next action is move forward 50 cm."` |

#### 4.2.2. Kết quả Thực nghiệm Bộ Kiểm thử Tự động 7 Tác vụ trên RX238 17-DOF (`run_benchmark_suite`)
Khi thực thi bộ kiểm thử tự động trong [`features/simulation/rx238_interactive_benchmark.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/rx238_interactive_benchmark.py#L665-L715), hệ thống lần lượt thực hiện 7 tác vụ liên hoàn ở tần số điều khiển vật lý **50.0 Hz**:

| STT | Lệnh đầu vào (Task Instruction) | Đầu ra từ Tầng VLA (Predicted Action Text) | Số bước thực thi (50 Hz) | Quãng đường / Góc thực hiện | Sai số bám khớp $\text{RMSE}$ ($\text{rad}$) | Trạng thái Cân bằng (Stability) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | `"wave hand"` | `"The next action is wave right hand."` | 150 steps (3.0s) | Vẫy tay phải 3 chu kỳ, cổ nghiêng $\pm 11.5^\circ$ | $< 0.035\text{ rad}$ | **PASS (Stable, $z=0.227\text{m}$)** |
| **2** | `"move forward 25 cm"` | `"The next action is move forward 25 cm."` | 70 steps (1.4s) | Tiến thẳng $+0.30\text{ m}$ (1 chu kỳ bước kép) | $< 0.042\text{ rad}$ | **PASS (Stable, Roll/Pitch $< 5^\circ$)** |
| **3** | `"turn left 30 degree"` | `"The next action is turn left 30 degree."` | 90 steps (1.8s) | Xoay hướng Yaw $+30.0^\circ$ | $< 0.038\text{ rad}$ | **PASS (Stable)** |
| **4** | `"move forward 50 cm"` | `"The next action is move forward 50 cm."` | 120 steps (2.4s) | Tiến thẳng $+0.60\text{ m}$ (2 chu kỳ bước kép) | $< 0.045\text{ rad}$ | **PASS (Stable)** |
| **5** | `"turn right 45 degree"` | `"The next action is turn right 45 degree."` | 105 steps (2.1s) | Xoay hướng Yaw $-45.0^\circ$ | $< 0.040\text{ rad}$ | **PASS (Stable)** |
| **6** | `"bow"` | `"The next action is bow respectfully."` | 150 steps (3.0s) | Gập hông $+20^\circ$, bù cổ chân $-8.6^\circ$ | $< 0.030\text{ rad}$ | **PASS (Stable)** |
| **7** | `"home"` | `"The next action is return to home position."` | 50 steps (1.0s) | Đưa toàn bộ 17 khớp về $0.000\text{ rad}$ (`pulse_home`) | $< 0.005\text{ rad}$ | **PASS (Stable)** |

#### 4.2.3. Kết quả Huấn luyện Chính sách Đi bộ Học tăng cường PPO
* **Trên môi trường `Rx238WalkingEnv` 17-DOF (`models/checkpoints_rx238/training_history.json`):**
  * Ở giai đoạn khởi tạo (1,000 $\rightarrow$ 2,000 timesteps), tốc độ mô phỏng và huấn luyện đạt **115 – 117 FPS**.
  * Điểm thưởng trung bình (Mean Episode Reward) tăng từ **$629.81 \pm 461.15$** lên **$645.08 \pm 473.54$**, và thời gian giữ thăng bằng trung bình tăng từ **$147.3\text{ steps}$ ($2.95\text{ giây}$)** lên **$152.3\text{ steps}$ ($3.05\text{ giây}$)**.
* **Đối chiếu với kết quả huấn luyện PPO dài hạn (9.8 triệu timesteps trong `report.md`):**
  * Khi huấn luyện đủ 9.8M steps, chính sách PPO giúp robot đi thẳng đạt quãng đường trung bình **0.304m** (+32% so với baseline v1 là 0.230m), quãng đường tối đa **0.342m**, **100% các episode đều tiến về phía trước** (không bao giờ đi lùi, khoảng cách tối thiểu đạt 0.222m), với điểm thưởng trung bình đạt **1,509**.

---

## CHAPTER 5. PROGRESS ASSESSMENT & FUTURE WORK (Đánh giá tiến độ & Hướng phát triển)

### 5.1. Đánh giá Tiến độ Hiện tại so với Kế hoạch
* **Những điểm vượt/đúng tiến độ:**
  * Đã hoàn thành 100% việc xây dựng mô hình vật lý MuJoCo 17-DOF (`rx238_humanoid.xml`) khớp hoàn toàn với thông số CAD và bảng hiệu chỉnh xung phần cứng thực tế (`calib_17dof.json`).
  * Đã tái hiện thành công mô hình lớn **NaVILA (8B)** trên GPU A100, giải quyết triệt để các rào cản kỹ thuật về môi trường (`flash-attn`, `transformers_replace`, `LazyVLNCEDataset`) và chứng minh khả năng tinh chỉnh LoRA SFT cũng như suy luận thời gian thực qua đường hầm TCP `bore.pub`.
  * Đã xây dựng xong công cụ **Interactive 3D Benchmark** ổn định (Single-Threaded Architecture), cho phép kiểm thử trực quan toàn bộ chuỗi nhận thức – hành động.
* **Những hạn chế cần giải quyết trong giai đoạn tới:**
  * Tập dữ liệu P0 (`data/p0_rx238`) hiện mới dừng ở mức 50 mẫu trong môi trường mặt phẳng trống để kiểm chứng luồng huấn luyện (smoke test); cần bổ sung các vật thể 3D và chướng ngại vật vào cảnh MuJoCo để NaVILA thực sự học được hành vi tránh vật cản và tìm đích bằng thị giác.
  * Cần hoàn tất quá trình huấn luyện dài hạn (5M – 20M steps) cho `Rx238WalkingEnv` để chính sách PPO 17-DOF đảm nhận 100% việc di chuyển tiến/rẽ bằng tương tác vật lý chân – sàn mà không cần hỗ trợ từ biến `root_delta`.

### 5.2. Hướng phát triển Tiếp theo (Future Work)
1. **Mở rộng Tập dữ liệu Điều hướng Đa cảnh trong MuJoCo:** Tạo thêm các vật cản, hành lang và điểm đích trong `models/rx238_humanoid.xml`, thu thập 1,000+ chuỗi 8 khung hình FPV gắn nhãn tự động bằng quỹ đạo chuyên gia (Expert Trajectories) để fine-tune LoRA NaVILA.
2. **Hoàn thiện Policy Đi bộ PPO Đa hướng (Omnidirectional Command-Conditioned PPO):** Huấn luyện `train_rx238_ppo.py` trên Colab đa luồng với phương pháp học theo chương trình (Curriculum Learning) để robot tự bước đi $>1\text{m}$ và xoay hướng mượt mà theo lệnh $[v_x, v_y, \omega_z]$ từ NaVILA.
3. **Lượng tử hóa (QVLA) & Chưng cất Tri thức xuống Nhúng biên (TinyML trên ESP32-S3):** Áp dụng kế hoạch trong `docs/qvla_distill_tinyml_plan.md` để chưng cất mạng PPO Teacher sang mạng Student MLP/GRU định dạng `int8` nhúng trực tiếp vào firmware `Humanoid17` trên ESP32-S3 chạy ở 50–100 Hz.

---

## REFERENCES & APPENDICES (Tài liệu tham khảo & Phụ lục Mã nguồn)

### Tài liệu tham khảo chính
1. **NaVILA:** Anjie Cheng et al., *"NaVILA: Legged Robot Vision-Language-Action Model for Navigation"*, arXiv preprint arXiv:2412.04453, 2024. (Upstream repo: `https://github.com/AnjieCheng/NaVILA`)
2. **OpenVLA:** Moo Jin Kim et al., *"OpenVLA: An Open-Source Vision-Language-Action Model"*, arXiv:2406.09246, 2024.
3. **QVLA:** *"Not All Channels Are Equal in Vision-Language-Action Model's Quantization"*, arXiv:2602.03782, 2026.
4. **MuJoCo:** Emanuel Todorov, Tom Erez, and Yuval Tassa, *"MuJoCo: A physics engine for model-based control"*, IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2012.
5. **PPO:** John Schulman et al., *"Proximal Policy Optimization Algorithms"*, arXiv:1707.06347, 2017.

### Phụ lục: Danh mục các Tệp Mã nguồn Quan trọng đã Thực hiện trong Dự án
* **Lõi Mô phỏng & Môi trường RX238 17-DOF:**
  * [`models/rx238_geometry.json`](file:///media/kien/Data/Research/robot-graduated-openVLA/models/rx238_geometry.json): Thông số CAD, kích thước hình học, khối lượng 1.85kg, giới hạn góc khớp, cấu hình camera & IMU.
  * [`features/configs/calib_17dof.json`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/configs/calib_17dof.json): Bảng hiệu chỉnh xung PWM (`pulse_home`, `pulse_min`, `pulse_max`) cho 17 khớp servo.
  * [`features/firmware/tools/gen_mjcf.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/firmware/tools/gen_mjcf.py): Công cụ tự động tính quán tính và sinh tệp mô hình vật lý [`models/rx238_humanoid.xml`](file:///media/kien/Data/Research/robot-graduated-openVLA/models/rx238_humanoid.xml).
  * [`features/simulation/rx238_sim.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/rx238_sim.py): Lõi mô phỏng MuJoCo 50 Hz, camera đầu `head_cam`, IMU 3 chế độ, ánh xạ `rad_to_tick` / `tick_to_rad`.
  * [`features/simulation/rx238_interactive_benchmark.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/rx238_interactive_benchmark.py): Môi trường tương tác 3D MuJoCo kết nối NaVILA Server, bộ sinh quỹ đạo 17 khớp và bảng Benchmark Dashboard.
* **Tái hiện, Huấn luyện LoRA & Phục vụ Suy luận NaVILA:**
  * [`features/simulation/make_p0_data.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/make_p0_data.py): Script render chuỗi 8 khung hình FPV từ MuJoCo và sinh `annotations.json`.
  * [`colab/navila_server.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/navila_server.py) & [`colab/p0_navila_server.ipynb`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/p0_navila_server.ipynb): FastAPI Inference Server cho NaVILA (`a8cheng/navila-llama3-8b-8f`) trên GPU A100 kết hợp đường hầm `bore.pub`.
  * [`colab/p0_bootstrap.sh`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/p0_bootstrap.sh), [`colab/p0_check_dataset.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/p0_check_dataset.py), [`colab/p0_smoke_infer.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/p0_smoke_infer.py): Bộ công cụ cài đặt, kiểm tra dataset `rx238` và smoke test suy luận/LoRA trên Colab A100.
  * [`reports/p0_navila_rx238_mujoco_integration_report.md`](file:///media/kien/Data/Research/robot-graduated-openVLA/reports/p0_navila_rx238_mujoco_integration_report.md): Nhật ký kỹ thuật chi tiết quá trình tích hợp P0.
* **Huấn luyện Học tăng cường PPO cho RX238:**
  * [`features/simulation/environments/rx238_walking_env.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/environments/rx238_walking_env.py): Môi trường Gymnasium 64-dim obs, 17-dim action, hàm thưởng 10 thành phần.
  * [`features/simulation/train_rx238_ppo.py`](file:///media/kien/Data/Research/robot-graduated-openVLA/features/simulation/train_rx238_ppo.py) & [`colab/p0_train_ppo.ipynb`](file:///media/kien/Data/Research/robot-graduated-openVLA/colab/p0_train_ppo.ipynb): Script và Notebook huấn luyện/đánh giá PPO.

---
---

# PHẦN III: DÀN Ý CHI TIẾT SLIDE TRÌNH BÀY TIẾN ĐỘ (SLIDE DECK OUTLINE CHO BUỔI BÁO CÁO)

> [!TIP]
> Bạn có thể copy trực tiếp nội dung từng Slide dưới đây vào PowerPoint / Google Slides / Canva. Bộ slide được thiết kế gồm **12 Slides** đi đúng mạch 5 phần mà thầy hướng dẫn yêu cầu, kèm đầy đủ thông số kỹ thuật của RX238 và NaVILA.

### Slide 1: Trang bìa (Title Slide)
* **Tiêu đề chính:** BÁO CÁO TIẾN ĐỘ ĐỒ ÁN TỐT NGHIỆP
* **Tên đề tài:** Nghiên cứu, Tái hiện và Tích hợp Mô hình Thị giác - Ngôn ngữ - Hành động (NaVILA) điều khiển Robot Humanoid 17-DOF RX238 trong Môi trường Vật lý MuJoCo
* **Thông tin sinh viên:** Trương Lục Bảo, Kiên *(cập nhật MSSV, Lớp)*
* **Giảng viên hướng dẫn:** *[Học hàm/Học vị + Họ tên GVHD]*
* **Thời điểm báo cáo:** Tháng 11/2026

### Slide 2: Mục tiêu Đồ án & Tiến độ Tổng quan (Overview & Timeline)
* **Mục tiêu cốt lõi:** Điều khiển robot hình người **RX238 (17 bậc tự do, 1.85 kg)** thực hiện các tác vụ di chuyển và cử chỉ theo câu lệnh ngôn ngữ tự nhiên + hình ảnh camera góc nhìn thứ nhất (`head_cam`).
* **Giải pháp kiến trúc:** Hệ thống Phân cấp 2 Tầng (Two-Level Hierarchical VLA):
  * **Tầng 1 (Cloud GPU A100):** Mô hình **NaVILA** (`LLaMA-3-8B` + `SigLIP-SO400M`) nhìn chuỗi **8 khung hình** $\rightarrow$ sinh quyết định điều hướng định lượng.
  * **Tầng 2 (Local MuJoCo / ESP32-S3 @ 50 Hz):** Bộ phân giải lệnh + Chính sách **PPO / Kinematics** điều khiển 17 khớp servo MG995/MG90.
* **Thanh tiến độ (Timeline):**
  * [x] GĐ 1–2: Phần cứng ESP32-S3, Calib 17-DOF, Mô hình vật lý MuJoCo (`rx238_humanoid.xml`) — **100%**
  * [x] GĐ 3–4: Tái hiện NaVILA trên A100, LoRA SFT, Server-Client qua `bore.pub`, Interactive 3D Benchmark — **100%**
  * [ ] GĐ 5–6: Mở rộng PPO đi bộ tự cân bằng $>1\text{m}$, tăng dữ liệu SFT có vật cản & nén xuống ESP32 — **Đang thực hiện**

### Slide 3: Thành tựu 1 — Mô hình hóa Vật lý & Đồng bộ Phần cứng RX238 17-DOF
* **Thông số kỹ thuật RX238 (`rx238_geometry.json` & `calib_17dof.json`):**
  * Chiều cao: **0.364m – 0.410m** | Tổng khối lượng: **1.85 kg** | Tần số điều khiển: **50 Hz** ($\Delta t = 0.02\text{s}$).
  * Cơ cấu chấp hành: **16× Servo MG995** ($1.08\text{ N}\cdot\text{m}$, điều khiển qua PCA9685 `0x40`) + **1× Servo MG90** cổ ($0.14\text{ N}\cdot\text{m}$, `ledc_gpio18`).
  * Cảm biến: Camera đầu `head_cam` ($224\times224$ RGB, $\text{FOV}_y=65^\circ$) + **IMU MPU6050** 6 trục (mô phỏng 3 chế độ: `perfect`, `realistic`, `firmware`).
* **Điểm nhấn kỹ thuật:**
  * Công cụ `gen_mjcf.py` tự động tính tensor quán tính và sinh `models/rx238_humanoid.xml`.
  * Ánh xạ song ánh `rad_to_tick` $\leftrightarrow$ `tick_to_rad` quanh `pulse_home` (sai số khứ hồi $<10^{-16}\text{ rad}$).
  * Đã chuẩn hóa hướng lòng bàn tay và quỹ đạo vẫy tay không va chạm (100% pass unit tests).
* *(Hình minh họa trên slide: Ảnh `models/robot_3views_corrected.png` và `models/robot_preview.png`)*.

### Slide 4: Thành tựu 2 — Kiến trúc Mô hình NaVILA được Tái hiện cho RX238
* **Tại sao chuyển từ OpenVLA đơn khung hình sang NaVILA đa khung hình?**
  * Camera trên đầu robot humanoid rung lắc theo bước đi và cần nhớ lịch sử chuyển động $\rightarrow$ cần **8 khung hình liên tiếp** (7 frame quá khứ + 1 frame hiện tại).
  * Tách biệt suy luận ngữ nghĩa cấp cao (~0.5 Hz) và điều khiển cân bằng khớp cấp thấp (50 Hz).
* **Luồng xử lý bên trong NaVILA (`a8cheng/navila-llama3-8b-8f`):**
  1. **8 Frames ($224\times224$)** $\rightarrow$ `SiglipImageProcessor` ($8 \times 3 \times 384 \times 384$).
  2. **Vision Tower (`SigLIP-SO400M-Patch14-384`):** Trích xuất đặc trưng `cls_patch`.
  3. **Projector (`mlp_downsample`):** Gộp nhóm không gian và nén chiều từ `4608` xuống `4096` (giảm 75% số lượng token ảnh).
  4. **LLM Backbone (`LLaMA-3-8B`):** Kết hợp 8 chuỗi visual tokens + Prompt nhiệm vụ $\rightarrow$ Xuất câu lệnh hành động chuẩn Regex.

### Slide 5: Thành tựu 3 — Quy trình Sinh dữ liệu & Tinh chỉnh LoRA SFT trên GPU A100
* **Pipeline dữ liệu (`features/simulation/make_p0_data.py`):**
  * Điều khiển RX238 trong MuJoCo quét khớp cổ `neck_yaw` ($-20^\circ \rightarrow +20^\circ$), trích xuất chuỗi 8 frames FPV + `annotations.json` (50 mẫu chuẩn `LazyVLNCEDataset`).
* **Tùy biến mã nguồn NaVILA trên Colab A100-SXM4-40GB:**
  * Đăng ký dataset mixture `"rx238"` (`dataset_type="vlnce"`) trong `datasets_mixture.py`.
  * Xử lý linh hoạt `NAVILA_ATTN_IMPL` (`flash_attention_2` / `sdpa` / `eager`) và patch `transformers_replace`.
* **Cấu hình & Kết quả Huấn luyện LoRA SFT (`sft_lora_rx238.sh`):**
  * Cấu hình: `r = 64`, `alpha = 16`, `dropout = 0.05`, `lora_llm = True`, `tune_mm_projector = True`, `bf16`, `lr = 2e-4`.
  * **Kết quả:** Loss giảm nhanh từ **1.1728 $\rightarrow$ 0.5136** (`train_loss = 0.402`), lưu và merge thành công adapter LoRA vào mô hình gốc.

### Slide 6: Thành tựu 4 — Kiến trúc Phục vụ Suy luận Thời gian thực & Môi trường 3D Tương tác
* **Kiến trúc Client – Server xuyên mạng:**
  * **Server (`colab/navila_server.py` trên A100):** FastAPI `/act` nhận 8 ảnh Base64 JPEG + câu lệnh, trả về hành động qua đường hầm TCP **`bore.pub`**.
  * **Client (`rx238_interactive_benchmark.py` tại máy local):**
    * Thiết kế **Single-Threaded Simulation Loop** (tách luồng CLI Queue và luồng MuJoCo Main Thread) $\rightarrow$ **khắc phục 100% lỗi crash `mj_copyDataVisual`**.
    * Tích hợp `VLAPromptParser` + `RX238MotionGenerator` (8 hành vi: đi tới, rẽ trái, rẽ phải, vẫy tay, cúi chào, squat, về home, dừng).

### Slide 7: Thành tựu 5 — Thiết kế Môi trường `Rx238WalkingEnv` & Huấn luyện PPO
* **Môi trường Gymnasium `Rx238WalkingEnv` (50 Hz):**
  * **Observation (64 chiều):** Góc khớp (17) + Vận tốc khớp (17) + Quaternion IMU (4) + Gyro (3) + Accel (3) + Hành động trước (17) + Vận tốc mục tiêu $[v_x, v_y, \omega_z]$ (3).
  * **Action (17 chiều):** Độ lệch góc khớp $\Delta\theta \in [-1, 1]^{17}$ nhân với `ACTION_SCALE` quanh tư thế đứng chuẩn.
  * **Hàm thưởng 10 thành phần:** Bám vận tốc tiến $r_{v_x}$, phạt trượt ngang $r_{v_y}$, bám góc xoay $r_{\omega_z}$, giữ thẳng lưng $r_{\text{upright}}$, giữ độ cao $z=0.227\text{m}$, thưởng sống sót $r_{\text{alive}}$ và 4 thành phần phạt làm mượt/tiết kiệm năng lượng.
* **Kết quả huấn luyện PPO:**
  * Khởi tạo trên RX238 (`train_rx238_ppo.py`): tốc độ **117 FPS**, Mean Reward tăng từ **629.81 $\rightarrow$ 645.08**.
  * Kế thừa kết quả PPO 9.8M steps: đi thẳng trung bình **0.304m** (+32%), **100% tiến về phía trước**.

### Slide 8: Tổng hợp Kết quả Thực nghiệm & Minh chứng (Experimental Results)
* **Bảng 1: Hiệu năng Suy luận NaVILA trên GPU A100-40GB:**
  * Thời gian nạp model: **53.0s** | Độ trễ suy luận: **1.79s** (Pretrained) / **1.82s** (LoRA Merged) | VRAM đỉnh: **17.43 GiB** | Khớp chuẩn Regex: **100%**.
* **Bảng 2: Kết quả chạy Automated Benchmark Suite 7 tác vụ trên RX238 (`rx238_interactive_benchmark.py`):**
  * Thực thi liên hoàn: `wave hand` $\rightarrow$ `move forward 25 cm` $\rightarrow$ `turn left 30 deg` $\rightarrow$ `move forward 50 cm` $\rightarrow$ `turn right 45 deg` $\rightarrow$ `bow` $\rightarrow$ `home`.
  * **Tỷ lệ hoàn thành: 7/7 (100% PASS — Stable)**, sai số bám góc khớp $\text{RMSE} < 0.045\text{ rad}$, toàn bộ xung PWM nằm trong ngưỡng an toàn của PCA9685.

### Slide 9: Các Vấn đề Đang Gặp Phải & Rào Cản Kỹ Thuật (Challenges & Bottlenecks)
1. **Độ trễ & Yêu cầu phần cứng của NaVILA 8B:** Cần 17.43 GiB VRAM và ~1.8s/lệnh $\rightarrow$ không thể chạy trực tiếp trên GTX 1060 6GB local hay nhúng lên ESP32, bắt buộc dùng kiến trúc phân cấp (Server A100 tần số thấp + Điều khiển khớp local 50 Hz).
2. **Xung đột DDP + Gradient Checkpointing khi train LoRA dài hạn:** Lỗi `mark a variable ready only once` trong PEFT 0.9.0 / PyTorch 2.3.0 khi vừa train `mm_projector` vừa train `lora_llm` $\rightarrow$ đã xử lý bằng cấu hình 1 GPU A100, cần tối ưu DeepSpeed ZeRO-2 cho tập dữ liệu lớn.
3. **Chuyển giao từ Kinematics sang Động lực học PPO thuần túy:** Cần huấn luyện PPO thêm (5M–20M steps với Curriculum Learning) để bỏ hoàn toàn cơ chế hỗ trợ `root_delta` trong khi vẫn đi xa $>1\text{m}$ không ngã.
4. **Hiện tượng trôi góc IMU trên Firmware:** Thuật toán IMU của firmware hiện mới tích phân gyro, cần bổ sung bộ lọc bù (Complementary Filter) kết hợp gia tốc kế.

### Slide 10: Các Câu Hỏi Xin Ý Kiến Định Hướng từ Giảng Viên Hướng Dẫn
1. **Về kiến trúc phân cấp:** Sự kết hợp giữa **NaVILA 8B chạy trên Cloud A100 (~0.5 Hz)** làm bộ não hoạch định và **PPO / Kinematics chạy ở Local/ESP32 (50 Hz)** làm bộ điều khiển vận động đã đáp ứng tốt mục tiêu của đề tài chưa?
2. **Về trọng tâm thực nghiệm tiếp theo:** Nhóm nên ưu tiên mở rộng cảnh 3D MuJoCo (thêm vật cản/đích đến) để fine-tune NaVILA tránh vật cản, hay ưu tiên huấn luyện chuyên sâu PPO để robot tự bước đi hoàn toàn bằng ma sát tiếp xúc chân?
3. **Về phạm vi nhúng biên (TinyML):** Hướng chưng cất chính sách PPO (Teacher) sang mạng MLP `int8` (Student) chạy trên ESP32-S3 kết hợp lượng tử hóa QVLA có phù hợp làm điểm nhấn cho chương cuối của luận văn không?

### Slide 11: Kế Hoạch Công Việc Tiếp Theo (Next Steps & Deadlines)
* **Tuần 9:** Mở rộng môi trường MuJoCo có vật cản & mục tiêu màu sắc; thu thập 500–1,000 mẫu dữ liệu 8-frame và fine-tune LoRA NaVILA v2.
* **Tuần 10:** Huấn luyện PPO Goal-Conditioned 5M–20M steps trên `Rx238WalkingEnv`; cập nhật bộ lọc bù IMU cho firmware `Humanoid17` và chạy thử nghiệm đồng bộ Sim-to-Real trên mạch ESP32-S3.
* **Tuần 11 – 12:** Thực hiện chưng cất chính sách (Distillation) sang `int8`, hoàn thiện bảng đánh giá Ablation Study, viết hoàn chỉnh cuốn luận văn Chương 1–5 và chuẩn bị bảo vệ.

### Slide 12: Tổng kết & Demo (Conclusion & Live/Video Demo)
* **Tóm tắt:** Đã làm chủ hoàn toàn quy trình từ thiết kế cơ khí/hiệu chỉnh xung RX238 17-DOF $\rightarrow$ mô phỏng MuJoCo 50 Hz $\rightarrow$ tái hiện & fine-tune LoRA mô hình NaVILA 8B trên A100 $\rightarrow$ điều khiển tương tác 3D thời gian thực.
* **Trình chiếu Demo:** Chạy trực tiếp hoặc phát video màn hình `rx238_interactive_benchmark.py` nhận lệnh điều khiển robot 17-DOF trên MuJoCo Viewer kèm bảng Telemetry 17 khớp.
* **Lời cảm ơn & Lắng nghe ý kiến đóng góp của Thầy.**
