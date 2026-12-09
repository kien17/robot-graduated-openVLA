# Hướng dẫn chạy & train Residual RL cho RX238 trên máy GPU RTX 4060

> **Trả lời nhanh: CHẠY RẤT TỐT!**
> Actor policy của RX238 là MLP nhỏ `[64, 64]` (input 41 chiều, output 10 khớp chân), chỉ chiếm **< 500 MB VRAM** trên RTX 4060 (8 GB). Critic khi train nhận thêm 3 chiều vận tốc thân từ simulator. Thời gian train 500,000 bước mất khoảng **5–15 phút** (nhanh nhất trên Linux/WSL2 nhờ chạy đa nhân CPU cho MuJoCo).

---

## 1. Yêu cầu môi trường trên máy RTX 4060

- **Khuyến nghị hệ điều hành:** **Ubuntu / Linux hoặc WSL2** (vì `train_residual_ppo.py` dùng `SubprocVecEnv` đa nhân CPU trên Linux, nhanh hơn Windows 4–8 lần; đồng thời tránh lỗi Windows Smart App Control chặn `mujoco.dll`).
- **Python:** `3.10` hoặc `3.11` (khuyên dùng thay vì 3.15 để cài `torch`, `mujoco`, `stable-baselines3` ổn định nhất).

### Cài đặt thư viện (chạy từ thư mục gốc repo `robot-graduated-openVLA`)

```bash
# 1. Tạo và kích hoạt virtualenv
python3 -m venv .venv_rl
source .venv_rl/bin/activate        # Trên Windows PowerShell: .venv_rl\Scripts\Activate.ps1

# 2. Cài PyTorch có CUDA (cho RTX 4060)
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Cài MuJoCo + RL + test
pip install mujoco gymnasium stable-baselines3 numpy pytest

# 4. Kiểm tra GPU & MuJoCo nhận đúng chưa
python -c "import torch, mujoco; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('MuJoCo:', mujoco.__version__)"
```

---

## 2. Kiểm tra nhanh toàn bộ hệ thống (bắt buộc chạy trước khi train)

Chạy lần lượt 3 lệnh sau để xác nhận toàn bộ pipeline hoạt động không lỗi:

### Bước 2.1 — Kiểm tra mô hình servo MG995 + Domain Randomization
```bash
pytest features/tests/test_actuator_model.py -v
```
Kỳ vọng: **5/5 test PASS** (delay, giới hạn tốc độ, deadband, randomize bounds, và `Rx238Sim(realistic_servo=True)` chạy 100 bước ổn định).

### Bước 2.2 — Đánh giá bộ sinh bước đi nền (CPG + bù IMU, chưa cần RL)
```bash
python features/simulation/eval_gait_sim.py --steps 500 --vx 0.10
```
Kỳ vọng:
- Robot đi tiến được trên trục X, **không ngã**.
- Số bước nhấc chân thật > 0 (bàn chân rời sàn rõ ràng, không lê chân).
- Góc nghiêng `|roll| < 20°`, `|pitch| < 18°`.

*(Nếu muốn chỉnh nhanh dáng đi nền trước khi train RL, sửa tham số trong `features/configs/gait_params.json`).*

### Bước 2.3 — Smoke-test Residual RL (chạy thử 2,048 bước, ~10–20 giây)
```bash
python features/simulation/train_residual_ppo.py --smoke-test --device cuda
```
Kỳ vọng: chạy xong không crash và sinh ra 3 file thử nghiệm trong `models/checkpoints_rx238_residual/`:
- `smoke_model.zip`
- `smoke_policy.json`
- `smoke_policy.h`

---

## 3. Train Residual RL chính thức trên RTX 4060

### Trên Linux / WSL2 (khuyên dùng — đa nhân CPU + GPU RTX 4060)
```bash
python features/simulation/train_residual_ppo.py \
  --timesteps 500000 \
  --n-envs 8 \
  --device cuda \
  --learning-rate 3e-4 \
  --save-dir models/checkpoints_rx238_residual
```

> **Mẹo chọn `--n-envs`:** đặt bằng số nhân vật lý CPU (ví dụ CPU 8–12 nhân thì chọn `--n-envs 8`). Nếu muốn robot học thật vững trước lực đẩy & nhiễu MG995, nâng `--timesteps 1000000`.

### Trên Windows (nếu không dùng WSL2)
Trên Windows, script tự động dùng `DummyVecEnv` (chạy tuần tự) nên chỉ cần để `--n-envs 1` hoặc `4`:
```powershell
python features/simulation/train_residual_ppo.py --timesteps 300000 --n-envs 1 --device cuda --save-dir models/checkpoints_rx238_residual
```
> **Lưu ý:** Với mạng MLP `[64, 64]` rất nhỏ, đôi khi `--device cpu` trên SB3 có tốc độ tương đương hoặc nhanh hơn `--device cuda` một chút do không tốn chi phí copy tensor qua lại PCIe. Bạn có thể đo FPS bằng `--smoke-test` với cả `--device cuda` và `--device cpu` để chọn mức nhanh hơn.

### Kết quả đầu ra sau khi train xong
Trong thư mục `models/checkpoints_rx238_residual/` sẽ có:
- `final_model.zip`: Checkpoint được chọn để eval; chỉ được xem là cải thiện nếu vượt baseline.
- `last_model.zip`: Checkpoint cuối cùng của lần train để train tiếp hoặc so sánh.
- `best_model.zip` và `best_metrics.json`: Chỉ được tạo khi có checkpoint vượt baseline zero-residual.
- `policy.json`: Trọng số mạng Actor MLP thuần JSON (dùng cho Python/PC).
- `policy.h`: File C header chứa trọng số actor float32 (41 → 64 → 64 → 10, activation `tanh`, scale `0.12 rad`). Actor không nhận vận tốc thân từ simulator; critic dùng thông tin privileged này chỉ trong huấn luyện.

### Curriculum và đánh giá model

- Train bắt đầu với physics danh định, actuator gần lý tưởng, không jitter tư thế và không có lực đẩy; servo delay/lag, physics randomization, jitter và lực đẩy tăng tuyến tính trong 50% đầu quá trình train.
- Actor chỉ nhận IMU, lệnh, gait phase và lịch sử action; critic nhận thêm vận tốc thân từ simulator. Termination penalty là `-10`, theo hướng cấu hình Berkeley Humanoid Lite.
- Lực đẩy đầu tiên chỉ xuất hiện sau ít nhất 150 bước điều khiển, để robot qua giai đoạn ramp-up gait.
- Mỗi 25,000 bước, đánh giá deterministic trên cùng 3 seed ở điều kiện nominal và stress; ghi nhận thời gian sống, số lần ngã, quãng đường X và reward.
- Lịch sử đánh giá nằm trong `eval_history.jsonl`; chỉ checkpoint vượt baseline mới được lưu thành `best_model.zip`.
- Nếu chưa checkpoint nào vượt baseline, `final_model.zip`/`policy.*` chỉ là model cuối để tham khảo, không phải model đã được xác nhận cải thiện; `best_model.zip` sẽ không được tạo. `last_model.zip` luôn giữ trạng thái cuối để đối chiếu.

---

## 4. Checklist trước khi đưa ra robot RX238 thật (ESP32-S3)

1. **Kiểm tra nguồn & cơ khí:**
   - Pin 2S LiPo phải qua **UBEC 6V dòng lớn (10A–15A)** cấp riêng cho 2 board PCA9685.
   - Dán lớp **cao su mỏng / chống trượt** dưới 2 đế chân nhôm.
   - Calib lại `home` chuẩn sao cho 2 bàn chân phẳng sàn và thân đứng thẳng.
2. **⚠️ Kiểm tra thứ tự dây servo (QUAN TRỌNG):**
   - Firmware `features/firmware/Humanoid17/GaitController.cpp` đang dùng thứ tự khớp theo `features/firmware/Humanoid17/robot17_config.h` (`ch0 = left_ankle_pitch`, `ch6 = left_hip_roll`).
   - Nếu robot thật của bạn cắm dây theo `features/configs/calib_17dof.json` (`ch0 = ankle_roll_left`, `ch2 = ankle_pitch_left`), **phải đồng bộ lại enum kênh trong `GaitController.cpp` trước khi nạp code**.
3. **Nạp firmware `features/firmware/Humanoid17/Humanoid17.ino` lên ESP32-S3** (đã tích hợp IMU Complementary Filter 50 Hz + `GaitController` 50 Hz + tự ngắt khi nghiêng > 31°).
4. **Lệnh WebSocket điều khiển thử nghiệm (treo dây bảo hiểm cho robot khi test lần đầu!):**
   - Bắt đầu bước chậm:
     ```json
     {"cmd": "walk", "vx": 0.1, "vy": 0.0, "wz": 0.0}
     ```
   - Dừng êm về tư thế an toàn:
     ```json
     {"cmd": "stop_walk"}
     ```
   - Tinh chỉnh nóng tham số không cần nạp lại firmware:
     ```json
     {"cmd": "gait_params", "sway_roll_rad": 0.10, "lift_knee_rad": 0.15, "step_period_s": 0.70}
     ```

---

## 5. Chạy thử gait baseline trên Humanoid17

Runner này chỉ gửi lệnh gait baseline cố định; **không nạp hoặc chạy PPO**. Không dùng checkpoint RL trên robot: các checkpoint hiện có chưa vượt baseline trong đánh giá.

Trước khi chạy:

1. Nạp firmware `features/firmware/Humanoid17/Humanoid17.ino`. Firmware Calib17 hiện tại không cung cấp giao thức gait WebSocket cần thiết; preflight sẽ dừng nếu không nhận được cấu hình Humanoid17 hợp lệ.
2. Humanoid17 phát Wi-Fi `Humanoid17-Setup`; mật khẩu được tạo lần đầu, lưu trong NVS và in ra Serial Monitor ở 115200 baud. Kết nối PC vào mạng đó. Mật khẩu giữ nguyên qua khởi động lại, trừ khi xóa NVS; không đăng mật khẩu AP công khai.
3. Đặt IPv4 của Wi-Fi adapter trên PC thành `192.168.4.2`, subnet mask `255.255.255.0`; để trống gateway và DNS. Firmware dùng địa chỉ này làm `HUB_HOST`.
4. Đảm bảo robot được treo bằng tether, có servo power cutoff độc lập luôn trong tầm với, và thứ tự dây/khớp đã được kiểm tra thực tế. Runner chỉ so sánh thứ tự khớp firmware báo cáo với `features/configs/robot17_joints.json`; nó không thể xác minh dây servo thực tế.
5. Từ thư mục gốc repo, chạy hub trong một terminal riêng và để terminal đó hoạt động:

   ```powershell
   python features/server/hub.py --host 0.0.0.0 --port 8080
   ```

   Hub cần được giới hạn trong mạng AP robot; runner dry-run vẫn cần robot Humanoid17 kết nối và gửi telemetry để preflight hoàn tất.
6. Trong virtual environment đang dùng để chạy hub/runner, cài dependency WebSocket nếu chưa có:

   ```powershell
   python -m pip install "aiohttp>=3.9,<4"
   ```

Chạy trước ở chế độ dry-run (mặc định). Chế độ này chỉ đọc cấu hình/trạng thái và ghi log, không gửi lệnh đi bộ:

```powershell
python -m features.hardware.humanoid17_baseline_test --hub-url ws://127.0.0.1:8080/ws/web
```

Chỉ sau khi kiểm tra an toàn tại chỗ và preflight dry-run thành công, có thể chủ động xác nhận một lần thử ngắn:

```powershell
python -m features.hardware.humanoid17_baseline_test --hub-url ws://127.0.0.1:8080/ws/web --arm --confirm-tether --confirm-independent-cutoff --confirm-channel-order
```

Runner sẽ yêu cầu nhập chính xác `START WALK TEST`. Lệnh được giới hạn ở `vx=0.10`, mặc định 3 giây (tối đa 5 giây); dừng khi telemetry cũ hoặc góc nghiêng vượt ngưỡng mặc định 20°. Sau khi kết thúc, runner gửi `stop_walk` và đợi telemetry xác nhận gait đã dừng. Nếu kết nối hoặc xác nhận dừng thất bại, dùng servo power cutoff độc lập ngay. Log được ghi dưới `logs/robot_tests/`.

Không chạy lệnh có `--arm` khi Calib17 còn được nạp, khi chưa xác nhận an toàn phần cứng, hoặc khi người vận hành không trực tiếp sẵn sàng dừng robot.

---

## 6. Xử lý lỗi thường gặp

| Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `ModuleNotFoundError: No module named 'aiohttp'` khi chạy runner | `.venv` chưa có dependency WebSocket của hub | Kích hoạt đúng `.venv`, rồi chạy `python -m pip install "aiohttp>=3.9,<4"` |
| `OSError: [WinError 4551] An Application Control policy has blocked this file` khi `import mujoco` | Windows Smart App Control chặn `mujoco.dll` chưa ký | Chạy trên **WSL2 (Ubuntu)** hoặc máy Linux, hoặc tắt Smart App Control trên máy dev |
| `ModuleNotFoundError: No module named 'stable_baselines3'` | Chưa kích hoạt đúng `.venv_rl` | Chạy `source .venv_rl/bin/activate` và cài lại `pip install stable-baselines3` |
| Train chậm trên Windows khi tăng `--n-envs` | Windows dùng `DummyVecEnv` thay vì `SubprocVecEnv` | Chuyển sang **WSL2 / Ubuntu** để chạy song song nhiều core CPU |
