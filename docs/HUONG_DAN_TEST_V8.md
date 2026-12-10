# Hướng dẫn nạp & test RX238 bản `v8` trên robot thật (Calib17 + ESP32-S3)

> **Bản `v8` gồm những gì:**
> - Hình học in 3D chuẩn thực tế: **1.80 kg**, gối chữ `>` cố định **90°**, háng dạng ngang **45°/bên**, MPU6050 sau lưng `(-30, 0, 0)`.
> - Dáng đi hạ trọng tâm (`crouch_knee = 0.50 rad ≈ 29°`), mạng Residual PPO **`v8` (`best_model`, score `615.86`, `0%` ngã cả nominal & stress, `dx = +0.507 m / 10s`)** đã nhúng sẵn vào `features/firmware/Calib17/rl_policy_weights.h`.
> - Chạy **100% cục bộ 50 Hz trên ESP32-S3** — **không cần laptop làm server**, chỉ cần điện thoại bắt WiFi để bấm nút.

---

## 1. Kéo code mới nhất

```bash
git pull
```

---

## 2. Nạp firmware `Calib17` lên ESP32-S3 bằng Arduino IDE

1. Mở **`features/firmware/Calib17/Calib17.ino`** trong Arduino IDE.
2. Đảm bảo đã cài đủ **3 thư viện** (Library Manager):
   - `Adafruit PWM Servo Driver Library` *(kèm `Adafruit BusIO`)*
   - `ArduinoJson` — **đúng phiên bản `6.21.5`** *(không dùng v7)*
   - `WebSockets` *(tác giả Markus Sattler)*
3. Cấu hình **`Tools`** cho board Freenove ESP32-S3 CAM:
   - **Board:** `ESP32S3 Dev Module`
   - **USB CDC On Boot:** `Enabled`
   - **PSRAM:** `OPI PSRAM`
   - **Partition Scheme:** `Huge APP (3MB No OTA/1MB SPIFFS)`
   - **Port:** chọn cổng `COM` của ESP32-S3
4. Bấm **Upload (→)**.

---

## 3. Kiểm tra nhanh HOME & nguồn trước khi test

1. Cấp nguồn **UBEC 5V/6V dòng lớn (10–15A)** cho 16 servo MG995 (đảm bảo đế bàn chân đã dán lớp cao su chống trượt).
2. Kết nối điện thoại/PC vào WiFi **`OttoAI-Calib`** (mật khẩu: **`otto1234`**) → mở trình duyệt vào **`http://192.168.4.1`**.
3. Kiểm tra thanh trạng thái trên cùng: **`PCA ●` xanh, `MPU ●` xanh, `KILL ●` xanh**.
4. Kiểm tra khớp **index 2 — `Cổ trên chân trái` (`ankle_pitch_left`)**: đảm bảo `HOME = 365` (nếu trong NVS đang là `335`, kéo về **`365`** → bấm **Set HOME** → bấm **SAVE (NVS)**).

---

## 4. Quy trình 5 bước test an toàn trên robot thật

> **BẮT BUỘC giữ hờ dây bảo hiểm / giá đỡ khi test lần đầu!**

Kéo xuống card **`Walk CPG / Residual RL v7 & Pose Test (50Hz)`** (đã nhúng trọng số `v8`):

1. **Bấm `1. Test Khuỵu`:**
   - Kỳ vọng: hai đầu gối cùng khuỵu nhẹ về trước, hai bàn chân giữ phẳng song song sàn.
   - *Nếu khớp nào đi ngược chiều:* bấm nút **`+/-` đảo dấu khớp đó** ở ngay bên dưới card rồi bấm lại `1. Test Khuỵu`.
   - *Nếu ở `HOME` robot đã khuỵu sẵn quá nhiều (hoặc quá ít):* chỉnh ô **`crouch_trim`** (ví dụ `-0.15` để bớt khuỵu, `+0.10` để khuỵu thêm) → bấm **Áp dụng trim**.
2. **Bấm `2. Nghiêng Trái` và `4. Nghiêng Phải`:**
   - Kỳ vọng: thân dịch trọng tâm đúng sang chân trái / chân phải. Nếu ngược bên → đảo dấu khớp `0, 1` (`ankle_roll`) hoặc `14, 15` (`hip_yaw`).
3. **Bấm `3. Nhấc Phải` và `5. Nhấc Trái`:**
   - Kỳ vọng: robot nghiêng sang chân trụ và nhấc đúng chân còn lại lên khỏi sàn.
4. **Kiểm tra chiều IMU:**
   - Nghiêng nhẹ robot chúi về trước / sang bên — nếu phản xạ bù bị đẩy ngã thêm thay vì chống lại, bấm **Đảo IMU Pitch** hoặc **Đảo IMU Roll**.
5. **Cho robot bước thật:**
   - Bấm **`STOP WALK/POSE`** → đặt robot xuống mặt phẳng (giữ hờ dây bảo hiểm).
   - Bấm **`Walk CPG (Baseline)`** với `vx = 0.10` để test dáng đi nền trước.
   - Bấm **`STOP WALK/POSE`**, sau đó bấm **`Walk CPG + RL (v7)`** *(chạy trọng số **`v8`** mới nhất)* để so sánh độ giữ thăng bằng!

> **Lưu ý:** Hiện tại các nút đảo dấu `joint_dir` / `crouch_trim` / `IMU dir` trên Web là chỉnh nóng trong RAM (tắt nguồn sẽ reset về mặc định). Khi test tìm ra bộ dấu đúng 100%, **chụp lại màn hình card Walk** gửi lại nhóm để chốt cứng vào code!

---

## 5. (Tùy chọn) Xem demo 3D `v8` trong mô phỏng MuJoCo trên PC

- Trên máy **Windows / Linux có màn hình & MuJoCo**:
  ```bash
  python features/simulation/demo_residual_v7.py --model models/checkpoints_rx238_residual_v8/best_model.zip --viewer --stress --steps 2000
  ```
- Trên **WSL Ubuntu (laptop dev)**:
  ```powershell
  wsl -d rx238-ubuntu -- bash -lc "cd /mnt/d/Research/robot-graduated-openVLA && LIBGL_ALWAYS_SOFTWARE=1 ~/venv/bin/python features/simulation/demo_residual_v7.py --model models/checkpoints_rx238_residual_v8/best_model.zip --viewer --stress --steps 2000"
  ```
