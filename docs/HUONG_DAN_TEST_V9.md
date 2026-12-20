# Hướng dẫn nạp & test RX238 bản `v9` (Production Brain-2) trên robot thật

> **Bản `v9` gồm những gì:**
> - **Hình học in 3D chuẩn thực tế:** **1.80 kg** (thân+đầu 1.00 kg, tay 0.15 kg×2, chân 0.25 kg×2), gối chữ `>` cố định **90°**, háng dạng ngang **45°/bên**, MPU6050 đáy lưng `(-30, 0, 0)`, mở khóa hành trình `ankle_pitch [-45°, +50°]`.
> - **Dáng đi khuỵu sâu ưu tiên an toàn:** `crouch_knee = 0.66 rad ≈ 38°`, `crouch_ankle = 0.363 rad`, `crouch_hip = 0.297 rad` — hạ thấp trọng tâm rõ rệt, giảm rung lắc thân xuống còn `roll ≤ 4.0°`, `pitch ≤ 3.5°`.
> - **Virtual Encoder (51-dim) đồng bộ 1:1 giữa Sim & ESP32-S3:** Giả lập vị trí góc thực $\hat{q}$ và vận tốc $\hat{\dot{q}}$ của 10 khớp chân (`delay=2 bước`, $\tau=0.055\text{ s}$, $v_{\max}=3.5\text{ rad/s}$) ngay trong RAM ESP32-S3, kết hợp IMU thật để mạng RL nhận biết trễ servo/kẹt chân mà không cần phần cứng encoder.
> - **Đa lệnh (Multi-command):** Đã train với đứng yên (`vx=0, wz=0`), đi thẳng (`vx≈0.10`), và rẽ trái/phải (`wz=±0.15..0.40`), sẵn sàng làm "Bộ não thứ 2" cho NaVILA.
> - **Tự đứng thẳng về `HOME` khi `STOP`:** Khi bấm `STOP & Đứng lên HOME`, robot mượt mà duỗi chân về `0 rad` trong **0.8 giây** giúp servo gối/cổ chân MG995 nghỉ mát không bị nóng khi đứng chờ.
> - **Kết quả train `v9` (`best_model`, score `611.01` vs Baseline `589.65`):**
>   - Nominal: `500/500 bước`, **`0%` ngã**, `dx = +0.481 m / 10s`
>   - Stress (full DR + đẩy nhiễu): `500/500 bước`, **`0%` ngã**, `dx = +0.408 m / 10s` *(Baseline bị ngã 33% và chỉ đi được +0.336 m)*
> - Trọng số `v9` (`51-dim`) đã nhúng sẵn vào `features/firmware/Calib17/rl_policy_weights.h`, chạy **100% cục bộ 50 Hz trên ESP32-S3** (không cần laptop làm server).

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

Kéo xuống card **`Walk CPG / Residual RL v9 (51-dim Virtual Encoder) & Pose Test (50Hz)`**:

1. **Bấm `1. Test Khuỵu`:**
   - Kỳ vọng: hai đầu gối khuỵu sâu (~38°), cổ chân gập theo để hai bàn chân giữ phẳng song song sàn.
   - *Nếu khớp nào đi ngược chiều:* bấm nút **`+/-` đảo dấu khớp đó** ở ngay bên dưới card rồi bấm lại `1. Test Khuỵu`.
   - *Nếu ở `HOME` robot đã khuỵu sẵn nên thành ra khuỵu quá sâu:* chỉnh ô **`crouch_trim`** (ví dụ `-0.15` hoặc `-0.20` để bớt khuỵu) → bấm **Áp dụng trim**.
   - Bấm **`STOP & Đứng lên HOME`** để kiểm tra robot tự duỗi mượt về đứng thẳng `HOME` trong 0.8 giây.
2. **Bấm `2. Nghiêng Trái` và `4. Nghiêng Phải`:**
   - Kỳ vọng: thân dịch trọng tâm đúng sang chân trái / chân phải. Nếu ngược bên → đảo dấu khớp `0, 1` (`ankle_roll`) hoặc `14, 15` (`hip_yaw`).
3. **Bấm `3. Nhấc Phải` và `5. Nhấc Trái`:**
   - Kỳ vọng: robot nghiêng sang chân trụ và nhấc đúng chân còn lại lên khỏi sàn.
4. **Kiểm tra chiều IMU:**
   - Nghiêng nhẹ robot chúi về trước / sang bên — nếu phản xạ bù bị đẩy ngã thêm thay vì chống lại, bấm **Đảo IMU Pitch** hoặc **Đảo IMU Roll**.
5. **Cho robot bước thật:**
   - Bấm **`STOP & Đứng lên HOME`** → đặt robot xuống mặt phẳng (giữ hờ dây bảo hiểm).
   - Bấm **`Walk CPG (Baseline)`** với `vx = 0.10, wz = 0.0` để test dáng đi nền trước.
   - Bấm **`STOP & Đứng lên HOME`**, sau đó bấm **`Walk CPG + RL (v9)`** để test giữ thăng bằng với Virtual Encoder!
   - Có thể thử thêm đứng giữ thăng bằng (`vx = 0.0, wz = 0.0`) hoặc rẽ (`vx = 0.08, wz = 0.25` / `-0.25`).
   - *(Cần dừng khẩn cấp ngay lập tức tại chỗ thì bấm nút **STOP** đỏ ở thanh trên cùng hoặc **KILL**.)*

> **Lưu ý:** Các nút đảo dấu `joint_dir` / `crouch_trim` / `IMU dir` trên Web là chỉnh nóng trong RAM (tắt nguồn sẽ reset). Khi test tìm ra bộ dấu đúng 100%, **chụp lại màn hình card Walk** gửi lại nhóm để chốt cứng vào code!

---

## 5. (Tùy chọn) Xem demo 3D `v9` trong mô phỏng MuJoCo trên PC

- Trên máy **Windows / Linux có màn hình & MuJoCo**:
  ```bash
  python features/simulation/demo_residual_v7.py --model models/checkpoints_rx238_residual_v9/best_model.zip --viewer --stress --steps 2000
  ```
- Trên **WSL Ubuntu (laptop dev)**:
  ```powershell
  wsl -d rx238-ubuntu -- bash -lc "cd /mnt/d/Research/robot-graduated-openVLA && LIBGL_ALWAYS_SOFTWARE=1 ~/venv/bin/python features/simulation/demo_residual_v7.py --model models/checkpoints_rx238_residual_v9/best_model.zip --viewer --stress --steps 2000"
  ```
