# Protocol v1 — Robot 17DOF ↔ Hub ↔ Web

Định nghĩa giao thức JSON duy nhất cho hệ thống. Mọi thành phần (firmware ESP32,
`features/server/hub.py`, `features/hardware/esp32/bridge.py`, web panel) PHẢI dùng đúng các message này.

## Kiến trúc kết nối

```
[Web browser] ─WS─► [Hub (PC, features/server/hub.py)] ─WS─► [ESP32-S3 bridge-only]
                      ▲                                │
                    tap tat ca                         2x PCA9685 + 17 MG995
                    (deviceMap)                        + MPU6050 + battery
```

- ESP32 là **WebSocket client** chủ động kết nối tới hub (`ws://<hub_ip>:<hub_port>/ws/robot`).
- Browser là **WebSocket client** kết nối tới `/ws/web`.
- Hub **relay** thông điệp giữa các client (deviceMap theo ý tưởng `WebControl/Server.ino`).

## Quy ước chung

- Mọi message là **một JSON object** (UTF-8), dùng style snake_case.
- `type` là trường bắt buộc định nghĩa loại message.
- Trường `angles` luôn là **mảng 17 phần tử** (radian), thứ tự = thứ tự joint trong
  `features/configs/robot_config.yaml` (cũng là index C header `features/firmware/Humanoid17/robot17_config.h`).
- Giá trị góc được **clamp** về `[min, max]` của từng joint khi nhận.

## Joint order (index 0..16)

| idx | name | board | channel |
|---|---|---|---|
| 0 | left_ankle_pitch | 1 | 0 |
| 1 | right_ankle_pitch | 1 | 1 |
| 2 | left_knee_pitch | 1 | 2 |
| 3 | right_knee_pitch | 1 | 3 |
| 4 | left_hip_pitch | 1 | 4 |
| 5 | right_hip_pitch | 1 | 5 |
| 6 | left_hip_roll | 1 | 6 |
| 7 | right_hip_roll | 1 | 7 |
| 8 | left_shoulder_pitch | 1 | 8 |
| 9 | right_shoulder_pitch | 1 | 9 |
| 10 | left_elbow_pitch | 1 | 10 |
| 11 | right_elbow_pitch | 1 | 11 |
| 12 | left_wrist_pitch | 1 | 12 |
| 13 | right_wrist_pitch | 1 | 13 |
| 14 | left_hip_yaw | 1 | 14 |
| 15 | right_hip_yaw | 1 | 15 |
| 16 | neck_yaw | 2 | 0 |

## Điều khiển (Browser/Server → ESP32)

### set_joints — đặt mục tiêu góc cho 1 hoặc nhiều joint

```json
{
  "type": "set_joints",
  "angles": [0.0, 0.0, ...],        // mảng 17 phần tử radian (bat buoc du 17)
  "speed": 0.5                       // tocs do max rad/s (0..max_speed); tuy chon
}
```

### motion — phát preset có sẵn trên ESP32 (MotionPlayer)

```json
{ "type": "motion", "name": "wave" }
```

### home — về vị trí home

```json
{ "type": "home" }
```

### stop — dừng mọi chuyển động (ESP32 ngừng nội suy)

```json
{ "type": "stop" }
```

### task — lệnh ngôn ngữ cho AI server (browser → hub → pipeline Qwen/OpenVLA)

```json
{ "type": "task", "instruction": "pick up the red cup" }
```

### config — yêu cầu ESP32 gửi cấu hình đang chạy

```json
{ "type": "config" }
```

## Telemetry (ESP32 → Hub → Web)

### sensor — báo cảm biến định kỳ (mặc định 10 Hz, xem `protocol.sensor_report_hz`)

```json
{
  "type": "sensor",
  "timestamp": 1710000000.123,
  "angles_ref":  [0.0, 0.0, ...],    // goc thuc te dang giu (17 radian)
  "imu": {
    "orientation": [1.0, 0.0, 0.0, 0.0],  // quaternion [w,x,y,z]
    "accel":       [0.0, 0.0, 9.8],       // m/s^2
    "gyro":        [0.0, 0.0, 0.0]        // rad/s
  },
  "battery": 7.4                        // volt
}
```

### status — trạng thái tổng (gửi khi kết nối/ngắt kết nối và mỗi `heartbeat_interval`)

```json
{
  "type": "status",
  "state": "ready",                   // boot | ready | homing | running | stopped | error
  "wifi_rssi": -45,
  "uptime": 12.5,
  "hub_connected": true
}
```

### config_resp — trả lời lệnh `config`

```json
{
  "type": "config_resp",
  "dof": 17,
  "pwm_frequency": 60,
  "pulse_min": 125,
  "pulse_max": 625,
  "joints": [ { "name": "left_ankle_pitch", "min": -0.5, "max": 0.5, "home": 0.0 }, ... ]
}
```

### error — báo lỗi

```json
{ "type": "error", "code": "invalid_motion", "message": "Unknown motion 'foo'" }
```

## Hub (routing)

- Hub giữ registry `deviceMap` như: `robot` (1 ESP32) và `web` (nhiều browser).
- Message từ browser có `type` thuộc nhóm control (`set_joints`, `motion`, `home`,
  `stop`, `task`, `config`) → hub relay thẳng tới ESP32 **as-is**.
- Để broadcast tới mọi web client (telemetry), hub thêm trường `"peer": "robot"` hoặc
  `"peer": "web-A"` tùy nguồn gốc, và PHẢI loại bỏ field `"to"` nếu có.
- Option: client gửi `{ "type": "set_joints", ..., "to": "robot" }` để hub bỏ qua
  field `to` rồi relay tiếp.

## An toàn

- ESP32: nếu **không nhận được message nào** trong `hardware.esp32.watchdog_timeout`
  giây → tự động về home (hoặc `stop` nếu đang trong motion) và báo `status`.
- ESP32 ưu tiên xử lý `home`/`stop` ngay lập tức, không qua hàng đợi nội suy dài.
- Mọi giá trị góc quá `[min,max]` bị clamp; nếu lệch quá 10 rad → coi như dữ liệu
  lỗi, bỏ qua và báo `error`.

---

## Camera FPV Stream (ESP32-S3 CAM ↔ Hub ↔ AI/Web)

Nhằm phục vụ trực tiếp cho mô hình **NaVILA (Vision-Language-Action)** và quan sát FPV từ xa:

### 1. WebSocket Endpoint: `/ws/camera`
- **Publisher (ESP32-S3 CAM):**
  - Kết nối tới `ws://<hub_ip>:<hub_port>/ws/camera`
  - Gửi các khung hình nén JPEG nhị phân liên tục (`WSMsgType.BINARY`).
  - Sử dụng lệnh `webSocket.sendBIN(fb->buf, fb->len)` từ thư viện `arduinoWebSockets`.
- **Subscriber (AI / Client nhận luồng):**
  - Kết nối tới `ws://<hub_ip>:<hub_port>/ws/camera?role=subscriber`
  - Nhận ngay các frame binary bytes khi có frame mới được gửi từ ESP32-S3.

### 2. HTTP Streaming & Snapshot Endpoints:
- `GET /cam/stream`: Luồng HTTP MJPEG (`multipart/x-mixed-replace; boundary=frame`) xem trực tiếp mượt mà trên Browser và OpenCV `cv2.VideoCapture("http://<hub_ip>:8080/cam/stream")`.
- `GET /cam/latest.jpg`: Tải 1 ảnh tĩnh JPEG mới nhất (tiện dụng cho NaVILA hoặc script phân tích thị giác).
- `GET /cam/status`: Trả về JSON trạng thái:
  ```json
  {
    "connected": true,
    "publishers_count": 1,
    "subscribers_count": 0,
    "fps": 18.5,
    "frame_count": 340,
    "last_frame_size_bytes": 14250,
    "last_seen_sec_ago": 0.05
  }
  ```
