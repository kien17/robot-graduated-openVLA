# Firmware ESP32-S3

Hai firmware dùng chung **ESP32-S3 WROOM** và mapping 17DOF (xem `features/configs/`):

| Firmware | Vai trò |
|---|---|
| `Humanoid17/` | Bridge chính của robot: WebSocket client, điều khiển servo theo lệnh từ hub PC |
| `Calib17/` | Công cụ hiệu chỉnh (calibration) từng khớp 17DOF qua web, không cần PC/router |

## Calib17 — Hiệu chỉnh khớp

**Chức năng:** SoftAP + web mini (`http://192.168.4.1`) cho phép sweep từng kênh, nudge,
đặt `pulse_home/min/max`, tidy theo nhãn, lưu vào NVS, xuất JSON về
`features/configs/calib/robot17_calib.json`.

### Thư viện cần cài (Arduino Library Manager)

- `Adafruit PWM Servo Driver Library`
- `Adafruit BusIO` (phụ thuộc của thư viện trên)
- `Adafruit Unified Sensor` + `Adafruit MPU6050` (chỉ khi build kèm pose-test IMU)
- `ArduinoJson` (v6)

Cài core **esp32** bản 3.x qua Boards Manager (`https://espressif.github.io/arduino-esp32/package_esp32_index.json`).

### Minh hoạ chân cắm chính

- I2C: `SDA GPIO1`, `SCL GPIO2` — PCA9685 `0x40` (16 kênh MG995) + MPU6050 `0x68`
- **Cổ MG90**: LEDC trực tiếp `GPIO18`
- **Vai phải (index 9)**: LEDC trực tiếp `GPIO9` (bypass kênh 9 PCA9685 bị hỏng phần cứng trên một mạch cũ — xem `config_pins.h`)
- Kill switch: `GPIO4` (active-low, nối GND = đứng im)
- SoftAP: SSID `OttoAI-Calib`, pass `otto1234`

### Nạp firmware

Với script tiện ích (tự tìm `arduino-cli`, tự dò COM ESP32-S3):

```powershell
# Mỗi cổng cắm khác nhau thường đổi COM khác — script tự dò
powershell -ExecutionPolicy Bypass -File .\features\firmware\tools\flash-calib17.ps1

# Cắm nhiều ESP cùng lúc thì truyền tay cổng
powershell -ExecutionPolicy Bypass -File .\features\firmware\tools\flash-calib17.ps1 -Port COM7
```

Hoặc trực tiếp bằng `arduino-cli` (dùng `config-file` vì môi trường `Arduino15` đặt trên ổ `D:`):

```powershell
arduino-cli --config-file .\features\firmware\tools\arduino-cli.yaml compile --fqbn esp32:esp32:esp32s3 .\features\firmware\Calib17
arduino-cli --config-file .\features\firmware\tools\arduino-cli.yaml upload -p COM7 --fqbn esp32:esp32:esp32s3 .\features\firmware\Calib17
```

### Sử dụng

1. Cấp nguồn robot (servo 5V — nguồn đủ dòng, GND chung với ESP32).
2. Kết nối WiFi `OttoAI-Calib` → mở `http://192.168.4.1`.
3. Chọn từng khớp, sweep/nudge tìm giới hạn, đặt HOME.
4. Nhấn **Export JSON** → lưu giá trị vào `features/configs/calib/robot17_calib.json`.

> Lưu ý: kênh 9 (vai phải) bị clamp cứng `200–520` trong `config_pins.h` để tránh servo
> văng ra ngoài cơ cấu — muốn nới rộng biên, sửa `PWM_SAFE_CH9_MIN/MAX` rồi nạp lại.