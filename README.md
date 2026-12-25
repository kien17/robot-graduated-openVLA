# RX238 — Robot Humanoid 17DOF điều khiển bằng AI

[**Bắt đầu nhanh**](#bắt-đầu-nhanh) | [**Kiến trúc**](#kiến-trúc-hệ-thống) | [**Cấu trúc thư mục**](#cấu-trúc-thư-mục) | [**Phần cứng**](#phần-cứng-yêu-cầu) | [**Giao thức**](docs/protocol.md) | [**Phân nhánh git**](docs/branches.md) | [**OpenVLA upstream**](docs/OPENVLA_UPSTREAM.md)

**RX238** là robot hình người 17 bậc tự do (DOF) kết hợp **thị giác-ngôn ngữ-hành động (VLA)** để nhận lệnh bằng tiếng nói/văn bản và điều khiển servo theo ý người dùng. Dự án dựa trên codebase **OpenVLA** cho mô hình vision-language-action và **Qwen2.5** cho pipeline ngôn ngữ (ASR → LLM → TTS).

## Đặc tính nổi bật

- **17DOF humanoid** — chân, tay, đầu đầy đủ; 2x PCA9685 driver, 17 servo MG995
- **AI-powered** — OpenVLA (VLA) + Qwen2.5 (LLM), điều khiển bằng lệnh ngôn ngữ tự nhiên
- **Firmware ESP32-S3 bridge-only** — WebSocket client nhẹ, kết nối hub trung tâm
- **Cảm biến MPU6050** — IMU 6 trục (orientation/accel/gyro), phục vụ cân bằng + telemetry
- **MuJoCo simulation** — môi trường ảo để train locomotion (PPO) trước khi chạy thật
- **Web panel** — điều khiển servo, xem telemetry (IMU, pin) từ trình duyệt
- **Memory system** — episodic/semantic/working/procedural + Sleep mode + Safety monitor
- **An toàn** — kill switch, watchdog tự về home, clamp góc, báo lỗi theo giao thức

## Kiến trúc hệ thống

```
[Web browser] ─WS─► [Hub (PC, features/server/hub.py)] ─WS─► [ESP32-S3 bridge-only]
                       ▲                                        │
               (deviceMap, relay)                        2x PCA9685 + 17 MG995
                                                           + MPU6050 + battery
                       │
                  [AI Server]  ──►  OpenVLA (VLA), Qwen2.5 (LLM),
                                    memory, safety, sleep, event_bus
```

- Hub là trung tâm **WebSocket**: ESP32 (robot thật) và robot ảo (khi chưa có phần cứng) kết nối `/ws/robot`, browser kết nối `/ws/web`.
- Giao tiếp theo giao thức JSON chuẩn — xem **`docs/protocol.md`**.

## Cấu trúc thư mục

```
robot-graduated-openVLA/
├── features/               # Toàn bộ code robot (tách khỏi code OpenVLA upstream)
│   ├── firmware/           # Firmware ESP32-S3 (Humanoid17) + tools/gen_config.py
│   ├── configs/            # robot_config.yaml (nguồn duy nhất 17DOF) + robot17_joints.json
│   ├── server/             # Hub WebSocket (Python) + web panel (index.html)
│   ├── hardware/           # Python-side: esp32/{bridge,servo_ctrl,sensors} + scripts/test_hw.py
│   ├── ai/                 # AI: inference, language (ASR/LLM/TTS), memory, sleep, safety
│   ├── simulation/         # MuJoCo env + training scripts (train*.py)
│   ├── runner/             # run_robot.py (end-to-end), render_video.py
│   └── tests/              # test_env.py, test_full_cuda.py, test_full_integration.py
├── models/                 # oto_humanoid.xml (tracked) — checkpoints/logs (gitignored)
├── scripts/                # Script OpenVLA upstream (generate/preprocess/pretrain...)
├── docs/                   # protocol.md, branches.md, OPENVLA_UPSTREAM.md
└── ...                     # Toàn bộ mã OpenVLA gốc
```

> Chi tiết nhiệm vụ từng **nhánh git** (feature/ai, feature/refactor, feature/config, feature/firmware, feature/server, feature/docs, chore/add-gitignore): xem **`docs/branches.md`**.

## Bắt đầu nhanh

```bash
# 1. Sinh cấu hình 17DOF (header firmware + json) từ 1 nguồn duy nhất
python features/firmware/tools/gen_config.py

# 2. Train trong MuJoCo (cần mujoco, stable-baselines3, torch)
python features/simulation/train.py

# 3. Chạy hub phục vụ web panel + robot
python features/server/hub.py

# 4. Test end-to-end không cần phần cứng (mô phỏng ESP32 + các component)
python features/runner/run_robot.py --test

# 5. Test phần cứng thật
python features/hardware/scripts/test_hw.py

# 6. Test view Mujoco RL WALK
python features/simulation/demo_residual_v7.py --viewer --no-rl

#or

 python features/simulation/demo_residual_v9.py --viewer --steps 2000 --speed 0.25
```

Chạy mọi lệnh từ **thư mục gốc** repo.

## Phần cứng yêu cầu

- ESP32-S3 DevKit (có camera)
- 17x Servo MG995 + 2x PCA9685 driver board
- MPU6050 IMU (I2C 0x68)
- Pin 6S Ls18650 (giám sát qua GPIO ADC)
- PC / Raspberry Pi chạy hub + AI server

## Tài liệu liên quan

- **Giao thức** firmware ↔ hub ↔ web: `docs/protocol.md`
- **Bản đồ nhánh** git và quy trình phát triển: `docs/branches.md`
- **Readme OpenVLA gốc** (cách train/fine-tune VLA): `docs/OPENVLA_UPSTREAM.md`

## Ghi công

Dự án được xây dựng dựa trên:

- [OpenVLA: An Open-Source Vision-Language-Action Model](https://github.com/openvla/openvla) — arXiv [2406.09246](https://arxiv.org/abs/2406.09246)
- [Otto DIY](https://www.ottodiy.com/) — nguồn cảm hứng humanoid DIY
- [MuJoCo](https://mujoco.org/) — môi trường vật lý mô phỏng
- [QVLA: Not All Channels Are Equal in Vision-Language-Action Model's Quantization](https://github.com/AutoLab-SAI-SJTU/QVLA) — arXiv [2602.03782](https://arxiv.org/abs/2602.03782)