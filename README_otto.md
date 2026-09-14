# Otto Humanoid AI

AI-powered humanoid robot (17DOF) using OpenVLA for vision-language-action processing.
Firmware ESP32-S3 + PCA9685 (x2) + MPU6050, kết nối WebSocket với server hub.

## Project Structure

```
robot-graduated-openVLA/
├── features/               # 👈 Toàn bộ code robot (sep khỏi code OpenVLA upstream)
│   ├── firmware/           # Firmware ESP32-S3 (Arduino) + tool sinh config
│   │   ├── Humanoid17/     # Sketch 17DOF: Comms, ServoDriver, MotionPlayer, Sensors, Safety
│   │   └── tools/gen_config.py   # Sinh robot17_config.h + robot17_joints.json từ 1 nguồn
│   ├── configs/            # features/configs/robot_config.yaml (nguồn duy nhất 17DOF)
│   │                        configs/robot17_joints.json (sinh ra, commit theo)
│   ├── server/             # Hub WebSocket (Python) + web panel (index.html)
│   ├── hardware/           # Python-side: esp32/{bridge,servo_ctrl,sensors} + scripts/test_hw.py
│   ├── ai/                 # AI: inference, language (ASR/LLM/TTS), memory, sleep, safety, event_bus
│   ├── simulation/         # MuJoCo env + training scripts (train.py / train_walking.py ...)
│   ├── runner/             # run_robot.py (chạy end-to-end), render_video.py
│   └── tests/              # test_env.py, test_full_cuda.py, test_full_integration.py
├── models/                 # oto_humanoid.xml (tracked) — checkpoints/logs (gitignored)
├── scripts/                # Script OpenVLA upstream (generate/preprocess/pretrain...)
├── docs/                   # protocol.md (giao thức firmware↔hub) — conversation_history.md (gitignored)
└── ...                     # Toàn bộ mã OpenVLA gốc
```

## Development Flow

1. **Config 17DOF** — sửa `features/configs/robot_config.yaml`, chạy:
   `python features/firmware/tools/gen_config.py` → sinh `robot17_config.h` + `robot17_joints.json`
2. **Simulation** — train locomotion/manipulation trong MuJoCo (`features/simulation/train*.py`)
3. **Firmware** — nạp `features/firmware/Humanoid17` lên ESP32-S3, nối board vào hub
4. **AI** — inference/language trên hub qua `features/hardware/esp32/bridge.py`

## Quick Start

```bash
# 1. Sinh cấu hình 17DOF (header firmware + json)
python features/firmware/tools/gen_config.py

# 2. Train trong MuJoCo (cần mujoco, stable-baselines3, torch)
python features/simulation/train.py

# 3. Chạy hub phục vụ web panel + robot (cần aiohttp)
python features/server/hub.py

# 4. Test không cần phần cứng (mô phỏng ESP32 + components)
python features/runner/run_robot.py --test

# 5. Test hardware thật
python features/hardware/scripts/test_hw.py
```

## Hardware Requirements

- ESP32-S3 DevKit (có camera)
- 17x Servo (MG90s / MG996R) + 2x PCA9685 driver board
- MPU6050 IMU (I2C 0x68)
- Raspberry Pi / PC chạy hub + AI
- Pin 2S LiPo (qua GPIO ADC)

## References

- OpenVLA: https://github.com/openvla/openvla
- Otto DIY: https://www.ottodiy.com/
- MuJoCo: https://mujoco.org/