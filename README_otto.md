# Otto Humanoid AI

AI-powered humanoid robot using OpenVLA for vision-language-action processing.

## Project Structure

```
otto-humanoid-ai/
├── simulation/           # MuJoCo simulation
│   ├── environments/     # Robot environment definitions
│   ├── configs/          # Training configurations
│   └── train.py         # Training entry point
├── hardware/             # ESP32 and robot hardware
│   ├── esp32/           # ESP32 firmware
│   └── scripts/         # Hardware test scripts
├── ai/                   # AI models and inference
│   ├── models/          # OpenVLA and language models
│   ├── training/        # Fine-tuning scripts
│   ├── inference/       # Real-time inference
│   └── memory/          # Memory system
├── models/               # Saved model checkpoints
├── scripts/              # Utility scripts
├── tests/                # Unit tests
└── ideas.md             # Project ideas and design
```

## Development Flow

1. **Phase 1: Code Model** - Define robot model, write simulation environment
2. **Phase 2: Train** - Train locomotion and manipulation in MuJoCo
3. **Phase 3: Hardware** - Setup ESP32, connect sensors
4. **Phase 4: AI Integration** - Integrate OpenVLA, language pipeline

## Quick Start

```bash
# Install dependencies
pip install mujoco stable-baselines3 torch

# Run simulation
python simulation/train.py

# Test hardware
python hardware/scripts/test_servos.py
```

## Hardware Requirements

- ESP32 DevKit ($5)
- Servos (MG90s or MG996R)
- Camera (ESP32-CAM or USB)
- Microphone (INMP441)
- Raspberry Pi 5 (optional)

## References

- OpenVLA: https://github.com/openvla/openvla
- Otto DIY: https://www.ottodiy.com/
- MuJoCo: https://mujoco.org/
