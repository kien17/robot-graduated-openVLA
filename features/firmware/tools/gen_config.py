"""
gen_config.py — Sinh cau hinh 17DOF tu 1 nguon duy nhat features/configs/robot_config.yaml.

Output:
  - features/firmware/Humanoid17/robot17_config.h  (header C cho firmware ESP32)
  - features/configs/robot17_joints.json           (JSON cho Python/tooling)

Chay: python features/firmware/tools/gen_config.py
"""

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "features" / "configs" / "robot_config.yaml"
HEADER_PATH = REPO_ROOT / "features" / "firmware" / "Humanoid17" / "robot17_config.h"
JSON_PATH = REPO_ROOT / "features" / "configs" / "robot17_joints.json"

EXPECTED_DOF = 17
RAD2DEG = 180.0 / math.pi


def load_config() -> dict:
    import yaml

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_joints(joints: list) -> None:
    if len(joints) != EXPECTED_DOF:
        sys.exit(f"LOI: config co {len(joints)} joints, mong doi {EXPECTED_DOF}")

    names: dict = {}
    slots: set = set()
    for j in joints:
        name, board, channel = j["name"], int(j["board"]), int(j["channel"])
        if name in names:
            sys.exit(f"LOI: trung ten joint '{name}'")
        names[name] = True
        if not 1 <= board <= 2:
            sys.exit(f"LOI: '{name}' board phai la 1 hoac 2")
        if not 0 <= channel <= 15:
            sys.exit(f"LOI: '{name}' channel phai 0-15")
        slot = (board, channel)
        if slot in slots:
            sys.exit(f"LOI: trung (board={board}, channel={channel}) tai '{name}'")
        slots.add(slot)
        for key in ("min", "max", "home"):
            if key not in j:
                sys.exit(f"LOI: '{name}' thieu key '{key}'")
        if float(j["min"]) > float(j["max"]):
            sys.exit(f"LOI: '{name}' min > max")


def deg(rad: float, ndigits: int = 2) -> float:
    return round(rad * RAD2DEG, ndigits)


def joint_lines(joints: list) -> str:
    lines = []
    for i, j in enumerate(joints):
        lines.append(
            f"    // index {i}: {j['name']} (board{j['board']} ch{j['channel']})\n"
            f"    {{ \"{j['name']}\", {j['board']}, {j['channel']}, "
            f"{deg(j['min'])}, {deg(j['max'])}, {deg(j['home'])}, "
            f"{j.get('direction', 1)}, {deg(j.get('offset', 0.0))} }},"
        )
    return "\n".join(lines)


def generate_header(joints: list) -> str:
    pwm_freq = 60
    pulse_min = 125
    pulse_max = 625
    max_speed_dps = round(2.0 * RAD2DEG, 2)

    return f"""// AUTO-GENERATED — KHONG SUA TAY.
// Sinh boi features/firmware/tools/gen_config.py tu features/configs/robot_config.yaml.
#ifndef ROBOT17_CONFIG_H
#define ROBOT17_CONFIG_H

#include <string.h>

#define ROBOT17_NUM_JOINTS {EXPECTED_DOF}
#define ROBOT17_PWM_FREQ {pwm_freq}
#define ROBOT17_PULSE_MIN {pulse_min}
#define ROBOT17_PULSE_MAX {pulse_max}
#define ROBOT17_MAX_SPEED_DPS {max_speed_dps}f  // 2.0 rad/s -> deg/s

typedef struct {{
  const char* name;
  uint8_t board;      // 1 hoac 2 -> PCA9685 0x40 / 0x41
  uint8_t channel;    // kenh OUT 0-15
  float min_deg;      // goc min (do)
  float max_deg;      // goc max (do)
  float home_deg;     // goc home (do)
  int8_t direction;   // 1 hoac -1 (dao chieu)
  float offset_deg;   // hieu chinh (do)
}} robot17_joint_t;

static const robot17_joint_t kRobot17Joints[ROBOT17_NUM_JOINTS] = {{
{joint_lines(joints)}
}};

static int robot17_index_of(const char* name) {{
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {{
    if (strcmp(kRobot17Joints[i].name, name) == 0) return i;
  }}
  return -1;
}}

#endif  // ROBOT17_CONFIG_H
"""


def main() -> None:
    config = load_config()
    joints = config["hardware"]["servos"]["joints"]
    validate_joints(joints)

    HEADER_PATH.parent.mkdir(parents=True, exist_ok=True)
    HEADER_PATH.write_text(generate_header(joints), encoding="utf-8")

    payload = {
        "dof": len(joints),
        "pwm_frequency": config["hardware"]["servos"]["pwm_frequency"],
        "pulse_min": config["hardware"]["servos"]["pulse_min"],
        "pulse_max": config["hardware"]["servos"]["pulse_max"],
        "joints": [
            {
                "name": j["name"],
                "board": j["board"],
                "channel": j["channel"],
                "min": j["min"],
                "max": j["max"],
                "home": j["home"],
                "direction": j.get("direction", 1),
                "offset": j.get("offset", 0.0),
            }
            for j in joints
        ],
    }
    JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Sinh {HEADER_PATH.relative_to(REPO_ROOT)}")
    print(f"[OK] Sinh {JSON_PATH.relative_to(REPO_ROOT)}")
    print(f"[OK] {len(joints)} joints xac thuc hop le")
    for j in joints:
        print(f"  - {j['name']}: board{j['board']} ch{j['channel']}")


if __name__ == "__main__":
    main()