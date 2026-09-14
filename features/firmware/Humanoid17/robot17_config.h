// AUTO-GENERATED — KHONG SUA TAY.
// Sinh boi features/firmware/tools/gen_config.py tu features/configs/robot_config.yaml.
#ifndef ROBOT17_CONFIG_H
#define ROBOT17_CONFIG_H

#include <string.h>

#define ROBOT17_NUM_JOINTS 17
#define ROBOT17_PWM_FREQ 60
#define ROBOT17_PULSE_MIN 125
#define ROBOT17_PULSE_MAX 625
#define ROBOT17_MAX_SPEED_DPS 114.59f  // 2.0 rad/s -> deg/s

typedef struct {
  const char* name;
  uint8_t board;      // 1 hoac 2 -> PCA9685 0x40 / 0x41
  uint8_t channel;    // kenh OUT 0-15
  float min_deg;      // goc min (do)
  float max_deg;      // goc max (do)
  float home_deg;     // goc home (do)
  int8_t direction;   // 1 hoac -1 (dao chieu)
  float offset_deg;   // hieu chinh (do)
} robot17_joint_t;

static const robot17_joint_t kRobot17Joints[ROBOT17_NUM_JOINTS] = {
    // index 0: left_ankle_pitch (board1 ch0)
    { "left_ankle_pitch", 1, 0, -28.65, 28.65, 0.0, 1, 0.0 },
    // index 1: right_ankle_pitch (board1 ch1)
    { "right_ankle_pitch", 1, 1, -28.65, 28.65, 0.0, 1, 0.0 },
    // index 2: left_knee_pitch (board1 ch2)
    { "left_knee_pitch", 1, 2, -143.24, 0.0, 0.0, 1, 0.0 },
    // index 3: right_knee_pitch (board1 ch3)
    { "right_knee_pitch", 1, 3, -143.24, 0.0, 0.0, 1, 0.0 },
    // index 4: left_hip_pitch (board1 ch4)
    { "left_hip_pitch", 1, 4, -85.94, 28.65, 0.0, 1, 0.0 },
    // index 5: right_hip_pitch (board1 ch5)
    { "right_hip_pitch", 1, 5, -85.94, 28.65, 0.0, 1, 0.0 },
    // index 6: left_hip_roll (board1 ch6)
    { "left_hip_roll", 1, 6, -28.65, 28.65, 0.0, 1, 0.0 },
    // index 7: right_hip_roll (board1 ch7)
    { "right_hip_roll", 1, 7, -28.65, 28.65, 0.0, 1, 0.0 },
    // index 8: left_shoulder_pitch (board1 ch8)
    { "left_shoulder_pitch", 1, 8, -85.94, 85.94, 0.0, 1, 0.0 },
    // index 9: right_shoulder_pitch (board1 ch9)
    { "right_shoulder_pitch", 1, 9, -85.94, 85.94, 0.0, 1, 0.0 },
    // index 10: left_elbow_pitch (board1 ch10)
    { "left_elbow_pitch", 1, 10, 0.0, 143.24, 0.0, 1, 0.0 },
    // index 11: right_elbow_pitch (board1 ch11)
    { "right_elbow_pitch", 1, 11, 0.0, 143.24, 0.0, 1, 0.0 },
    // index 12: left_wrist_pitch (board1 ch12)
    { "left_wrist_pitch", 1, 12, -45.84, 45.84, 0.0, 1, 0.0 },
    // index 13: right_wrist_pitch (board1 ch13)
    { "right_wrist_pitch", 1, 13, -45.84, 45.84, 0.0, 1, 0.0 },
    // index 14: left_hip_yaw (board1 ch14)
    { "left_hip_yaw", 1, 14, -28.65, 28.65, 0.0, 1, 0.0 },
    // index 15: right_hip_yaw (board1 ch15)
    { "right_hip_yaw", 1, 15, -28.65, 28.65, 0.0, 1, 0.0 },
    // index 16: neck_yaw (board2 ch0)
    { "neck_yaw", 2, 0, -28.65, 28.65, 0.0, 1, 0.0 },
};

static int robot17_index_of(const char* name) {
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    if (strcmp(kRobot17Joints[i].name, name) == 0) return i;
  }
  return -1;
}

#endif  // ROBOT17_CONFIG_H
