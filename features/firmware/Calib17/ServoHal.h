#ifndef CALIB17_SERVO_HAL_H
#define CALIB17_SERVO_HAL_H

#include <Arduino.h>
#include <Adafruit_PWMServoDriver.h>
#include "motion_types.h"
#include "CalibStorage.h"

#define INT_SPEED_TICK 8  // max tick / chu ky 20ms (toc do noi suy)

struct ServoSnapshot {
  uint16_t cur[NUM_CH];
  uint16_t tgt[NUM_CH];
  bool sweep_active;
};

class ServoHal {
 public:
  ServoHal();

  bool begin(SemaphoreHandle_t i2c_mutex, CalibStorage* storage);

  // Dieu khien xung / goc
  static uint16_t angleToPulse(int angle_deg);
  void setTargetPulse(int idx, uint16_t pulse);
  void adjustFirst16Degrees(int degrees, bool from_home);
  // applyPoseRad: dung cho MotionEngine/BalanceController (goc "sim" + kSimSign).
  void applyPoseRad(const float* rad_angles);
  // applyRawRad: dung cho RL/CPG da xuat dung truc MJCF (khong nhan kSimSign).
  // dir_override[i] = +1/-1 de dao chieu phan cung tung khop; nullptr => mac dinh +1.
  void applyRawRad(const float* rad_angles, const int8_t* dir_override = nullptr);
  void resetToHome();
  void stopAll();

  // Sweep tu dong
  void startSweep(int ch, int to_pulse, int step, uint32_t hold_ms);

  // Vong lap 50Hz (goi tu taskServo tren Core 1)
  void tick(uint32_t now_ms, bool kill_active);

  // Doc trang thai an toan cho Web / MotionEngine
  uint16_t getTargetPulse(int idx) const;
  bool allReached() const;
  ServoSnapshot snapshot() const;
  bool pcaOk() const { return pca_ok_; }

  static uint16_t safeMin(int idx);
  static uint16_t safeMax(int idx);

 private:
  void writePulseHW(int idx, uint16_t pulse);
  void sweepTickLocked(uint32_t now_ms);

  Adafruit_PWMServoDriver pca_;
  SemaphoreHandle_t i2c_mutex_;
  CalibStorage* storage_;
  mutable portMUX_TYPE mux_;

  bool pca_ok_;
  uint16_t cur_pulse_[NUM_CH];
  uint16_t tgt_pulse_[NUM_CH];
  uint16_t last_written_[NUM_CH];

  bool sweep_active_;
  int sweep_ch_;
  int sweep_to_;
  int sweep_step_;
  uint32_t sweep_hold_ms_;
  uint32_t sweep_last_ms_;
};

#endif  // CALIB17_SERVO_HAL_H
