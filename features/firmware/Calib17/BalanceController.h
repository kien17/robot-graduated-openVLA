#ifndef CALIB17_BALANCE_CONTROLLER_H
#define CALIB17_BALANCE_CONTROLLER_H

#include <Arduino.h>
#include "motion_types.h"
#include "ImuSensor.h"

struct BalanceConfig {
  bool enabled;
  float kp;              // rad / deg (mac dinh ~0.015)
  float ki;              // rad / (deg * s)
  float kd;              // rad / (deg / s)
  float target_pitch;    // deg (mac dinh 0.0)
  float deadband_deg;    // deg (vung chet tranh rung servo)
  float max_corr_rad;    // gioi han bu goc toi da (rad)
  float fall_cutoff_deg; // ngat neu nghieng qua lon (deg)
  float ankle_weight;    // he so phan bo len co chan (J_AP_L/R)
  float hip_weight;      // he so phan bo len hong (J_HP_L/R)
  int8_t dir;            // +1 hoac -1 (dao chieu phan hoi neu can)
};

struct BalanceStatus {
  bool enabled;
  bool fall_cutoff;
  float pitch_deg;
  float error_deg;
  float output_rad;
};

class BalanceController {
 public:
  BalanceController();

  void setEnabled(bool en);
  void setConfig(const BalanceConfig& cfg);
  void setTargetFromCurrent(float current_pitch_deg);
  void resetIntegral();

  BalanceConfig getConfig() const;
  BalanceStatus getStatus() const;

  // Tinh vector 17 goc (rad) dua tren trang thai IMU o tan so 50Hz (dt = 0.02s).
  // Tra ve true neu dang active va can ap dung len ServoHal.
  bool update(const ImuSample& imu, float dt_s, float* out_rad);

 private:
  mutable portMUX_TYPE mux_;
  BalanceConfig cfg_;
  float integral_;
  float last_error_;
  float last_output_rad_;
  bool fall_cutoff_;
  float last_pitch_deg_;
};

#endif  // CALIB17_BALANCE_CONTROLLER_H
