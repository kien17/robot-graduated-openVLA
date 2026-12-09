#ifndef GAITCONTROLLER_H
#define GAITCONTROLLER_H

#include <Arduino.h>
#include "ServoDriver.h"
#include "Sensors.h"

// Tham so bo sinh buoc di (CPG ban tinh 4 pha) + bu can bang PD tu IMU.
// Tat ca goc tinh bang radian, thoi gian bang giay.
struct GaitParams {
  float crouch;          // do sau khuyu goi khi di (rad, >= 0)
  float step_period_s;   // thoi gian 1 buoc (1 chan), chu ky day du = 2x
  float sway_roll_rad;   // bien do lac hong (weight shift) (rad)
  float lift_knee_rad;   // do nang goi khi chan ve phia truoc (rad)
  float stride_hip_rad;  // bien do xoay hip pitch (rad)
  float imu_kp_pitch;    // he so P bu pitch (rad/rad)
  float imu_kd_pitch;    // he so D bu pitch (rad/(rad/s))
  float imu_kp_roll;     // he so P bu roll (rad/rad)
  float imu_kd_roll;     // he so D bu roll (rad/(rad/s))
  float ramp_in_s;       // thoi gian soft-start tu home -> crouch (s)
};

// Bo sinh buoc di chay truc tiep tren ESP32-S3 (50Hz), khong phu thuoc WiFi.
//
// - 4 pha quasi-static: (1) left swing, (2) double-support chuyen trong tam,
//   (3) right swing, (4) double-support chuyen trong tam.
// - An toan: soft-start home -> crouch, tu stop neu |roll|/|pitch| > 0.55 rad,
//   clamp moi goc trong gioi han cua robot17_config.h.
//
// Moi thao tac ghi servo chi dien ra trong update() (goi tu servo task).
// setVelocity()/stop()/setParams() chi doi trang thai nho duoi spinlock.
class GaitController {
 public:
  GaitController();

  void begin(ServoDriver* servo);
  void setVelocity(float vx, float vy, float wz);
  void stop();               // dung co ramp ve tu the an toan (home)
  void abort();              // dung ngay lap tuc (kill switch)
  void setParams(const GaitParams& p);
  GaitParams params() const;
  void update(float dt, const ImuData& imu);
  bool active() const;

 private:
  enum State { ST_IDLE, ST_RAMP_IN, ST_WALK, ST_STOPPING };
  struct Vel {
    float vx;
    float vy;
    float wz;
  };

  void computeGaitPose(const GaitParams& p, const Vel& v, float phase,
                       const ImuData& imu, float* q) const;
  void addBalance(float* q, const GaitParams& p, const ImuData& imu) const;
  void clampPose(float* q) const;
  static float smoothstep(float t);
  static float clampf(float v, float lo, float hi);

  mutable portMUX_TYPE mux_;
  ServoDriver* servo_;
  GaitParams params_;
  Vel vel_;
  State state_;
  float phase_;         // pha 0..1 cua chu ky day du
  float ramp_t_;        // thoi gian da ramp (s)
  bool need_capture_;   // can chup pose hien tai lam diem bat dau ramp
  bool safety_stop_;    // dang stop do nga
  bool logged_fall_;
  float stop_ramp_s_;
  float start_pose_[ROBOT17_NUM_JOINTS];
};

#endif  // GAITCONTROLLER_H
