#ifndef CALIB17_RL_WALK_CONTROLLER_H
#define CALIB17_RL_WALK_CONTROLLER_H

#include <Arduino.h>
#include <math.h>
#include "motion_types.h"
#include "ImuSensor.h"
#include "rl_policy_weights.h"

class RlWalkController {
 public:
  enum class TestPose : uint8_t {
    kNone = 0,
    kCrouch,
    kLeanLeft,
    kLeanRight,
    kLiftLeft,
    kLiftRight,
  };

  RlWalkController();

  void begin();
  void start(float vx, float vy, float wz, bool use_rl);
  // Diagnostic static pose test (ramped, no gait stepping). Returns false on bad pose.
  bool startPoseTest(const char* pose_name);
  void stop();
  void abort();
  bool active() const;
  // Fills out_rad[NUM_CH] with target joint angles (rad). Returns true if active.
  bool update(const ImuSample& imu, float dt_s, float* out_rad);

  bool useRl() const;
  float phase() const;
  bool poseTestActive() const;
  const char* poseName() const;

  // Per-joint hardware direction override for applyRawRad (+1/-1).
  void setJointDir(int idx, int8_t dir);
  void flipJointDir(int idx);
  int8_t jointDir(int idx) const;
  const int8_t* jointDirs() const;

  // Trim crouch knee on top of crouch_knee_rad (rad). Negative = less crouch.
  void setCrouchTrim(float rad);
  float crouchTrim() const;

  // IMU axis direction overrides (use when chip mounted backwards).
  void setImuRollDir(int8_t dir);
  void setImuPitchDir(int8_t dir);
  int8_t imuRollDir() const;
  int8_t imuPitchDir() const;

 private:
  struct Params {
    float crouch_knee_rad;
    float crouch_hip_rad;
    float crouch_ankle_rad;
    float step_period_s;
    float sway_roll_rad;
    float lift_knee_rad;
    float stride_hip_rad;
    float arm_swing_rad;
    float imu_kp_pitch;
    float imu_kd_pitch;
    float imu_kp_roll;
    float imu_kd_roll;
    float ramp_in_s;
    float stance_fraction;
    float hip_roll_gain;
    float hip_lift_rad;
    float hip_pitch_assist;
    float ankle_roll_clamp;
    float hip_roll_clamp;
    float imu_clamp_rad;
    float nominal_vx;
    float push_gain;
  };

  static float clampf(float v, float lo, float hi);
  static float smoothstep(float u);
  static float wrap01(float x);
  static float smoothBump(float u);
  static void quatGravityFromRollPitch(float roll_rad, float pitch_rad, float* g);
  static void mlpResidual(const float* obs, float* out10);

  void resetLocked();
  void legProfile(float q, float stride, float& hip_off, float& lift) const;
  float desiredRoll(float p) const;
  void computeCpg(float dt, float vx, float vy, float wz,
                  float roll_rad, float pitch_rad,
                  float gyro_x_rad_s, float gyro_y_rad_s,
                  float* out17);

  void buildCrouchPose(float* out17) const;
  void buildPoseTarget(TestPose pose, float* out17) const;
  static TestPose parsePoseName(const char* name);

  mutable portMUX_TYPE mux_;
  bool active_;
  bool use_rl_;
  bool stop_pending_;
  float stop_timer_s_;

  // command
  float cmd_vx_;
  float cmd_vy_;
  float cmd_wz_;

  // gait state
  float t_;
  float phase_;
  float lean_;

  // RL history (2 x 10 = 20), oldest -> newest (matches v9 rx238_residual_env.py)
  float action_hist_[2 * RX238_RESIDUAL_ACT_DIM];
  float last_action_[RX238_RESIDUAL_ACT_DIM];

  // Virtual Encoder state for 10 leg joints (delay=2, tau=0.055s, max_speed=3.5 rad/s)
  float virt_buf_[2][RX238_RESIDUAL_ACT_DIM];
  float virt_q_[RX238_RESIDUAL_ACT_DIM];
  float virt_dq_[RX238_RESIDUAL_ACT_DIM];

  // Last commanded pose (used to smoothly stand up to HOME on stop())
  float last_out_rad_[NUM_CH];

  // diagnostic pose-test state
  bool pose_test_active_;
  TestPose pose_test_pose_;
  float pose_test_t_;
  float pose_test_ramp_s_;

  // hardware/config overrides
  int8_t joint_dir_[NUM_CH];
  float crouch_trim_rad_;
  int8_t imu_roll_dir_;
  int8_t imu_pitch_dir_;

  Params p_;
};

#endif  // CALIB17_RL_WALK_CONTROLLER_H
