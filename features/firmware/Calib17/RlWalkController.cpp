#include "RlWalkController.h"
#include <string.h>

namespace {
static constexpr float RX238_PI_F = 3.14159265358979323846f;
static constexpr float RX238_TWO_PI_F = 6.28318530717958647692f;
static constexpr uint8_t RL_LEG_IDX[RX238_RESIDUAL_ACT_DIM] = {0, 1, 2, 3, 4, 5, 6, 7, 14, 15};
}  // namespace

static inline float deg2radf(float d) { return d * (RX238_PI_F / 180.0f); }

RlWalkController::RlWalkController()
    : mux_(portMUX_INITIALIZER_UNLOCKED),
      active_(false),
      use_rl_(false),
      stop_pending_(false),
      stop_timer_s_(0.0f),
      cmd_vx_(0.0f),
      cmd_vy_(0.0f),
      cmd_wz_(0.0f),
      t_(0.0f),
      phase_(0.0f),
      lean_(0.0f),
      pose_test_active_(false),
      pose_test_pose_(TestPose::kNone),
      pose_test_t_(0.0f),
      pose_test_ramp_s_(0.8f),
      crouch_trim_rad_(0.0f),
      imu_roll_dir_(1),
      imu_pitch_dir_(1) {
  // Defaults mirror features/configs/gait_params.json (v6 3D-printed 1.80kg geometry)
  p_.crouch_knee_rad = 0.36f;
  p_.crouch_hip_rad = 0.17f;
  p_.crouch_ankle_rad = 0.198f;
  p_.step_period_s = 0.90f;
  p_.sway_roll_rad = 0.066f;
  p_.lift_knee_rad = 0.86f;
  p_.stride_hip_rad = 0.40f;
  p_.arm_swing_rad = 0.28f;
  p_.imu_kp_pitch = 1.00f;
  p_.imu_kd_pitch = 0.07f;
  p_.imu_kp_roll = 3.00f;
  p_.imu_kd_roll = 0.06f;
  p_.ramp_in_s = 1.00f;
  p_.stance_fraction = 0.52f;
  p_.hip_roll_gain = 0.47f;
  p_.hip_lift_rad = 0.307f;
  p_.hip_pitch_assist = 0.20f;
  p_.ankle_roll_clamp = 0.286f;
  p_.hip_roll_clamp = 0.247f;
  p_.imu_clamp_rad = 0.155f;
  p_.nominal_vx = 0.10f;
  p_.push_gain = 0.55f;
  memset(action_hist_, 0, sizeof(action_hist_));
  memset(last_action_, 0, sizeof(last_action_));
  memset(virt_buf_, 0, sizeof(virt_buf_));
  memset(virt_q_, 0, sizeof(virt_q_));
  memset(virt_dq_, 0, sizeof(virt_dq_));
  memset(last_out_rad_, 0, sizeof(last_out_rad_));
  for (int i = 0; i < NUM_CH; ++i) joint_dir_[i] = 1;
  joint_dir_[2] = -1;  // ankle_pitch_left dao chieu phan cung
}

void RlWalkController::begin() {
  portENTER_CRITICAL(&mux_);
  resetLocked();
  portEXIT_CRITICAL(&mux_);
}

void RlWalkController::resetLocked() {
  active_ = false;
  use_rl_ = false;
  stop_pending_ = false;
  stop_timer_s_ = 0.0f;
  cmd_vx_ = 0.0f;
  cmd_vy_ = 0.0f;
  cmd_wz_ = 0.0f;
  t_ = 0.0f;
  phase_ = 0.0f;
  lean_ = 0.0f;
  pose_test_active_ = false;
  pose_test_pose_ = TestPose::kNone;
  pose_test_t_ = 0.0f;
  memset(action_hist_, 0, sizeof(action_hist_));
  memset(last_action_, 0, sizeof(last_action_));
  memset(virt_buf_, 0, sizeof(virt_buf_));
  memset(virt_q_, 0, sizeof(virt_q_));
  memset(virt_dq_, 0, sizeof(virt_dq_));
  memset(last_out_rad_, 0, sizeof(last_out_rad_));
}

void RlWalkController::start(float vx, float vy, float wz, bool use_rl) {
  portENTER_CRITICAL(&mux_);
  active_ = true;
  use_rl_ = use_rl;
  stop_pending_ = false;
  stop_timer_s_ = 0.0f;
  cmd_vx_ = vx;
  cmd_vy_ = vy;
  cmd_wz_ = wz;
  t_ = 0.0f;
  phase_ = 0.0f;
  lean_ = 0.0f;
  pose_test_active_ = false;
  pose_test_pose_ = TestPose::kNone;
  pose_test_t_ = 0.0f;
  memset(action_hist_, 0, sizeof(action_hist_));
  memset(last_action_, 0, sizeof(last_action_));
  memset(virt_buf_, 0, sizeof(virt_buf_));
  memset(virt_q_, 0, sizeof(virt_q_));
  memset(virt_dq_, 0, sizeof(virt_dq_));
  memset(last_out_rad_, 0, sizeof(last_out_rad_));
  portEXIT_CRITICAL(&mux_);
}

bool RlWalkController::startPoseTest(const char* pose_name) {
  TestPose pose = parsePoseName(pose_name);
  if (pose == TestPose::kNone) return false;
  portENTER_CRITICAL(&mux_);
  active_ = true;
  use_rl_ = false;
  stop_pending_ = false;
  stop_timer_s_ = 0.0f;
  cmd_vx_ = 0.0f;
  cmd_vy_ = 0.0f;
  cmd_wz_ = 0.0f;
  t_ = 0.0f;
  phase_ = 0.0f;
  lean_ = 0.0f;
  pose_test_active_ = true;
  pose_test_pose_ = pose;
  pose_test_t_ = 0.0f;
  memset(action_hist_, 0, sizeof(action_hist_));
  memset(last_action_, 0, sizeof(last_action_));
  memset(virt_buf_, 0, sizeof(virt_buf_));
  memset(virt_q_, 0, sizeof(virt_q_));
  memset(virt_dq_, 0, sizeof(virt_dq_));
  portEXIT_CRITICAL(&mux_);
  return true;
}

void RlWalkController::stop() {
  portENTER_CRITICAL(&mux_);
  if (active_) {
    // Smooth stand-up from last_out_rad_ -> HOME (0 rad) over 0.8s so knee/ankle servos rest cool.
    stop_pending_ = true;
    stop_timer_s_ = 0.0f;
    cmd_vx_ = 0.0f;
    cmd_vy_ = 0.0f;
    cmd_wz_ = 0.0f;
    use_rl_ = false;
    pose_test_active_ = false;
    pose_test_pose_ = TestPose::kNone;
  }
  portEXIT_CRITICAL(&mux_);
}

void RlWalkController::abort() {
  portENTER_CRITICAL(&mux_);
  resetLocked();
  portEXIT_CRITICAL(&mux_);
}

bool RlWalkController::active() const {
  portENTER_CRITICAL(&mux_);
  bool v = active_;
  portEXIT_CRITICAL(&mux_);
  return v;
}

bool RlWalkController::useRl() const {
  portENTER_CRITICAL(&mux_);
  bool v = use_rl_;
  portEXIT_CRITICAL(&mux_);
  return v;
}

float RlWalkController::phase() const {
  portENTER_CRITICAL(&mux_);
  float v = phase_;
  portEXIT_CRITICAL(&mux_);
  return v;
}

bool RlWalkController::poseTestActive() const {
  portENTER_CRITICAL(&mux_);
  bool v = pose_test_active_;
  portEXIT_CRITICAL(&mux_);
  return v;
}

const char* RlWalkController::poseName() const {
  portENTER_CRITICAL(&mux_);
  TestPose p = pose_test_pose_;
  portEXIT_CRITICAL(&mux_);
  switch (p) {
    case TestPose::kCrouch:    return "crouch";
    case TestPose::kLeanLeft:  return "lean_left";
    case TestPose::kLeanRight: return "lean_right";
    case TestPose::kLiftLeft:  return "lift_left";
    case TestPose::kLiftRight: return "lift_right";
    default:                   return "none";
  }
}

void RlWalkController::setJointDir(int idx, int8_t dir) {
  if (idx < 0 || idx >= NUM_CH) return;
  int8_t d = (dir >= 0) ? 1 : -1;
  portENTER_CRITICAL(&mux_);
  joint_dir_[idx] = d;
  portEXIT_CRITICAL(&mux_);
}

void RlWalkController::flipJointDir(int idx) {
  if (idx < 0 || idx >= NUM_CH) return;
  portENTER_CRITICAL(&mux_);
  joint_dir_[idx] = (joint_dir_[idx] >= 0) ? -1 : 1;
  portEXIT_CRITICAL(&mux_);
}

int8_t RlWalkController::jointDir(int idx) const {
  if (idx < 0 || idx >= NUM_CH) return 1;
  portENTER_CRITICAL(&mux_);
  int8_t v = joint_dir_[idx];
  portEXIT_CRITICAL(&mux_);
  return v;
}

const int8_t* RlWalkController::jointDirs() const {
  return joint_dir_;
}

void RlWalkController::setCrouchTrim(float rad) {
  if (rad < -0.30f) rad = -0.30f;
  if (rad >  0.20f) rad =  0.20f;
  portENTER_CRITICAL(&mux_);
  crouch_trim_rad_ = rad;
  portEXIT_CRITICAL(&mux_);
}

float RlWalkController::crouchTrim() const {
  portENTER_CRITICAL(&mux_);
  float v = crouch_trim_rad_;
  portEXIT_CRITICAL(&mux_);
  return v;
}

void RlWalkController::setImuRollDir(int8_t dir) {
  portENTER_CRITICAL(&mux_);
  imu_roll_dir_ = (dir >= 0) ? 1 : -1;
  portEXIT_CRITICAL(&mux_);
}

void RlWalkController::setImuPitchDir(int8_t dir) {
  portENTER_CRITICAL(&mux_);
  imu_pitch_dir_ = (dir >= 0) ? 1 : -1;
  portEXIT_CRITICAL(&mux_);
}

int8_t RlWalkController::imuRollDir() const {
  portENTER_CRITICAL(&mux_);
  int8_t v = imu_roll_dir_;
  portEXIT_CRITICAL(&mux_);
  return v;
}

int8_t RlWalkController::imuPitchDir() const {
  portENTER_CRITICAL(&mux_);
  int8_t v = imu_pitch_dir_;
  portEXIT_CRITICAL(&mux_);
  return v;
}

RlWalkController::TestPose RlWalkController::parsePoseName(const char* name) {
  if (!name) return TestPose::kNone;
  if (strcmp(name, "crouch") == 0) return TestPose::kCrouch;
  if (strcmp(name, "lean_left") == 0) return TestPose::kLeanLeft;
  if (strcmp(name, "lean_right") == 0) return TestPose::kLeanRight;
  if (strcmp(name, "lift_left") == 0) return TestPose::kLiftLeft;
  if (strcmp(name, "lift_right") == 0) return TestPose::kLiftRight;
  return TestPose::kNone;
}

float RlWalkController::clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

float RlWalkController::smoothstep(float u) {
  if (u < 0.0f) u = 0.0f;
  if (u > 1.0f) u = 1.0f;
  return u * u * (3.0f - 2.0f * u);
}

float RlWalkController::wrap01(float x) {
  // x - floor(x)
  float f = floorf(x);
  return x - f;
}

float RlWalkController::smoothBump(float u) {
  if (u < 0.0f) u = 0.0f;
  if (u > 1.0f) u = 1.0f;
  float s = sinf(RX238_PI_F * u);
  return s * s;
}

void RlWalkController::quatGravityFromRollPitch(float roll_rad, float pitch_rad, float* g) {
  // Quaternion from roll (X) then pitch (Y), yaw=0. World gravity [0,0,-1].
  // projected_gravity = R_world_to_body * [0,0,-1] (matches _quat_rotate_inverse in env).
  const float cr = cosf(roll_rad * 0.5f);
  const float sr = sinf(roll_rad * 0.5f);
  const float cp = cosf(pitch_rad * 0.5f);
  const float sp = sinf(pitch_rad * 0.5f);
  // q = q_pitch * q_roll (yaw=0)
  const float qw = cr * cp;
  const float qx = sr * cp;
  const float qy = cr * sp;
  const float qz = -sr * sp;
  // R^T * [0,0,-1] gives third column of R^T negated
  const float r02 = 2.0f * (qx * qz - qy * qw);
  const float r12 = 2.0f * (qy * qz + qx * qw);
  const float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);
  g[0] = -r02;
  g[1] = -r12;
  g[2] = -r22;
}

void RlWalkController::mlpResidual(const float* obs, float* out10) {
  // Layer 0: RX238_RESIDUAL_OBS_DIM (51) -> 64, tanh
  float h1[64];
  for (uint16_t o = 0; o < rx238_w0_out; ++o) {
    float acc = rx238_b0[o];
    const uint32_t base = (uint32_t)o * rx238_w0_in;
    for (uint16_t i = 0; i < rx238_w0_in; ++i) {
      acc += rx238_w0[base + i] * obs[i];
    }
    // tanh approximation clamp to avoid extreme values
    if (acc > 10.0f) acc = 10.0f;
    if (acc < -10.0f) acc = -10.0f;
    h1[o] = tanhf(acc);
  }

  // Layer 1: 64 -> 64, tanh
  float h2[64];
  for (uint16_t o = 0; o < rx238_w1_out; ++o) {
    float acc = rx238_b1[o];
    const uint32_t base = (uint32_t)o * rx238_w1_in;
    for (uint16_t i = 0; i < rx238_w1_in; ++i) {
      acc += rx238_w1[base + i] * h1[i];
    }
    if (acc > 10.0f) acc = 10.0f;
    if (acc < -10.0f) acc = -10.0f;
    h2[o] = tanhf(acc);
  }

  // Layer 2: 64 -> 10, linear
  for (uint16_t o = 0; o < rx238_w2_out; ++o) {
    float acc = rx238_b2[o];
    const uint32_t base = (uint32_t)o * rx238_w2_in;
    for (uint16_t i = 0; i < rx238_w2_in; ++i) {
      acc += rx238_w2[base + i] * h2[i];
    }
    // policy output clipped to [-1,1] like env action
    out10[o] = clampf(acc, -1.0f, 1.0f);
  }
}

void RlWalkController::legProfile(float q, float stride, float& hip_off, float& lift) const {
  float stance = p_.stance_fraction;
  if (stance < 0.5f) stance = 0.5f;
  if (stance > 0.95f) stance = 0.95f;
  q = wrap01(q);
  if (q < stance) {
    float u = q / stance;
    hip_off = stride * (0.5f - u);
    lift = 0.0f;
  } else {
    float u = (q - stance) / (1.0f - stance);
    hip_off = stride * (-0.5f + smoothstep(u));
    lift = smoothBump(u);
  }
}

float RlWalkController::desiredRoll(float phase) const {
  float amp = p_.sway_roll_rad;
  float s = -sinf(RX238_TWO_PI_F * phase);
  // tanh(2.2*s)/tanh(2.2)
  const float k = 2.2f;
  const float norm = 0.9757431300314515f; // tanh(2.2)
  float shaped = tanhf(k * s) / norm;
  return amp * shaped;
}
void RlWalkController::buildCrouchPose(float* out17) const {
  if (!out17) return;
  for (int i = 0; i < NUM_CH; ++i) out17[i] = 0.0f;
  const float kn0 = clampf(p_.crouch_knee_rad + crouch_trim_rad_, 0.0f, 1.25f);
  // Keep ankle roughly consistent when crouch trim changes (same relation as gait).
  const float ap0 = clampf(p_.crouch_ankle_rad + crouch_trim_rad_ * 0.55f, -0.20f, 1.20f);
  const float hp0 = p_.crouch_hip_rad;
  out17[2] = ap0;    // ankle_pitch_l
  out17[3] = ap0;    // ankle_pitch_r
  out17[4] = kn0;    // knee_l
  out17[5] = -kn0;   // knee_r (axis inverted in MJCF)
  out17[6] = hp0;    // hip_pitch_l
  out17[7] = -hp0;   // hip_pitch_r (axis inverted)
  out17[10] = 0.03f;
  out17[11] = -0.03f;
}

void RlWalkController::buildPoseTarget(TestPose pose, float* out17) const {
  buildCrouchPose(out17);
  if (!out17) return;

  // Conservative diagnostic amplitudes (ramped, no stepping).
  const float lean_roll = 0.18f;     // rad, ankle roll + hip yaw for weight shift
  const float hip_roll = 0.10f;
  const float lift_knee = 0.55f;     // extra knee flex on lifted leg
  const float lift_hip = 0.18f;
  const float lift_ankle = 0.30f;

  switch (pose) {
    case TestPose::kCrouch:
      break;
    case TestPose::kLeanLeft:
      // Shift COM to left: roll ankles/hips so body leans over left foot.
      out17[0] = -lean_roll;
      out17[1] = -lean_roll;
      out17[14] = -hip_roll;
      out17[15] = hip_roll;
      break;
    case TestPose::kLeanRight:
      out17[0] = lean_roll;
      out17[1] = lean_roll;
      out17[14] = hip_roll;
      out17[15] = -hip_roll;
      break;
    case TestPose::kLiftRight:
      // Lean left then lift right leg.
      out17[0] = -lean_roll;
      out17[1] = -lean_roll;
      out17[14] = -hip_roll;
      out17[15] = hip_roll;
      out17[3] += lift_ankle;   // ankle_pitch_r
      out17[5] += -lift_knee;   // knee_r (inverted axis)
      out17[7] += -lift_hip;    // hip_pitch_r (inverted axis)
      break;
    case TestPose::kLiftLeft:
      // Lean right then lift left leg.
      out17[0] = lean_roll;
      out17[1] = lean_roll;
      out17[14] = hip_roll;
      out17[15] = -hip_roll;
      out17[2] += lift_ankle;   // ankle_pitch_l
      out17[4] += lift_knee;    // knee_l
      out17[6] += lift_hip;     // hip_pitch_l
      break;
    default:
      break;
  }
}

void RlWalkController::computeCpg(float dt, float vx, float vy, float wz,
                                  float roll_rad, float pitch_rad,
                                  float gyro_x_rad_s, float gyro_y_rad_s,
                                  float* out17) {
  if (dt < 0.0f) dt = 0.0f;
  t_ += dt;

  const float ramp_in = (p_.ramp_in_s < 0.001f) ? 0.001f : p_.ramp_in_s;
  const float ramp = smoothstep(t_ / ramp_in);
  const float gait_amp = smoothstep((t_ - ramp_in) / (0.6f * ramp_in));

  // scale stride by vx
  float nominal_vx = (p_.nominal_vx < 1e-3f) ? 1e-3f : p_.nominal_vx;
  float vx_scale = 0.0f;
  if (vx > 1e-6f) {
    vx_scale = vx / nominal_vx;
    if (vx_scale < 0.4f) vx_scale = 0.4f;
    if (vx_scale > 1.8f) vx_scale = 1.8f;
  } else if (vx < -1e-6f) {
    // allow small backward command mapping (conservative)
    vx_scale = -clampf(fabsf(vx) / nominal_vx, 0.4f, 1.0f);
  }
  float stride = p_.stride_hip_rad * vx_scale;

  // yaw turn: differential stride
  float turn = clampf(0.8f * wz, -0.6f, 0.6f);
  float stride_l = stride * (1.0f - turn);
  float stride_r = stride * (1.0f + turn);

  // phase
  float period = (p_.step_period_s < 0.1f) ? 0.1f : p_.step_period_s;
  phase_ = wrap01(t_ / period);
  const float pphase = phase_;
  const float q_l = pphase;
  const float q_r = wrap01(pphase + 0.5f);

  float hip_off_l, lift_l, hip_off_r, lift_r;
  legProfile(q_l, stride_l, hip_off_l, lift_l);
  legProfile(q_r, stride_r, hip_off_r, lift_r);

  const float hp0 = p_.crouch_hip_rad;
  const float kn0 = clampf(p_.crouch_knee_rad + crouch_trim_rad_, 0.0f, 1.25f);
  const float ap0 = clampf(p_.crouch_ankle_rad + crouch_trim_rad_ * 0.55f, -0.20f, 1.20f);
  const float lift_knee = p_.lift_knee_rad;
  const float hip_lift = p_.hip_lift_rad;

  float hp_l = ramp * hp0 + gait_amp * (hip_off_l + hip_lift * lift_l);
  float hp_r = ramp * hp0 + gait_amp * (hip_off_r + hip_lift * lift_r);
  float kn_l = ramp * kn0 + gait_amp * lift_knee * lift_l;
  float kn_r = ramp * kn0 + gait_amp * lift_knee * lift_r;
  float ap_l = ramp * ap0 + gait_amp * ((lift_knee - hip_lift) * lift_l - hip_off_l);
  float ap_r = ramp * ap0 + gait_amp * ((lift_knee - hip_lift) * lift_r - hip_off_r);

  // lateral lean (roll) closed loop from IMU
  float roll_des = desiredRoll(pphase) * gait_amp;
  roll_des = clampf(roll_des + 0.9f * vy, -0.9f, 0.9f);
  lean_ = roll_des;
  float roll_err = roll_des - roll_rad;
  float ankle_roll_cmd = p_.imu_kp_roll * roll_err - p_.imu_kd_roll * gyro_x_rad_s;
  ankle_roll_cmd = clampf(ankle_roll_cmd, -p_.ankle_roll_clamp, p_.ankle_roll_clamp);
  float hip_roll_cmd = p_.hip_roll_gain * roll_err;
  hip_roll_cmd = clampf(hip_roll_cmd, -p_.hip_roll_clamp, p_.hip_roll_clamp);

  // zero output
  for (int i = 0; i < NUM_CH; ++i) out17[i] = 0.0f;

  // ankle_roll (same axis/sign for both)
  out17[0] = ankle_roll_cmd;
  out17[1] = ankle_roll_cmd;

  // hip_yaw (X axis, left/right opposite in XML) => left +, right -
  out17[14] = hip_roll_cmd;
  out17[15] = -hip_roll_cmd;

  // sagittal
  out17[2] = ap_l;
  out17[3] = ap_r;
  out17[4] = kn_l;
  out17[5] = -kn_r;  // right knee axis inverted
  out17[6] = hp_l;
  out17[7] = -hp_r;  // right hip pitch axis inverted

  // arms swing opposite phase
  float arm = p_.arm_swing_rad * gait_amp;
  float inv_s = 1.0f;
  if (fabsf(stride) > 1e-6f) inv_s = 1.0f / fabsf(stride);
  float sh_l = arm * (hip_off_l * inv_s);
  float sh_r = -arm * (hip_off_r * inv_s);
  out17[8] = sh_l;
  out17[9] = sh_r;
  out17[10] = 0.05f * gait_amp;
  out17[11] = -0.05f * gait_amp;
  out17[12] = 0.03f * gait_amp;
  out17[13] = -0.03f * gait_amp;
  out17[16] = -0.15f * clampf(turn, -1.0f, 1.0f);

  // pitch PD from IMU (pitch>0 means leaning forward -> pull ankles back)
  float pitch_err = pitch_rad;
  float pitch_term = clampf(p_.imu_kp_pitch * pitch_err + p_.imu_kd_pitch * gyro_y_rad_s,
                            -p_.imu_clamp_rad, p_.imu_clamp_rad);
  float ap_pitch = -pitch_term;
  out17[2] += ap_pitch;
  out17[3] += ap_pitch;
  // hip assist, left/right opposite sign in joint frame
  out17[6] += -p_.hip_pitch_assist * pitch_term;
  out17[7] +=  p_.hip_pitch_assist * pitch_term;
}

bool RlWalkController::update(const ImuSample& imu, float dt_s, float* out_rad) {
  if (!out_rad) return false;
  for (int i = 0; i < NUM_CH; ++i) out_rad[i] = 0.0f;

  bool active;
  bool use_rl;
  bool pose_test;
  bool stopping;
  TestPose pose_kind;
  float cmd_vx, cmd_vy, cmd_wz;
  int8_t roll_dir, pitch_dir;
  portENTER_CRITICAL(&mux_);
  active = active_;
  use_rl = use_rl_;
  pose_test = pose_test_active_;
  stopping = stop_pending_;
  pose_kind = pose_test_pose_;
  cmd_vx = cmd_vx_;
  cmd_vy = cmd_vy_;
  cmd_wz = cmd_wz_;
  roll_dir = imu_roll_dir_;
  pitch_dir = imu_pitch_dir_;
  portEXIT_CRITICAL(&mux_);
  if (!active) return false;

  // Smooth stand-up back to HOME (0 rad) over 0.8s after stop()
  if (stopping) {
    const float kStandUpS = 0.80f;
    float t_stop;
    float start_q[NUM_CH];
    portENTER_CRITICAL(&mux_);
    stop_timer_s_ += (dt_s < 0.0f ? 0.0f : dt_s);
    t_stop = stop_timer_s_;
    memcpy(start_q, last_out_rad_, sizeof(start_q));
    if (t_stop >= kStandUpS) {
      resetLocked();
    }
    portEXIT_CRITICAL(&mux_);
    const float blend = 1.0f - smoothstep(t_stop / kStandUpS);
    for (int i = 0; i < NUM_CH; ++i) out_rad[i] = start_q[i] * blend;
    return true;
  }

  // Diagnostic pose test: static ramped pose, no IMU dependency / no gait.
  if (pose_test) {
    float target[NUM_CH];
    float ramp_s;
    float t_local;
    portENTER_CRITICAL(&mux_);
    buildPoseTarget(pose_kind, target);
    pose_test_t_ += (dt_s < 0.0f ? 0.0f : dt_s);
    t_local = pose_test_t_;
    ramp_s = pose_test_ramp_s_;
    portEXIT_CRITICAL(&mux_);
    const float alpha = smoothstep((ramp_s < 0.001f) ? 1.0f : (t_local / ramp_s));
    for (int i = 0; i < NUM_CH; ++i) out_rad[i] = target[i] * alpha;
    static const float kAbsLimitPose[NUM_CH] = {
      0.50f, 0.50f, 0.90f, 0.90f, 1.65f, 1.65f, 1.05f, 1.05f,
      1.20f, 1.20f, 1.20f, 1.20f, 1.20f, 1.20f, 0.80f, 0.80f,
      0.80f
    };
    for (int i = 0; i < NUM_CH; ++i) {
      if (isnan(out_rad[i]) || isinf(out_rad[i])) out_rad[i] = 0.0f;
      out_rad[i] = clampf(out_rad[i], -kAbsLimitPose[i], kAbsLimitPose[i]);
    }
    portENTER_CRITICAL(&mux_);
    memcpy(last_out_rad_, out_rad, sizeof(last_out_rad_));
    portEXIT_CRITICAL(&mux_);
    return true;
  }

  if (!imu.ok) {
    // No IMU -> unsafe to walk; stop.
    abort();
    return false;
  }

  const float roll_rad = (float)roll_dir * deg2radf(imu.roll_deg);
  const float pitch_rad = (float)pitch_dir * deg2radf(imu.pitch_deg);
  const float gyro_x = (float)roll_dir * deg2radf(imu.gx);  // deg/s -> rad/s
  const float gyro_y = (float)pitch_dir * deg2radf(imu.gy);
  const float gyro_z = deg2radf(imu.gz);

  // Safety fall cutoff (use signed IMU values after direction apply).
  if (fabsf(roll_rad) > deg2radf(30.0f) || fabsf(pitch_rad) > deg2radf(30.0f)) {
    abort();
    return false;
  }

  // Compute base CPG pose (updates internal t_/phase_). Keep state mutation under mux.
  float base[NUM_CH];
  float hist_copy[2 * RX238_RESIDUAL_ACT_DIM];
  float vq_copy[RX238_RESIDUAL_ACT_DIM];
  float vdq_copy[RX238_RESIDUAL_ACT_DIM];
  portENTER_CRITICAL(&mux_);
  computeCpg(dt_s, cmd_vx_, cmd_vy_, cmd_wz_, roll_rad, pitch_rad, gyro_x, gyro_y, base);
  const float phase_now = phase_;
  memcpy(hist_copy, action_hist_, sizeof(hist_copy));
  memcpy(vq_copy, virt_q_, sizeof(vq_copy));
  memcpy(vdq_copy, virt_dq_, sizeof(vdq_copy));
  const bool do_rl = use_rl_;
  portEXIT_CRITICAL(&mux_);

  for (int i = 0; i < NUM_CH; ++i) out_rad[i] = base[i];

  float action[RX238_RESIDUAL_ACT_DIM];
  for (int j = 0; j < RX238_RESIDUAL_ACT_DIM; ++j) action[j] = 0.0f;

  if (do_rl) {
    // Observation 51 dims (must match v9 rx238_residual_env.py):
    // projected_gravity(3), gyro(3), cmd(3), phase sin/cos(2),
    // virt_q(10), virt_dq_norm(10), action_history(2*10=20)
    float obs[RX238_RESIDUAL_OBS_DIM];
    float gproj[3];
    quatGravityFromRollPitch(roll_rad, pitch_rad, gproj);
    obs[0] = gproj[0];
    obs[1] = gproj[1];
    obs[2] = gproj[2];
    obs[3] = gyro_x;
    obs[4] = gyro_y;
    obs[5] = gyro_z;
    obs[6] = cmd_vx;
    obs[7] = cmd_vy;
    obs[8] = cmd_wz;
    obs[9] = sinf(RX238_TWO_PI_F * phase_now);
    obs[10] = cosf(RX238_TWO_PI_F * phase_now);
    for (int j = 0; j < RX238_RESIDUAL_ACT_DIM; ++j) {
      obs[11 + j] = vq_copy[j];
      obs[21 + j] = clampf(vdq_copy[j] / 3.5f, -1.5f, 1.5f);
    }
    for (int i = 0; i < 2 * RX238_RESIDUAL_ACT_DIM; ++i) {
      obs[31 + i] = hist_copy[i];
    }

    float action[RX238_RESIDUAL_ACT_DIM];
    mlpResidual(obs, action);

    for (int j = 0; j < RX238_RESIDUAL_ACT_DIM; ++j) {
      const uint8_t idx = RL_LEG_IDX[j];
      out_rad[idx] += action[j] * RX238_RESIDUAL_SCALE_RAD;
    }
  }

  // Final safety clamp: keep outputs within physical bounds (ankle_pitch up to ~51 deg, knee ~95 deg).
  static const float kAbsLimit[NUM_CH] = {
    0.50f, 0.50f, 0.90f, 0.90f, 1.65f, 1.65f, 1.05f, 1.05f,
    1.20f, 1.20f, 1.20f, 1.20f, 1.20f, 1.20f, 0.80f, 0.80f,
    0.80f
  };
  for (int i = 0; i < NUM_CH; ++i) {
    if (isnan(out_rad[i]) || isinf(out_rad[i])) out_rad[i] = 0.0f;
    out_rad[i] = clampf(out_rad[i], -kAbsLimit[i], kAbsLimit[i]);
  }

  // Step Virtual Encoder (delay=2, tau=0.055s, max_speed=3.5 rad/s) & action history
  const float dt_safe = (dt_s > 1e-4f) ? dt_s : 0.02f;
  const float v_alpha = clampf(dt_safe / 0.055f, 0.0f, 1.0f);
  const float v_max_d = 3.5f * dt_safe;
  portENTER_CRITICAL(&mux_);
  memcpy(last_out_rad_, out_rad, sizeof(last_out_rad_));
  for (int j = 0; j < RX238_RESIDUAL_ACT_DIM; ++j) {
    const float cmd_j = out_rad[RL_LEG_IDX[j]];
    const float delayed = virt_buf_[0][j];
    virt_buf_[0][j] = virt_buf_[1][j];
    virt_buf_[1][j] = cmd_j;
    const float delta = clampf(v_alpha * (delayed - virt_q_[j]), -v_max_d, v_max_d);
    virt_q_[j] += delta;
    virt_dq_[j] = delta / dt_safe;
  }
  if (do_rl) {
    for (int k = 0; k < RX238_RESIDUAL_ACT_DIM; ++k) {
      action_hist_[k] = action_hist_[k + RX238_RESIDUAL_ACT_DIM];
      action_hist_[RX238_RESIDUAL_ACT_DIM + k] = action[k];
      last_action_[k] = action[k];
    }
  }
  portEXIT_CRITICAL(&mux_);

  return true;
}
