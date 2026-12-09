#include "GaitController.h"

#include <math.h>

// Thu tu khop = robot17_config.h (xem docs/protocol.md)
enum {
  J_ANKLE_L = 0,
  J_ANKLE_R = 1,
  J_KNEE_L = 2,
  J_KNEE_R = 3,
  J_HIP_L = 4,
  J_HIP_R = 5,
  J_HIP_ROLL_L = 6,
  J_HIP_ROLL_R = 7,
  J_SHOULDER_L = 8,
  J_SHOULDER_R = 9,
  J_ELBOW_L = 10,
  J_ELBOW_R = 11,
  J_WRIST_L = 12,
  J_WRIST_R = 13,
  J_HIP_YAW_L = 14,
  J_HIP_YAW_R = 15,
  J_NECK = 16
};

#define GAIT_PI 3.14159265f
#define GAIT_SAFE_TILT_RAD 0.55f   // ~31 do -> tu dong stop
#define GAIT_MAX_CORR_RAD 0.30f    // gioi han bu PD (rad)
#define GAIT_SWING_FRAC 0.40f      // 40% chu ky moi chan = swing, con lai stance
#define GAIT_RIGHT_OFFSET 0.50f    // lech pha chan phai

namespace {

// Pose nen (crouch) dung chung cho ramp-in va gait.
// Giup ha trong tam va giu ban chan gan phang: hip + knee + ankle ~ 0.
void buildBasePose(const GaitParams& p, float* q) {
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) q[i] = 0.0f;

  float c = p.crouch;
  if (c < 0.0f) c = 0.0f;
  if (c > 0.6f) c = 0.6f;

  float ankle = 1.4f * c;
  float knee = -1.0f * c;
  float hip = -0.4f * c;

  q[J_ANKLE_L] = ankle;
  q[J_ANKLE_R] = ankle;
  q[J_KNEE_L] = knee;
  q[J_KNEE_R] = knee;
  q[J_HIP_L] = hip;
  q[J_HIP_R] = hip;

  // Tay hoi gap nhe cho tu nhien, van trong gioi han khop.
  q[J_ELBOW_L] = 0.15f;
  q[J_ELBOW_R] = 0.15f;
}

}  // namespace

GaitController::GaitController()
    : mux_(portMUX_INITIALIZER_UNLOCKED),
      servo_(nullptr),
      state_(ST_IDLE),
      phase_(0.0f),
      ramp_t_(0.0f),
      need_capture_(false),
      safety_stop_(false),
      logged_fall_(false),
      stop_ramp_s_(1.0f) {
  vel_.vx = 0.0f;
  vel_.vy = 0.0f;
  vel_.wz = 0.0f;
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) start_pose_[i] = 0.0f;

  params_.crouch = 0.18f;
  params_.step_period_s = 0.60f;
  params_.sway_roll_rad = 0.10f;
  params_.lift_knee_rad = 0.12f;
  params_.stride_hip_rad = 0.12f;
  params_.imu_kp_pitch = 0.35f;
  params_.imu_kd_pitch = 0.02f;
  params_.imu_kp_roll = 0.35f;
  params_.imu_kd_roll = 0.02f;
  params_.ramp_in_s = 1.0f;
}

void GaitController::begin(ServoDriver* servo) {
  servo_ = servo;
  portENTER_CRITICAL(&mux_);
  state_ = ST_IDLE;
  vel_.vx = 0.0f;
  vel_.vy = 0.0f;
  vel_.wz = 0.0f;
  phase_ = 0.0f;
  ramp_t_ = 0.0f;
  need_capture_ = false;
  safety_stop_ = false;
  portEXIT_CRITICAL(&mux_);
}

void GaitController::setVelocity(float vx, float vy, float wz) {
  if (!isfinite(vx)) vx = 0.0f;
  if (!isfinite(vy)) vy = 0.0f;
  if (!isfinite(wz)) wz = 0.0f;
  vx = clampf(vx, -1.0f, 1.0f);
  vy = clampf(vy, -1.0f, 1.0f);
  wz = clampf(wz, -2.0f, 2.0f);

  portENTER_CRITICAL(&mux_);
  vel_.vx = vx;
  vel_.vy = vy;
  vel_.wz = wz;

  if (state_ == ST_IDLE || state_ == ST_STOPPING) {
    state_ = ST_RAMP_IN;
    need_capture_ = true;
    safety_stop_ = false;
  }
  portEXIT_CRITICAL(&mux_);
}

void GaitController::stop() {
  portENTER_CRITICAL(&mux_);
  if (state_ != ST_IDLE) {
    if (state_ != ST_STOPPING) {
      state_ = ST_STOPPING;
      need_capture_ = true;
      safety_stop_ = false;
      stop_ramp_s_ = clampf(params_.ramp_in_s, 0.2f, 3.0f);
    }
    vel_.vx = 0.0f;
    vel_.vy = 0.0f;
    vel_.wz = 0.0f;
  }
  portEXIT_CRITICAL(&mux_);
}

void GaitController::abort() {
  portENTER_CRITICAL(&mux_);
  state_ = ST_IDLE;
  vel_.vx = 0.0f;
  vel_.vy = 0.0f;
  vel_.wz = 0.0f;
  need_capture_ = false;
  safety_stop_ = false;
  portEXIT_CRITICAL(&mux_);
}

void GaitController::setParams(const GaitParams& p) {
  GaitParams q = p;
  q.crouch = clampf(q.crouch, 0.0f, 0.6f);
  q.step_period_s = clampf(q.step_period_s, 0.2f, 3.0f);
  q.sway_roll_rad = clampf(q.sway_roll_rad, 0.0f, 0.4f);
  q.lift_knee_rad = clampf(q.lift_knee_rad, 0.0f, 0.5f);
  q.stride_hip_rad = clampf(q.stride_hip_rad, 0.0f, 0.4f);
  q.imu_kp_pitch = clampf(q.imu_kp_pitch, -2.0f, 2.0f);
  q.imu_kd_pitch = clampf(q.imu_kd_pitch, -0.5f, 0.5f);
  q.imu_kp_roll = clampf(q.imu_kp_roll, -2.0f, 2.0f);
  q.imu_kd_roll = clampf(q.imu_kd_roll, -0.5f, 0.5f);
  q.ramp_in_s = clampf(q.ramp_in_s, 0.2f, 5.0f);

  portENTER_CRITICAL(&mux_);
  params_ = q;
  portEXIT_CRITICAL(&mux_);
}

GaitParams GaitController::params() const {
  portENTER_CRITICAL(&mux_);
  GaitParams p = params_;
  portEXIT_CRITICAL(&mux_);
  return p;
}

bool GaitController::active() const {
  portENTER_CRITICAL(&mux_);
  bool a = (state_ != ST_IDLE);
  portEXIT_CRITICAL(&mux_);
  return a;
}

float GaitController::smoothstep(float t) {
  t = clampf(t, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

float GaitController::clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

void GaitController::addBalance(float* q, const GaitParams& p,
                                const ImuData& imu) const {
  // PD bu pitch: sai so = 0 - pitch; D lay truc tiep tu gyro (tranh derivative kick)
  float err_pitch = -imu.pitch;
  float comp_pitch = p.imu_kp_pitch * err_pitch - p.imu_kd_pitch * imu.gyro[1];
  comp_pitch = clampf(comp_pitch, -GAIT_MAX_CORR_RAD, GAIT_MAX_CORR_RAD);

  // PD bu roll
  float err_roll = -imu.roll;
  float comp_roll = p.imu_kp_roll * err_roll - p.imu_kd_roll * imu.gyro[0];
  comp_roll = clampf(comp_roll, -GAIT_MAX_CORR_RAD, GAIT_MAX_CORR_RAD);

  // Phan bo len co chan (chinh) + hong (phu) cho mat phang doc.
  q[J_ANKLE_L] += comp_pitch;
  q[J_ANKLE_R] += comp_pitch;
  q[J_HIP_L] += 0.5f * comp_pitch;
  q[J_HIP_R] += 0.5f * comp_pitch;

  // Bu roll qua hip roll ca hai chan.
  q[J_HIP_ROLL_L] += comp_roll;
  q[J_HIP_ROLL_R] += comp_roll;
}

void GaitController::computeGaitPose(const GaitParams& p, const Vel& v,
                                     float phase, const ImuData& imu,
                                     float* q) const {
  buildBasePose(p, q);

  // Do "manh" cua lenh di: vx/vy quyet dinh buoc chan, wz dong gop mot phan.
  float drive = fabsf(v.vx) + fabsf(v.vy) + 0.5f * fabsf(v.wz);
  float m = clampf(drive / 0.5f, 0.0f, 1.0f);
  float dir = (v.vx < 0.0f) ? -1.0f : 1.0f;  // vx<0 -> buoc lui

  float stride = p.stride_hip_rad * m * dir;
  float lift = p.lift_knee_rad * m;
  float sway_amp = p.sway_roll_rad * m;

  float base_hip = -0.4f * p.crouch;
  float base_knee = -1.0f * p.crouch;
  float base_ankle = 1.4f * p.crouch;

  // phase 0..1 (chu ky day du = 2 * step_period_s)
  phase = phase - floorf(phase);

  // ---- 4 pha ----
  // [0.00, 0.40) left swing
  // [0.40, 0.50) double support: chuyen trong tam phai -> trai
  // [0.50, 0.90) right swing
  // [0.90, 1.00) double support: chuyen trong tam trai -> phai
  float sL = -1.0f;
  float sR = -1.0f;
  if (phase < GAIT_SWING_FRAC) {
    sL = phase / GAIT_SWING_FRAC;
  } else if (phase >= GAIT_RIGHT_OFFSET &&
             phase < GAIT_RIGHT_OFFSET + GAIT_SWING_FRAC) {
    sR = (phase - GAIT_RIGHT_OFFSET) / GAIT_SWING_FRAC;
  }

  // Hip pitch: swing di tu sau (-stride) ra truoc (+stride);
  // stance di nguoc lai de giu chu ky lien tuc.
  float hip_l;
  if (sL >= 0.0f) {
    hip_l = -stride + 2.0f * stride * sL;
  } else {
    float t = (phase - GAIT_SWING_FRAC) / (1.0f - GAIT_SWING_FRAC);
    t = t - floorf(t);
    hip_l = stride - 2.0f * stride * t;
  }

  float hip_r;
  if (sR >= 0.0f) {
    hip_r = -stride + 2.0f * stride * sR;
  } else {
    float t = phase - (GAIT_RIGHT_OFFSET + GAIT_SWING_FRAC);
    if (t < 0.0f) t += 1.0f;
    t = t / (1.0f - GAIT_SWING_FRAC);
    t = t - floorf(t);
    hip_r = stride - 2.0f * stride * t;
  }

  // Nang goi theo duong sin (0 o dau/cuoi swing, max o giua).
  float lift_l = (sL >= 0.0f) ? lift * sinf(GAIT_PI * sL) : 0.0f;
  float lift_r = (sR >= 0.0f) ? lift * sinf(GAIT_PI * sR) : 0.0f;

  q[J_HIP_L] = base_hip + hip_l;
  q[J_HIP_R] = base_hip + hip_r;
  q[J_KNEE_L] = base_knee - lift_l;
  q[J_KNEE_R] = base_knee - lift_r;
  // Bu ankle de ban chan gan nhu phang: hip + knee + ankle ~ 0.
  q[J_ANKLE_L] = base_ankle - hip_l + lift_l;
  q[J_ANKLE_R] = base_ankle - hip_r + lift_r;

  // ---- Lac hong (weight shift) ----
  float sway;
  if (phase < GAIT_SWING_FRAC) {
    sway = sway_amp;  // ti chan phai, nhac chan trai
  } else if (phase < GAIT_RIGHT_OFFSET) {
    float t = (phase - GAIT_SWING_FRAC) /
              (GAIT_RIGHT_OFFSET - GAIT_SWING_FRAC);
    sway = sway_amp + (-2.0f * sway_amp) * smoothstep(t);
  } else if (phase < GAIT_RIGHT_OFFSET + GAIT_SWING_FRAC) {
    sway = -sway_amp;  // ti chan trai, nhac chan phai
  } else {
    float t = (phase - (GAIT_RIGHT_OFFSET + GAIT_SWING_FRAC)) /
              (1.0f - (GAIT_RIGHT_OFFSET + GAIT_SWING_FRAC));
    sway = -sway_amp + (2.0f * sway_amp) * smoothstep(t);
  }

  // vy tao lean nhe sang ben (strafe), vy nho -> gioi han mem.
  float vy_lean = clampf(v.vy * 0.25f, -0.15f, 0.15f);

  q[J_HIP_ROLL_L] = sway + vy_lean;
  q[J_HIP_ROLL_R] = sway + vy_lean;

  // ---- Quay (wz): xoay ban chan khi dang swing de tao mo-men quay ----
  float yaw_amp = clampf(v.wz * 0.25f, -0.35f, 0.35f);
  q[J_HIP_YAW_L] = (sL >= 0.0f) ? yaw_amp * sinf(GAIT_PI * sL) : 0.0f;
  q[J_HIP_YAW_R] = (sR >= 0.0f) ? -yaw_amp * sinf(GAIT_PI * sR) : 0.0f;

  addBalance(q, p, imu);
}

void GaitController::clampPose(float* q) const {
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    float lo = kRobot17Joints[i].min_deg / RAD2DEG;
    float hi = kRobot17Joints[i].max_deg / RAD2DEG;
    q[i] = clampf(q[i], lo, hi);
  }
}

void GaitController::update(float dt, const ImuData& imu) {
  if (!isfinite(dt) || dt <= 0.0f || dt > 0.2f) dt = 0.02f;

  // 1) Kiem tra an toan truoc: nga qua goc cho phep -> stop ve tu the an toan.
  bool fall_trigger = false;
  if (fabsf(imu.roll) > GAIT_SAFE_TILT_RAD ||
      fabsf(imu.pitch) > GAIT_SAFE_TILT_RAD) {
    portENTER_CRITICAL(&mux_);
    if (state_ != ST_IDLE && !safety_stop_) {
      state_ = ST_STOPPING;
      vel_.vx = 0.0f;
      vel_.vy = 0.0f;
      vel_.wz = 0.0f;
      need_capture_ = true;
      safety_stop_ = true;
      stop_ramp_s_ = 0.4f;  // ramp nhanh ve tu the an toan
      fall_trigger = true;
    }
    portEXIT_CRITICAL(&mux_);
    if (fall_trigger && !logged_fall_) {
      Serial.println("[Gait] SAFETY: roll/pitch > 0.55 rad -> stop");
      logged_fall_ = true;
    }
  }

  // 2) Snapshot trang thai duoi spinlock (chi copy, khong giu lau).
  GaitParams p;
  Vel v;
  State st;
  bool capture;
  float stop_ramp;
  portENTER_CRITICAL(&mux_);
  p = params_;
  v = vel_;
  st = state_;
  capture = need_capture_;
  stop_ramp = stop_ramp_s_;
  if (capture) {
    need_capture_ = false;
    ramp_t_ = 0.0f;
  }
  portEXIT_CRITICAL(&mux_);

  if (st == ST_IDLE) return;

  // 3) Chup pose hien tai lam diem bat dau ramp (chi servo task ghi).
  if (capture) {
    if (servo_) {
      servo_->getCurrentRadArray(start_pose_, ROBOT17_NUM_JOINTS);
    } else {
      for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) start_pose_[i] = 0.0f;
    }
  }

  float q[ROBOT17_NUM_JOINTS];

  if (st == ST_RAMP_IN) {
    float dur = clampf(p.ramp_in_s, 0.2f, 5.0f);
    ramp_t_ += dt;
    float t = clampf(ramp_t_ / dur, 0.0f, 1.0f);
    float s = smoothstep(t);

    float target[ROBOT17_NUM_JOINTS];
    buildBasePose(p, target);

    for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
      q[i] = start_pose_[i] + (target[i] - start_pose_[i]) * s;
    }
    addBalance(q, p, imu);

    if (t >= 1.0f) {
      portENTER_CRITICAL(&mux_);
      state_ = ST_WALK;
      phase_ = 0.0f;
      portEXIT_CRITICAL(&mux_);
    }
  } else if (st == ST_WALK) {
    float period = clampf(p.step_period_s, 0.2f, 3.0f);
    // chu ky day du = 2 buoc
    phase_ += dt / (2.0f * period);
    phase_ = phase_ - floorf(phase_);

    computeGaitPose(p, v, phase_, imu, q);
  } else {  // ST_STOPPING
    float dur = clampf(stop_ramp, 0.1f, 3.0f);
    ramp_t_ += dt;
    float t = clampf(ramp_t_ / dur, 0.0f, 1.0f);
    float s = smoothstep(t);

    // Ve home cau hinh (robot17_config.h) tu pose luc bat dau stop.
    for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
      float home = kRobot17Joints[i].home_deg / RAD2DEG;
      q[i] = start_pose_[i] + (home - start_pose_[i]) * s;
    }

    if (t >= 1.0f) {
      portENTER_CRITICAL(&mux_);
      state_ = ST_IDLE;
      safety_stop_ = false;
      phase_ = 0.0f;
      portEXIT_CRITICAL(&mux_);
    }
  }

  // 4) Clamp trong gioi han khop va ghi target xuong ServoDriver.
  clampPose(q);
  if (servo_) servo_->setTargets(q, ROBOT17_NUM_JOINTS, 1.0f);
}
