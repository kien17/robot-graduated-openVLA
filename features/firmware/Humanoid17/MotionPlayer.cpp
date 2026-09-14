#include "MotionPlayer.h"

// ============================================================================
// Preset poses (radian), thu tu = 17 joint index (xem docs/protocol.md).
// index: 0 L.ankle 1 R.ankle 2 L.knee 3 R.knee 4 L.hip 5 R.hip 6 L.hiproll
//        7 R.hiproll 8 L.shoulder 9 R.shoulder 10 L.elbow 11 R.elbow
//        12 L.wrist 13 R.wrist 14 L.hipyaw 15 R.hipyaw 16 neck
// Luu y: dau cua goc phu thuoc chieu lap servo -> hieu chinh bang offset trong
//   features/configs/robot_config.yaml (direction/offset) khi lap robot that.
// ============================================================================

#define DEG (3.14159265f / 180.0f)

static const float P_HOME[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

static const float P_STAND[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

// Ngoi: gap hong + goi, chan gap nhe, tay hoi ra truoc
static const float P_SIT[ROBOT17_NUM_JOINTS] = {
    0.30f, 0.30f, -1.20f, -1.20f, -0.60f, -0.60f, 0, 0,
    -0.30f, -0.30f, 0.30f, 0.30f, 0, 0, 0, 0, 0};

// Cui chao: gap hong truoc, tay xuoi
static const float P_BOW[ROBOT17_NUM_JOINTS] = {
    0.10f, 0.10f, -0.20f, -0.20f, -0.50f, -0.50f, 0, 0,
    0.30f, 0.30f, 0.20f, 0.20f, 0, 0, 0, 0, 0};

// Vay tay phai
static const float P_WAVE_0[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
static const float P_WAVE_1[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, -0.20f, -1.30f, 0.20f, 0.60f, 0, 0, 0, 0, 0};
static const float P_WAVE_2[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, -0.20f, -1.30f, 0.20f, 0.60f, 0, 0.60f, 0, 0, 0};
static const float P_WAVE_3[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, -0.20f, -1.30f, 0.20f, 0.60f, 0, -0.60f, 0, 0, 0};
static const float P_WAVE_4[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, -0.20f, -1.30f, 0.20f, 0.60f, 0, 0.60f, 0, 0, 0};
static const float P_WAVE_5[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, -0.20f, -1.30f, 0.20f, 0.60f, 0, -0.60f, 0, 0, 0};

static const float P_RAISE_R[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, -1.30f, 0, 0.30f, 0, 0, 0, 0, 0};
static const float P_RAISE_L[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, -1.30f, 0, 0.30f, 0, 0, 0, 0, 0, 0};

static const float P_HEAD_L[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.50f};
static const float P_HEAD_R[ROBOT17_NUM_JOINTS] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -0.50f};

// ---- Dinh nghia motion ----
static const MotionKeyframe K_HOME[] = {{P_HOME, 0.0f}};
static const MotionKeyframe K_STAND[] = {{P_STAND, 0.8f}};
static const MotionKeyframe K_SIT[] = {{P_HOME, 0.0f}, {P_SIT, 1.2f}};
static const MotionKeyframe K_BOW[] = {{P_HOME, 0.0f}, {P_BOW, 0.8f}, {P_HOME, 0.8f}};
static const MotionKeyframe K_RAISE_R[] = {{P_HOME, 0.0f}, {P_RAISE_R, 0.8f}};
static const MotionKeyframe K_RAISE_L[] = {{P_HOME, 0.0f}, {P_RAISE_L, 0.8f}};
static const MotionKeyframe K_HEAD_L[] = {{P_HOME, 0.0f}, {P_HEAD_L, 0.6f}};
static const MotionKeyframe K_HEAD_R[] = {{P_HOME, 0.0f}, {P_HEAD_R, 0.6f}};
static const MotionKeyframe K_WAVE[] = {
    {P_WAVE_0, 0.0f}, {P_WAVE_1, 0.6f}, {P_WAVE_2, 0.25f}, {P_WAVE_3, 0.25f},
    {P_WAVE_4, 0.25f}, {P_WAVE_5, 0.25f}, {P_WAVE_1, 0.25f}};

static const MotionDef MOTIONS[] = {
    {"home", K_HOME, 1, false},
    {"stand", K_STAND, 1, false},
    {"sit", K_SIT, 2, false},
    {"bow", K_BOW, 3, false},
    {"wave", K_WAVE, 7, false},
    {"raise_right", K_RAISE_R, 2, false},
    {"raise_left", K_RAISE_L, 2, false},
    {"head_left", K_HEAD_L, 2, false},
    {"head_right", K_HEAD_R, 2, false},
};
static const int NUM_MOTIONS = sizeof(MOTIONS) / sizeof(MOTIONS[0]);

MotionPlayer::MotionPlayer()
    : servo_(nullptr), motion_(nullptr), frame_(0), elapsed_(0.0f),
      active_(false), current_name_("") {}

void MotionPlayer::begin(ServoDriver* servo) { servo_ = servo; }

bool MotionPlayer::exists(const char* name) {
  for (int i = 0; i < NUM_MOTIONS; i++) {
    if (strcmp(MOTIONS[i].name, name) == 0) return true;
  }
  return false;
}

bool MotionPlayer::play(const char* name) {
  for (int i = 0; i < NUM_MOTIONS; i++) {
    if (strcmp(MOTIONS[i].name, name) == 0) {
      motion_ = &MOTIONS[i];
      frame_ = 0;
      elapsed_ = 0.0f;
      active_ = true;
      current_name_ = name;
      if (motion_->num_frames > 0) pushPose(motion_->frames[0].angles);
      return true;
    }
  }
  return false;
}

void MotionPlayer::stop() {
  active_ = false;
  current_name_ = "";
}

void MotionPlayer::pushPose(const float* a) {
  if (servo_) servo_->setTargets(a, ROBOT17_NUM_JOINTS, 1.0f);
}

void MotionPlayer::lerpPose(const float* a, const float* b, float t, float* out) {
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    out[i] = a[i] + (b[i] - a[i]) * t;
  }
}

void MotionPlayer::update(float dt) {
  if (!active_ || motion_ == nullptr || servo_ == nullptr) return;

  int last = motion_->num_frames - 1;
  if (last <= 0) {  // chi 1 keyframe -> giu pose
    pushPose(motion_->frames[0].angles);
    if (!motion_->loop) stop();
    return;
  }

  if (frame_ >= last) {  // da chay het
    if (motion_->loop) {
      frame_ = 0;
      elapsed_ = 0.0f;
    } else {
      stop();
      return;
    }
  }

  const float* from = motion_->frames[frame_].angles;
  const float* to = motion_->frames[frame_ + 1].angles;
  float dur = motion_->frames[frame_ + 1].duration;
  if (dur <= 0.0f) dur = 0.01f;

  elapsed_ += dt;
  float t = elapsed_ / dur;
  if (t > 1.0f) t = 1.0f;

  float pose[ROBOT17_NUM_JOINTS];
  lerpPose(from, to, t, pose);
  pushPose(pose);

  if (elapsed_ >= dur) {
    frame_++;
    elapsed_ = 0.0f;
  }
}