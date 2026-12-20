#include "MotionEngine.h"
#include <math.h>
#include <string.h>

static const char* kPhaseNames[] = {"idle", "prep", "run", "settle", "rest"};

static float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

MotionEngine::MotionEngine()
    : servo_(nullptr),
      mux_(portMUX_INITIALIZER_UNLOCKED),
      phase_(MP_IDLE),
      kind_(MK_NONE),
      param_(0.0f),
      dur_s_(0.0f),
      phase_ms_(0),
      rest_ms_(MOTION_REST_DEFAULT_MS) {}

void MotionEngine::begin(ServoHal* servo) {
  servo_ = servo;
}

const char* MotionEngine::phaseName() const {
  int idx = (int)phase_;
  if (idx < 0 || idx > 4) return "idle";
  return kPhaseNames[idx];
}

bool MotionEngine::parseName(const char* name, MotionKind& out_kind) {
  if (!name) return false;
  if (!strcmp(name, "home")) out_kind = MK_HOME;
  else if (!strcmp(name, "wave")) out_kind = MK_WAVE;
  else if (!strcmp(name, "wave_left")) out_kind = MK_WAVE_LEFT;
  else if (!strcmp(name, "bow")) out_kind = MK_BOW;
  else if (!strcmp(name, "squat")) out_kind = MK_SQUAT;
  else if (!strcmp(name, "walk")) out_kind = MK_WALK;
  else if (!strcmp(name, "turn_left") || !strcmp(name, "turn_right")) out_kind = MK_TURN;
  else return false;
  return true;
}

void MotionEngine::computePose(MotionKind kind, float t, float dur, float param, float* a) {
  for (int i = 0; i < NUM_CH; i++) a[i] = 0.0f;
  float ph = (dur > 0.0f) ? t / dur : 0.0f;
  float f = sinf(ph * PI);

  switch (kind) {
    case MK_WAVE: {
      float wp = (ph - 0.25f) / 0.50f;
      float prog;
      if (ph < 0.25f) prog = ph / 0.25f;
      else if (ph < 0.75f) prog = 1.0f;
      else prog = (1.0f - ph) / 0.25f;
      a[J_SP_R] = 1.2f * prog;
      a[J_EY_R] = -0.8f * prog;
      if (ph >= 0.25f && ph < 0.75f) {
        a[J_FY_R] = -0.5f - 0.25f * sinf(wp * 6 * PI);
        a[J_NECK] = 0.2f * cosf(wp * 4 * PI);
      } else {
        a[J_FY_R] = -0.5f * prog;
        a[J_NECK] = 0.2f * prog;
      }
      break;
    }
    case MK_WAVE_LEFT: {
      float wp = (ph - 0.25f) / 0.50f;
      float prog;
      if (ph < 0.25f) prog = ph / 0.25f;
      else if (ph < 0.75f) prog = 1.0f;
      else prog = (1.0f - ph) / 0.25f;
      a[J_SP_L] = -1.2f * prog;
      a[J_EY_L] = 0.8f * prog;
      if (ph >= 0.25f && ph < 0.75f) {
        a[J_FY_L] = 0.5f + 0.25f * sinf(wp * 6 * PI);
        a[J_NECK] = -0.2f * cosf(wp * 4 * PI);
      } else {
        a[J_FY_L] = 0.5f * prog;
        a[J_NECK] = -0.2f * prog;
      }
      break;
    }
    case MK_BOW:
      a[J_HP_L] = a[J_HP_R] = 0.35f * f;
      a[J_AP_L] = a[J_AP_R] = -0.15f * f;
      a[J_NECK] = 0.1f * f;
      break;
    case MK_SQUAT:
      a[J_HP_L] = a[J_HP_R] = 0.45f * f;
      a[J_KP_L] = a[J_KP_R] = 0.85f * f;
      a[J_AP_L] = a[J_AP_R] = -0.40f * f;
      break;
    case MK_WALK: {
      float th = 2.0f * PI * fmodf(t, 1.0f);
      float s = sinf(th);
      float lp = 0.28f * s, rp = -0.28f * s;
      a[J_AR_L] = a[J_AR_R] = 0.08f * s;
      a[J_HP_L] = lp;
      a[J_HP_R] = rp;
      a[J_KP_L] = fmaxf(0.0f, 0.45f * s);
      a[J_KP_R] = fmaxf(0.0f, -0.45f * s);
      a[J_AP_L] = -lp * 0.6f;
      a[J_AP_R] = -rp * 0.6f;
      a[J_SP_L] = -lp * 0.8f;
      a[J_SP_R] = -rp * 0.8f;
      break;
    }
    case MK_TURN:
      a[J_NECK] = -(param * 0.3f) * f;
      a[J_KP_L] = 0.15f * sinf(ph * 4 * PI);
      a[J_KP_R] = 0.15f * cosf(ph * 4 * PI);
      break;
    default:
      break;
  }
}

const char* MotionEngine::start(const char* name, float param, uint32_t rest_ms, bool kill_active) {
  MotionKind k;
  if (!parseName(name, k)) return "name";
  if (kill_active) return "kill";

  portENTER_CRITICAL(&mux_);
  if (phase_ != MP_IDLE) {
    const char* err = (phase_ == MP_REST) ? "rest" : "busy";
    portEXIT_CRITICAL(&mux_);
    return err;
  }

  float dur = 3.0f, p = 0.0f;
  switch (k) {
    case MK_HOME: dur = 0.05f; break;
    case MK_WAVE:
    case MK_WAVE_LEFT:
    case MK_BOW:
    case MK_SQUAT:
      dur = clampf(param > 0 ? param : 3.0f, 2.0f, 6.0f);
      break;
    case MK_WALK: {
      float dist = clampf(param > 0 ? param : 0.5f, 0.15f, 1.5f);
      dur = fmaxf(1.0f, roundf(dist / 0.30f));
      break;
    }
    case MK_TURN: {
      float deg = clampf(param > 0 ? param : 30.0f, 5.0f, 90.0f);
      p = deg * PI / 180.0f * (strcmp(name, "turn_left") == 0 ? 1.0f : -1.0f);
      dur = fmaxf(1.5f, deg / 25.0f);
      break;
    }
    default:
      break;
  }

  kind_ = k;
  param_ = p;
  dur_s_ = dur;
  rest_ms_ = min(rest_ms, (uint32_t)MOTION_REST_MAX_MS);
  phase_ms_ = millis();
  phase_ = MP_PREP;
  portEXIT_CRITICAL(&mux_);
  return nullptr;
}

void MotionEngine::abort() {
  portENTER_CRITICAL(&mux_);
  phase_ = MP_IDLE;
  kind_ = MK_NONE;
  portEXIT_CRITICAL(&mux_);
}

void MotionEngine::tick(uint32_t now_ms) {
  if (!servo_) return;

  MotionPhase ph_cur;
  MotionKind k_cur;
  float p_cur, dur_cur;
  uint32_t ph_ms, r_ms;

  portENTER_CRITICAL(&mux_);
  ph_cur = phase_;
  k_cur = kind_;
  p_cur = param_;
  dur_cur = dur_s_;
  ph_ms = phase_ms_;
  r_ms = rest_ms_;
  portEXIT_CRITICAL(&mux_);

  if (ph_cur == MP_IDLE) return;

  uint32_t el = now_ms - ph_ms;
  float a[NUM_CH];

  switch (ph_cur) {
    case MP_PREP: {
      computePose(MK_NONE, 0, 0, 0, a);
      servo_->applyPoseRad(a);
      if ((servo_->allReached() && el >= MOTION_PREP_MIN_MS) || el >= MOTION_PREP_MAX_MS) {
        portENTER_CRITICAL(&mux_);
        phase_ = MP_RUN;
        phase_ms_ = now_ms;
        portEXIT_CRITICAL(&mux_);
      }
      break;
    }
    case MP_RUN: {
      float t = el / 1000.0f;
      if (t >= dur_cur) {
        portENTER_CRITICAL(&mux_);
        phase_ = MP_SETTLE;
        phase_ms_ = now_ms;
        portEXIT_CRITICAL(&mux_);
        break;
      }
      computePose(k_cur, t, dur_cur, p_cur, a);
      servo_->applyPoseRad(a);
      break;
    }
    case MP_SETTLE: {
      computePose(MK_NONE, 0, 0, 0, a);
      servo_->applyPoseRad(a);
      if (el >= MOTION_SETTLE_MS) {
        portENTER_CRITICAL(&mux_);
        phase_ = MP_REST;
        phase_ms_ = now_ms;
        portEXIT_CRITICAL(&mux_);
      }
      break;
    }
    case MP_REST:
      if (el >= r_ms) {
        portENTER_CRITICAL(&mux_);
        phase_ = MP_IDLE;
        kind_ = MK_NONE;
        portEXIT_CRITICAL(&mux_);
      }
      break;
    default:
      break;
  }
}
