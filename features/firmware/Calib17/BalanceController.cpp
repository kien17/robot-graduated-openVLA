#include "BalanceController.h"
#include <math.h>

static float clampf_bal(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

BalanceController::BalanceController()
    : mux_(portMUX_INITIALIZER_UNLOCKED),
      integral_(0.0f),
      last_error_(0.0f),
      last_output_rad_(0.0f),
      fall_cutoff_(false),
      last_pitch_deg_(0.0f) {
  cfg_.enabled         = false;
  cfg_.kp              = 0.014f;  // ~0.8 deg bu cho moi 1 deg lech pitch
  cfg_.ki              = 0.002f;
  cfg_.kd              = 0.0012f;
  cfg_.target_pitch    = 0.0f;
  cfg_.deadband_deg    = 0.6f;
  cfg_.max_corr_rad    = 0.35f;   // ~20 deg
  cfg_.fall_cutoff_deg = 45.0f;
  cfg_.ankle_weight    = 1.0f;
  cfg_.hip_weight      = 0.5f;
  cfg_.dir             = -1;
}

void BalanceController::setEnabled(bool en) {
  portENTER_CRITICAL(&mux_);
  if (cfg_.enabled != en) {
    integral_ = 0.0f;
    last_error_ = 0.0f;
    last_output_rad_ = 0.0f;
    fall_cutoff_ = false;
  }
  cfg_.enabled = en;
  portEXIT_CRITICAL(&mux_);
}

void BalanceController::setConfig(const BalanceConfig& cfg) {
  portENTER_CRITICAL(&mux_);
  bool was_en = cfg_.enabled;
  cfg_ = cfg;
  cfg_.kp              = clampf_bal(cfg_.kp, 0.0f, 0.2f);
  cfg_.ki              = clampf_bal(cfg_.ki, 0.0f, 0.2f);
  cfg_.kd              = clampf_bal(cfg_.kd, 0.0f, 0.1f);
  cfg_.deadband_deg    = clampf_bal(cfg_.deadband_deg, 0.0f, 5.0f);
  cfg_.max_corr_rad    = clampf_bal(cfg_.max_corr_rad, 0.05f, 0.7f);
  cfg_.fall_cutoff_deg = clampf_bal(cfg_.fall_cutoff_deg, 15.0f, 75.0f);
  cfg_.ankle_weight    = clampf_bal(cfg_.ankle_weight, -2.0f, 2.0f);
  cfg_.hip_weight      = clampf_bal(cfg_.hip_weight, -2.0f, 2.0f);
  cfg_.dir             = (cfg_.dir >= 0) ? 1 : -1;
  if (!was_en && cfg_.enabled) {
    integral_ = 0.0f;
    last_error_ = 0.0f;
    fall_cutoff_ = false;
  }
  portEXIT_CRITICAL(&mux_);
}

void BalanceController::setTargetFromCurrent(float current_pitch_deg) {
  portENTER_CRITICAL(&mux_);
  cfg_.target_pitch = current_pitch_deg;
  integral_ = 0.0f;
  last_error_ = 0.0f;
  portEXIT_CRITICAL(&mux_);
}

void BalanceController::resetIntegral() {
  portENTER_CRITICAL(&mux_);
  integral_ = 0.0f;
  last_error_ = 0.0f;
  last_output_rad_ = 0.0f;
  fall_cutoff_ = false;
  portEXIT_CRITICAL(&mux_);
}

BalanceConfig BalanceController::getConfig() const {
  portENTER_CRITICAL(&mux_);
  BalanceConfig c = cfg_;
  portEXIT_CRITICAL(&mux_);
  return c;
}

BalanceStatus BalanceController::getStatus() const {
  BalanceStatus st;
  portENTER_CRITICAL(&mux_);
  st.enabled     = cfg_.enabled;
  st.fall_cutoff = fall_cutoff_;
  st.pitch_deg   = last_pitch_deg_;
  st.error_deg   = last_error_;
  st.output_rad  = last_output_rad_;
  portEXIT_CRITICAL(&mux_);
  return st;
}

bool BalanceController::update(const ImuSample& imu, float dt_s, float* out_rad) {
  if (!out_rad) return false;
  for (int i = 0; i < NUM_CH; i++) out_rad[i] = 0.0f;

  portENTER_CRITICAL(&mux_);
  BalanceConfig c = cfg_;
  portEXIT_CRITICAL(&mux_);

  if (!c.enabled || !imu.ok || dt_s <= 0.0f) {
    return false;
  }

  float err = c.target_pitch - imu.pitch_deg;

  // Bao ve cat nguon dieu khien neu robot bi nga qua goc an toan
  if (fabsf(err) > c.fall_cutoff_deg) {
    portENTER_CRITICAL(&mux_);
    fall_cutoff_ = true;
    integral_ = 0.0f;
    last_error_ = err;
    last_pitch_deg_ = imu.pitch_deg;
    last_output_rad_ = 0.0f;
    portEXIT_CRITICAL(&mux_);
    return false;
  }

  // Vung chet (deadband) giup servo khong bi rung o vi tri dung yen
  float eff_err = err;
  if (fabsf(err) < c.deadband_deg) {
    eff_err = 0.0f;
  } else {
    eff_err = (err > 0.0f) ? (err - c.deadband_deg) : (err + c.deadband_deg);
  }

  portENTER_CRITICAL(&mux_);
  fall_cutoff_ = false;

  // Anti-windup cho khau tich phan (I)
  float max_i = (c.ki > 1e-5f) ? (c.max_corr_rad * 0.5f / c.ki) : 0.0f;
  integral_ = clampf_bal(integral_ + eff_err * dt_s, -max_i, max_i);

  // Khau vi phan (D) lay truc tiep tu gyro pitch rate (gy) de tranh derivative kick
  float d_term = -c.kd * imu.gy;
  float u = (float)c.dir * (c.kp * eff_err + c.ki * integral_ + d_term);
  u = clampf_bal(u, -c.max_corr_rad, c.max_corr_rad);

  last_pitch_deg_  = imu.pitch_deg;
  last_error_      = err;
  last_output_rad_ = u;
  portEXIT_CRITICAL(&mux_);

  // Phan bo bu goc len cac khop mat phang doc (sagittal plane): co chan & hong
  out_rad[J_AP_L] = c.ankle_weight * u;
  out_rad[J_AP_R] = c.ankle_weight * u;
  out_rad[J_HP_L] = c.hip_weight * u;
  out_rad[J_HP_R] = c.hip_weight * u;
  return true;
}
