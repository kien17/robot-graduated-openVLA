#include "ServoHal.h"
#include <math.h>
#include "config_pins.h"

static const uint16_t kSafeMin[NUM_CH] = {
  PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN,
  PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN,
  PWM_SAFE_DEFAULT_MIN, PWM_SAFE_CH9_MIN,
  PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN,
  PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN, PWM_SAFE_DEFAULT_MIN
};

static const uint16_t kSafeMax[NUM_CH] = {
  PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX,
  PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX,
  PWM_SAFE_DEFAULT_MAX, PWM_SAFE_CH9_MAX,
  PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX,
  PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX, PWM_SAFE_DEFAULT_MAX
};

static const float kTickPerDeg[NUM_CH] = {
  200.0f / 90.0f, 200.0f / 90.0f, 200.0f / 90.0f, 200.0f / 90.0f,
  200.0f / 90.0f, 200.0f / 90.0f, 200.0f / 90.0f, 200.0f / 90.0f,
  200.0f / 90.0f, 200.0f / 90.0f, 200.0f / 90.0f, 200.0f / 90.0f,
  200.0f / 90.0f, 200.0f / 90.0f, 200.0f / 90.0f, 200.0f / 90.0f,
  200.0f / 90.0f
};

static const int8_t kSimSign[NUM_CH] = {
  -1, -1, -1, -1, 1, -1, 1, -1,
   1,  1,  1,  1, 1,  1, 1,  1,
   1
};

ServoHal::ServoHal()
    : pca_(PCA9685_ADDR),
      i2c_mutex_(nullptr),
      storage_(nullptr),
      mux_(portMUX_INITIALIZER_UNLOCKED),
      pca_ok_(false),
      sweep_active_(false),
      sweep_ch_(0),
      sweep_to_(0),
      sweep_step_(5),
      sweep_hold_ms_(120),
      sweep_last_ms_(0) {
  memset(cur_pulse_, 0, sizeof(cur_pulse_));
  memset(tgt_pulse_, 0, sizeof(tgt_pulse_));
  memset(last_written_, 0, sizeof(last_written_));
}

uint16_t ServoHal::safeMin(int idx) {
  return (idx >= 0 && idx < NUM_CH) ? kSafeMin[idx] : PWM_HARD_LO;
}

uint16_t ServoHal::safeMax(int idx) {
  return (idx >= 0 && idx < NUM_CH) ? kSafeMax[idx] : PWM_HARD_HI;
}

uint16_t ServoHal::angleToPulse(int angle_deg) {
  angle_deg = constrain(angle_deg, 0, 180);
  return (uint16_t)map(angle_deg, 0, 180, PWM_DEFAULT_MIN, PWM_DEFAULT_MAX);
}

bool ServoHal::begin(SemaphoreHandle_t i2c_mutex, CalibStorage* storage) {
  i2c_mutex_ = i2c_mutex;
  storage_ = storage;

  if (i2c_mutex_ && xSemaphoreTake(i2c_mutex_, portMAX_DELAY) == pdTRUE) {
    pca_ok_ = pca_.begin();
    if (pca_ok_) {
      pca_.setOscillatorFrequency(PCA9685_OSC);
      pca_.setPWMFreq(SERVO_FREQ);
      pca_.setOscillatorFrequency(PCA9685_OSC);  // Adafruit recommended re-set
      pca_.setPWMFreq(SERVO_FREQ);
    }
    xSemaphoreGive(i2c_mutex_);
  }

  if (!pca_ok_) {
    Serial.printf("[FATAL] khong thay PCA9685 0x%02X! Kiem tra SDA=GPIO%d, SCL=GPIO%d.\n",
                  PCA9685_ADDR, PIN_I2C_SDA, PIN_I2C_SCL);
  }

  // Ghim cung kenh LEDC (Core 3.x, max 14-bit tren ESP32-S3) tranh LEDC_TIMER_0 cua Camera
  bool neck_ok = ledcAttachChannel(NECK_GPIO, SERVO_LEDC_FREQ, SERVO_LEDC_RES, NECK_LEDC_CHANNEL);
  bool sr_ok   = ledcAttachChannel(SHOULDER_RIGHT_GPIO, SERVO_LEDC_FREQ, SERVO_LEDC_RES, SHOULDER_RIGHT_LEDC_CH);
  Serial.printf("[servo] LEDC neck(GPIO%d ch%d)=%s | shoulder_R(GPIO%d ch%d)=%s\n",
                NECK_GPIO, NECK_LEDC_CHANNEL, neck_ok ? "OK" : "FAIL",
                SHOULDER_RIGHT_GPIO, SHOULDER_RIGHT_LEDC_CH, sr_ok ? "OK" : "FAIL");

  resetToHome();
  // Xuat xung HOME ban dau ra 2 kenh LEDC
  writePulseHW(NUM_PCA_CH, getTargetPulse(NUM_PCA_CH));
  writePulseHW(SHOULDER_RIGHT_CH, getTargetPulse(SHOULDER_RIGHT_CH));
  return pca_ok_;
}

void ServoHal::resetToHome() {
  CalibEntry cal[NUM_CH];
  if (storage_) storage_->copyAll(cal);

  portENTER_CRITICAL(&mux_);
  sweep_active_ = false;
  for (int i = 0; i < NUM_CH; i++) {
    uint16_t home = storage_ ? cal[i].pulse_home : PWM_DEFAULT_HOME;
    home = constrain(home, kSafeMin[i], kSafeMax[i]);
    cur_pulse_[i] = tgt_pulse_[i] = last_written_[i] = home;
  }
  portEXIT_CRITICAL(&mux_);
}

void ServoHal::setTargetPulse(int idx, uint16_t pulse) {
  if (idx < 0 || idx >= NUM_CH) return;
  uint16_t clamped = constrain(pulse, kSafeMin[idx], kSafeMax[idx]);
  portENTER_CRITICAL(&mux_);
  tgt_pulse_[idx] = clamped;
  portEXIT_CRITICAL(&mux_);
}

void ServoHal::adjustFirst16Degrees(int degrees, bool from_home) {
  CalibEntry cal[NUM_CH];
  if (storage_) storage_->copyAll(cal);
  ServoSnapshot current = snapshot();

  uint16_t next_tgt[NUM_PCA_CH];
  for (int i = 0; i < NUM_PCA_CH; i++) {
    uint16_t home = storage_ ? cal[i].pulse_home : PWM_DEFAULT_HOME;
    home = constrain(home, kSafeMin[i], kSafeMax[i]);
    uint16_t base = from_home ? home : current.tgt[i];
    float p = (float)base + degrees * kSimSign[i] * kTickPerDeg[i];
    float lo = kSafeMin[i], hi = kSafeMax[i];
    if (storage_ && cal[i].pulse_min < cal[i].pulse_max) {
      lo = fmaxf(lo, (float)cal[i].pulse_min);
      hi = fminf(hi, (float)cal[i].pulse_max);
    }
    if (lo > hi) {
      next_tgt[i] = home;
    } else {
      next_tgt[i] = (uint16_t)lroundf(constrain(p, lo, hi));
    }
  }

  portENTER_CRITICAL(&mux_);
  for (int i = 0; i < NUM_PCA_CH; i++) tgt_pulse_[i] = next_tgt[i];
  portEXIT_CRITICAL(&mux_);
}

void ServoHal::applyPoseRad(const float* rad_angles) {
  if (!rad_angles) return;
  CalibEntry cal[NUM_CH];
  if (storage_) storage_->copyAll(cal);

  uint16_t next_tgt[NUM_CH];
  for (int i = 0; i < NUM_CH; i++) {
    uint16_t home = storage_ ? cal[i].pulse_home : PWM_DEFAULT_HOME;
    float p = (float)home + rad_angles[i] * kSimSign[i] * 57.29578f * kTickPerDeg[i];
    float lo = kSafeMin[i], hi = kSafeMax[i];
    if (storage_ && cal[i].pulse_min < cal[i].pulse_max) {
      lo = fmaxf(lo, (float)cal[i].pulse_min);
      hi = fminf(hi, (float)cal[i].pulse_max);
    }
    if (lo > hi) {
      next_tgt[i] = constrain(home, kSafeMin[i], kSafeMax[i]);
    } else {
      next_tgt[i] = (uint16_t)lroundf(constrain(p, lo, hi));
    }
  }

  portENTER_CRITICAL(&mux_);
  for (int i = 0; i < NUM_CH; i++) tgt_pulse_[i] = next_tgt[i];
  portEXIT_CRITICAL(&mux_);
}

void ServoHal::applyRawRad(const float* rad_angles, const int8_t* dir_override) {
  // Goc dau vao da o dung truc MJCF (RlWalkController/CPG da dao sign noi bo).
  // Chi ap dung dir_override (+1/-1) de bu huong lap phan cung thuc te.
  if (!rad_angles) return;
  CalibEntry cal[NUM_CH];
  if (storage_) storage_->copyAll(cal);

  uint16_t next_tgt[NUM_CH];
  for (int i = 0; i < NUM_CH; i++) {
    uint16_t home = storage_ ? cal[i].pulse_home : PWM_DEFAULT_HOME;
    float dir = (dir_override ? (float)dir_override[i] : 1.0f);
    if (dir >= 0.0f) dir = 1.0f; else dir = -1.0f;
    float p = (float)home + rad_angles[i] * dir * 57.29578f * kTickPerDeg[i];
    float lo = kSafeMin[i], hi = kSafeMax[i];
    if (storage_ && cal[i].pulse_min < cal[i].pulse_max) {
      lo = fmaxf(lo, (float)cal[i].pulse_min);
      hi = fminf(hi, (float)cal[i].pulse_max);
    }
    if (lo > hi) {
      next_tgt[i] = constrain(home, kSafeMin[i], kSafeMax[i]);
    } else {
      next_tgt[i] = (uint16_t)lroundf(constrain(p, lo, hi));
    }
  }

  portENTER_CRITICAL(&mux_);
  for (int i = 0; i < NUM_CH; i++) tgt_pulse_[i] = next_tgt[i];
  portEXIT_CRITICAL(&mux_);
}

void ServoHal::stopAll() {
  portENTER_CRITICAL(&mux_);
  sweep_active_ = false;
  for (int i = 0; i < NUM_CH; i++) tgt_pulse_[i] = cur_pulse_[i];
  portEXIT_CRITICAL(&mux_);
}

void ServoHal::startSweep(int ch, int to_pulse, int step, uint32_t hold_ms) {
  if (ch < 0 || ch >= NUM_CH) return;
  portENTER_CRITICAL(&mux_);
  sweep_ch_ = ch;
  sweep_to_ = constrain(to_pulse, (int)kSafeMin[ch], (int)kSafeMax[ch]);
  sweep_step_ = max(1, step);
  sweep_hold_ms_ = max(20UL, (unsigned long)hold_ms);
  sweep_last_ms_ = millis();
  sweep_active_ = true;
  portEXIT_CRITICAL(&mux_);
}

void ServoHal::sweepTickLocked(uint32_t now_ms) {
  if (!sweep_active_) return;
  if (now_ms - sweep_last_ms_ < sweep_hold_ms_) return;
  sweep_last_ms_ = now_ms;

  int ch = sweep_ch_;
  uint16_t t = tgt_pulse_[ch];
  if ((int)t < sweep_to_) {
    t = (uint16_t)min((int)t + sweep_step_, sweep_to_);
  } else if ((int)t > sweep_to_) {
    t = (uint16_t)max((int)t - sweep_step_, sweep_to_);
  }
  tgt_pulse_[ch] = t;
  if ((int)t == sweep_to_) sweep_active_ = false;
}

void ServoHal::writePulseHW(int idx, uint16_t pulse) {
  pulse = constrain(pulse, (uint16_t)PWM_HARD_LO, (uint16_t)PWM_HARD_HI);
  const uint32_t max_duty = (1UL << SERVO_LEDC_RES) - 1UL;
  if (idx == SHOULDER_RIGHT_CH) {
    ledcWrite(SHOULDER_RIGHT_GPIO, (uint32_t)pulse * max_duty / 4096UL);
  } else if (idx < NUM_PCA_CH) {
    if (pca_ok_ && i2c_mutex_ && xSemaphoreTake(i2c_mutex_, portMAX_DELAY) == pdTRUE) {
      pca_.setPWM(idx, 0, pulse);
      xSemaphoreGive(i2c_mutex_);
    }
  } else {
    ledcWrite(NECK_GPIO, (uint32_t)pulse * max_duty / 4096UL);
  }
}

void ServoHal::tick(uint32_t now_ms, bool kill_active) {
  uint16_t to_write[NUM_CH];
  bool dirty[NUM_CH];

  portENTER_CRITICAL(&mux_);
  if (kill_active) {
    sweep_active_ = false;
    for (int i = 0; i < NUM_CH; i++) tgt_pulse_[i] = cur_pulse_[i];
  } else {
    sweepTickLocked(now_ms);
  }

  for (int i = 0; i < NUM_CH; i++) {
    int16_t err = (int16_t)tgt_pulse_[i] - (int16_t)cur_pulse_[i];
    if (abs(err) <= INT_SPEED_TICK) {
      cur_pulse_[i] = tgt_pulse_[i];
    } else {
      cur_pulse_[i] = (uint16_t)((int16_t)cur_pulse_[i] + (err > 0 ? INT_SPEED_TICK : -INT_SPEED_TICK));
    }
    dirty[i] = (cur_pulse_[i] != last_written_[i]);
    if (dirty[i]) {
      to_write[i] = cur_pulse_[i];
      last_written_[i] = cur_pulse_[i];
    }
  }
  portEXIT_CRITICAL(&mux_);

  // Ghi phan cung ngoai critical section (an toan cho I2C mutex)
  for (int i = 0; i < NUM_CH; i++) {
    if (dirty[i]) writePulseHW(i, to_write[i]);
  }
}

uint16_t ServoHal::getTargetPulse(int idx) const {
  if (idx < 0 || idx >= NUM_CH) return 0;
  portENTER_CRITICAL(&mux_);
  uint16_t v = tgt_pulse_[idx];
  portEXIT_CRITICAL(&mux_);
  return v;
}

bool ServoHal::allReached() const {
  bool reached = true;
  portENTER_CRITICAL(&mux_);
  for (int i = 0; i < NUM_CH; i++) {
    if (cur_pulse_[i] != tgt_pulse_[i]) {
      reached = false;
      break;
    }
  }
  portEXIT_CRITICAL(&mux_);
  return reached;
}

ServoSnapshot ServoHal::snapshot() const {
  ServoSnapshot s;
  portENTER_CRITICAL(&mux_);
  memcpy(s.cur, cur_pulse_, sizeof(s.cur));
  memcpy(s.tgt, tgt_pulse_, sizeof(s.tgt));
  s.sweep_active = sweep_active_;
  portEXIT_CRITICAL(&mux_);
  return s;
}
