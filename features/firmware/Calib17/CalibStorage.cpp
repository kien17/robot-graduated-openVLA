#include "CalibStorage.h"
#include <ArduinoJson.h>
#include "config_pins.h"

static const char* kSciNames[NUM_CH] = {
    "ankle_roll_left",      "ankle_roll_right",
    "ankle_pitch_left",     "ankle_pitch_right",
    "knee_pitch_left",      "knee_pitch_right",
    "hip_pitch_left",       "hip_pitch_right",
    "shoulder_pitch_left",  "shoulder_pitch_right",
    "elbow_yaw_left",       "elbow_yaw_right",
    "forearm_yaw_left",     "forearm_yaw_right",
    "hip_yaw_left",         "hip_yaw_right",
    "neck_yaw",
};

static const char* kVnNames[NUM_CH] = {
    "Cổ dưới chân trái", "Cổ dưới chân phải",
    "Cổ trên chân trái", "Cổ trên chân phải",
    "Đầu gối dưới chân trái", "Đầu gối dưới chân phải",
    "Đầu gối trên chân trái", "Đầu gối trên chân phải",
    "Vai trái", "Vai phải",
    "Bắp tay trái", "Bắp tay phải",
    "Cánh tay trái", "Cánh tay phải",
    "Hông trái", "Hông phải",
    "Cổ (MG90)",
};

CalibStorage::CalibStorage() : mux_(portMUX_INITIALIZER_UNLOCKED), loaded_(false) {
  for (int i = 0; i < NUM_CH; i++) {
    entries_[i].pulse_home = PWM_DEFAULT_HOME;
    entries_[i].pulse_min  = PWM_DEFAULT_MIN;
    entries_[i].pulse_max  = PWM_DEFAULT_MAX;
  }
}

void CalibStorage::begin() {
  resetDefault();
  prefs_.begin("calib17", false);
  load();
}

bool CalibStorage::load() {
  CalibEntry tmp[NUM_CH];
  size_t sz = prefs_.getBytes("chans", tmp, sizeof(tmp));
  bool ok = (sz == sizeof(tmp));
  if (ok) {
    portENTER_CRITICAL(&mux_);
    memcpy(entries_, tmp, sizeof(entries_));
    loaded_ = true;
    portEXIT_CRITICAL(&mux_);
  } else {
    loaded_ = false;
  }
  return loaded_;
}

void CalibStorage::save() {
  CalibEntry tmp[NUM_CH];
  copyAll(tmp);
  prefs_.putBytes("chans", tmp, sizeof(tmp));
  loaded_ = true;

  String j = exportJson();
  Serial.println("[calib] da luu NVS; JSON:");
  Serial.println(j);
}

void CalibStorage::resetDefault() {
  portENTER_CRITICAL(&mux_);
  for (int i = 0; i < NUM_CH; i++) {
    entries_[i].pulse_home = PWM_DEFAULT_HOME;
    entries_[i].pulse_min  = PWM_DEFAULT_MIN;
    entries_[i].pulse_max  = PWM_DEFAULT_MAX;
  }
  portEXIT_CRITICAL(&mux_);
}

CalibEntry CalibStorage::getEntry(int idx) const {
  CalibEntry e = {PWM_DEFAULT_HOME, PWM_DEFAULT_MIN, PWM_DEFAULT_MAX};
  if (idx < 0 || idx >= NUM_CH) return e;
  portENTER_CRITICAL(&mux_);
  e = entries_[idx];
  portEXIT_CRITICAL(&mux_);
  return e;
}

void CalibStorage::setMark(int idx, const char* edge, uint16_t pulse) {
  if (idx < 0 || idx >= NUM_CH || !edge) return;
  portENTER_CRITICAL(&mux_);
  if (strcmp(edge, "min") == 0)       entries_[idx].pulse_min = pulse;
  else if (strcmp(edge, "max") == 0)  entries_[idx].pulse_max = pulse;
  else if (strcmp(edge, "home") == 0) entries_[idx].pulse_home = pulse;
  portEXIT_CRITICAL(&mux_);
}

void CalibStorage::copyAll(CalibEntry* out) const {
  if (!out) return;
  portENTER_CRITICAL(&mux_);
  memcpy(out, entries_, sizeof(entries_));
  portEXIT_CRITICAL(&mux_);
}

String CalibStorage::exportJson() const {
  CalibEntry snap[NUM_CH];
  copyAll(snap);

  DynamicJsonDocument doc(8192);
  doc["version"] = 1;
  doc["updated"] = "calib-web";
  doc["pwm_frequency"] = SERVO_FREQ;
  JsonArray joints = doc.createNestedArray("joints");
  for (int i = 0; i < NUM_CH; i++) {
    JsonObject j = joints.createNestedObject();
    j["index"] = i;
    j["name"] = kSciNames[i];
    j["vn"] = kVnNames[i];
    j["channel"] = i;
    const char* driver = (i < NUM_PCA_CH) ? "pca9685" : "ledc_gpio18";
    if (i == SHOULDER_RIGHT_CH) driver = "ledc_gpio9";
    j["driver"] = driver;
    j["pulse_home"] = snap[i].pulse_home;
    j["pulse_min"] = snap[i].pulse_min;
    j["pulse_max"] = snap[i].pulse_max;
    j["direction"] = 1;
  }
  String out;
  serializeJson(doc, out);
  return out;
}

const char* CalibStorage::sciName(int idx) {
  return (idx >= 0 && idx < NUM_CH) ? kSciNames[idx] : "";
}

const char* CalibStorage::vnName(int idx) {
  return (idx >= 0 && idx < NUM_CH) ? kVnNames[idx] : "";
}
