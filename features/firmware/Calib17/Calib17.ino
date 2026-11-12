/*
 * Calib17 — Cong cu hieu chinh (calibration) 17DOF tren ESP32-S3
 *
 * - SoftAP "OttoAI-Calib" + Web server mini (khong can router/PC).
 * - Dieu khien 16 kenh PCA9685 (0x40) + co MG90 qua LEDC GPIO18.
 * - Hieu chinh pulse_min / pulse_max / pulse_home cho TUNG kenh (luu NVS).
 * - Sweep tu dong + nudge + mark MIN/MAX/HOME qua web.
 * - Pose-test IMU (MPU6050) xac nhan huong truc truoc khi chay PID thang bang.
 * - INDEX 0..15 KHOP VOI BANG MAPPING CHAN THUC TE:
 *    0 Cổ dưới chân trái   1 Cổ dưới chân phải   (ankle roll)
 *    2 Cổ trên chân trái   3 Cổ trên chân phải   (ankle pitch)
 *    4 Đầu gối dưới L/R    5 ...                 (knee pitch)
 *    6 Đầu gối trên L/R    7 ...                 (hip pitch)
 *    8 Vai L/R             9 ...                 (shoulder pitch)
 *    10 Bắp tay L/R       11 ...                 (elbow yaw)
 *    12 Cánh tay L/R      13 ...                 (forearm yaw)
 *    14 Hông L/R          15 ...                 (hip roll)
 *    16 Cổ MG90 (LEDC GPIO18, chưa lắp thi bo trong)
 *    GHI CHU: vai phai (kenh 9) da noi TRUC TIEP GPIO9 LEDC (PCA ch9 hong).
 *
 * Libraries (Arduino Library Manager):
 *   - Adafruit PWM Servo Driver Library
 *   - ArduinoJson (v6)
 */

#include <WiFi.h>
#include <WebServer.h>
#include <Adafruit_PWMServoDriver.h>
#include <Preferences.h>
#include <ArduinoJson.h>
#include <Wire.h>

#include "config_pins.h"
#include "motion_types.h"

// ===========================================================================
// Dinh nghia kenh
// ===========================================================================
#define NUM_CH           17
#define NUM_PCA_CH       16
#define INT_SPEED_TICK   8            // max tick / chu ky 20ms (toc do noi suy)
#define JSON_DOC_MAX     8192

// Gioi han an toan theo tung kenh (dinh nghia trong config_pins.h).
// Kenh 9 (vai phai) bi clamp hep de tranh servo vang ra ngoai co cau.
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

struct CalibEntry {
  uint16_t pulse_home;
  uint16_t pulse_min;
  uint16_t pulse_max;
};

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

// ===========================================================================
// Trang thai
// ===========================================================================
Adafruit_PWMServoDriver pca(PCA9685_ADDR);
WebServer server(80);
Preferences prefs;
SemaphoreHandle_t g_mutex;

CalibEntry cal[NUM_CH];
uint16_t cur_pulse[NUM_CH];
uint16_t tgt_pulse[NUM_CH];
uint16_t last_written[NUM_CH];
bool cal_loaded = false;

// Sweep auto
volatile bool sweep_active = false;
volatile int   sweep_ch = 0;
volatile int   sweep_to = 0;
volatile int   sweep_step = 5;
volatile uint32_t sweep_hold_ms = 120;
volatile uint32_t sweep_last_ms = 0;

// IMU
bool mpu_ok = false;
float cur_ax = 0, cur_ay = 0, cur_az = 0;
float cur_gx = 0, cur_gy = 0, cur_gz = 0;

// ===========================================================================
// Xu ly servo
// ===========================================================================
static uint16_t angleToPulse(int angle) {
  angle = constrain(angle, 0, 180);
  return (uint16_t)map(angle, 0, 180, PWM_DEFAULT_MIN, PWM_DEFAULT_MAX);
}

static void writePulseHW(int idx, uint16_t pulse) {
  pulse = constrain(pulse, (uint16_t)PWM_HARD_LO, (uint16_t)PWM_HARD_HI);
  if (idx == SHOULDER_RIGHT_CH) {
    // LEDC: 65535 (16-bit) = toan bo chu ky 20ms @50Hz = 4096 tick PCA
    ledcWrite(SHOULDER_RIGHT_GPIO, (uint32_t)pulse * 65535UL / 4096UL);
  } else if (idx < NUM_PCA_CH) {
    pca.setPWM(idx, 0, pulse);
  } else {
    // LEDC: 65535 (16-bit) = toan bo chu ky 20ms @50Hz = 4096 tick PCA
    ledcWrite(NECK_GPIO, (uint32_t)pulse * 65535UL / 4096UL);
  }
}

static void setTargetPulse(int idx, uint16_t pulse) {
  if (idx < 0 || idx >= NUM_CH) return;
  tgt_pulse[idx] = constrain(pulse, kSafeMin[idx], kSafeMax[idx]);
}

// Sweep: cap nhat target moi hold_ms mot buoc (chay trong task servo, dang giu mutex)
static void sweepTick(uint32_t now) {
  if (!sweep_active) return;
  if (now - sweep_last_ms < sweep_hold_ms) return;
  sweep_last_ms = now;

  int ch = (int)sweep_ch;
  int to = (int)sweep_to;
  int step = (int)sweep_step;
  uint16_t t = tgt_pulse[ch];
  if (t < to) {
    t = (uint16_t)min((int)t + step, to);
  } else if (t > to) {
    t = (uint16_t)max((int)t - step, to);
  }
  tgt_pulse[ch] = t;
  if ((int)t == to) sweep_active = false;
}

// ===========================================================================
// Dong tac (dong bo voi rx238_interactive_benchmark.py)
// Goc khop (rad) theo quy uoc mo phong -> tick = HOME + goc(do) * k.
// Bang HKD: dir mo phong = +1 cho moi khop sau khi dao truc, nen chi can
// dao dau cac khop bi dao (kSimSign) tu cac dong tac viet kieu "trai = phai".
// ===========================================================================
static const float kTickPerDeg[NUM_CH] = {
  1.3f, 1.7f, 1.7f, 1.7f, 1.7f, 1.7f, 1.7f, 1.7f,
  1.7f, 1.7f, 1.7f, 1.7f, 1.7f, 1.7f, 1.7f, 1.7f,
  1.3f
};
static const int8_t kSimSign[NUM_CH] = {
  -1, -1, -1, -1, 1, -1, 1, -1,
   1,  1,  1,  1, 1,  1, 1,  1,
   1
};

static const char* kPhaseNames[] = {"idle", "prep", "run", "settle", "rest"};

volatile MotionPhase mo_phase = MP_IDLE;
MotionKind mo_kind = MK_NONE;
float    mo_param = 0;
float    mo_dur_s = 0;
uint32_t mo_phase_ms = 0;
uint32_t mo_rest_ms = MOTION_REST_DEFAULT_MS;

static uint16_t jointPulse(int i, float rad) {
  float p = cal[i].pulse_home + rad * kSimSign[i] * 57.29578f * kTickPerDeg[i];
  float lo = kSafeMin[i], hi = kSafeMax[i];
  if (cal[i].pulse_min < cal[i].pulse_max) {
    lo = fmaxf(lo, (float)cal[i].pulse_min);
    hi = fminf(hi, (float)cal[i].pulse_max);
  }
  if (lo > hi) return constrain(cal[i].pulse_home, kSafeMin[i], kSafeMax[i]);
  return (uint16_t)lroundf(constrain(p, lo, hi));
}

static void applyPose(const float* a) {
  for (int i = 0; i < NUM_CH; i++) tgt_pulse[i] = jointPulse(i, a[i]);
}

static bool motionName(const char* n, MotionKind& k) {
  if (!strcmp(n, "home")) k = MK_HOME;
  else if (!strcmp(n, "wave")) k = MK_WAVE;
  else if (!strcmp(n, "bow")) k = MK_BOW;
  else if (!strcmp(n, "squat")) k = MK_SQUAT;
  else if (!strcmp(n, "walk")) k = MK_WALK;
  else if (!strcmp(n, "turn_left") || !strcmp(n, "turn_right")) k = MK_TURN;
  else return false;
  return true;
}

// Pose theo thoi gian t (giay); a[] la rad, dung quy uoc cua benchmark.
static void motionPose(MotionKind k, float t, float dur, float param, float* a) {
  for (int i = 0; i < NUM_CH; i++) a[i] = 0;
  float ph = (dur > 0) ? t / dur : 0;
  float f = sinf(ph * PI);
  switch (k) {
    case MK_WAVE: {
      float wp = (ph - 0.25f) / 0.50f;
      float prog;
      if (ph < 0.25f) prog = ph / 0.25f;
      else if (ph < 0.75f) prog = 1.0f;
      else prog = (1.0f - ph) / 0.25f;
      a[J_SP_R] = 1.2f * prog;
      a[J_EY_R] = -0.8f * prog;
      if (ph >= 0.25f && ph < 0.75f) {
        // cang tay lac 3 lan quanh vi tri can bang -0.5 rad
        a[J_FY_R] = -0.5f - 0.25f * sinf(wp * 6 * PI);
        a[J_NECK] = 0.2f * cosf(wp * 4 * PI);
      } else {
        a[J_FY_R] = -0.5f * prog;
        a[J_NECK] = 0.2f * prog;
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
    case MK_TURN: {
      // param = goc co dau (rad): trai > 0, phai < 0. Hong khong dung de quay.
      a[J_NECK] = -(param * 0.3f) * f;
      a[J_KP_L] = 0.15f * sinf(ph * 4 * PI);
      a[J_KP_R] = 0.15f * cosf(ph * 4 * PI);
      break;
    }
    default:
      break;
  }
}

static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Goi khi dang giu mutex. Tra ve nullptr neu bat dau duoc, nguoc lai la ten loi.
static const char* motionStart(const char* name, float param, uint32_t rest_ms, bool kill) {
  MotionKind k;
  if (!motionName(name, k)) return "name";
  if (kill) return "kill";
  if (mo_phase != MP_IDLE) return (mo_phase == MP_REST) ? "rest" : "busy";

  float dur = 3.0f, p = 0;
  switch (k) {
    case MK_HOME: dur = 0.05f; break;
    case MK_WAVE: case MK_BOW: case MK_SQUAT:
      dur = clampf(param > 0 ? param : 3.0f, 2.0f, 6.0f);
      break;
    case MK_WALK: {
      float dist = clampf(param > 0 ? param : 0.5f, 0.15f, 1.5f);
      dur = fmaxf(1.0f, roundf(dist / 0.30f));   // 1 chu ky = 1 s
      break;
    }
    case MK_TURN: {
      float deg = clampf(param > 0 ? param : 30.0f, 5.0f, 90.0f);
      p = deg * PI / 180.0f * (strcmp(name, "turn_left") == 0 ? 1.0f : -1.0f);
      dur = fmaxf(1.5f, deg / 25.0f);
      break;
    }
    default: break;
  }
  sweep_active = false;
  mo_kind = k;
  mo_param = p;
  mo_dur_s = dur;
  mo_rest_ms = min(rest_ms, (uint32_t)MOTION_REST_MAX_MS);
  mo_phase_ms = millis();
  mo_phase = MP_PREP;
  return nullptr;
}

static void motionAbort() {
  mo_phase = MP_IDLE;
  mo_kind = MK_NONE;
}

static void motionTick(uint32_t now) {
  if (mo_phase == MP_IDLE) return;
  uint32_t el = now - mo_phase_ms;
  float a[NUM_CH];

  switch (mo_phase) {
    case MP_PREP: {
      motionPose(MK_NONE, 0, 0, 0, a);
      applyPose(a);
      bool reached = true;
      for (int i = 0; i < NUM_CH; i++) if (cur_pulse[i] != tgt_pulse[i]) { reached = false; break; }
      if ((reached && el >= MOTION_PREP_MIN_MS) || el >= MOTION_PREP_MAX_MS) {
        mo_phase = MP_RUN;
        mo_phase_ms = now;
      }
      break;
    }
    case MP_RUN: {
      float t = el / 1000.0f;
      if (t >= mo_dur_s) {
        mo_phase = MP_SETTLE;
        mo_phase_ms = now;
        break;
      }
      motionPose(mo_kind, t, mo_dur_s, mo_param, a);
      applyPose(a);
      break;
    }
    case MP_SETTLE: {
      motionPose(MK_NONE, 0, 0, 0, a);
      applyPose(a);
      if (el >= MOTION_SETTLE_MS) {
        mo_phase = MP_REST;
        mo_phase_ms = now;
      }
      break;
    }
    case MP_REST:
      if (el >= mo_rest_ms) {
        mo_phase = MP_IDLE;
        mo_kind = MK_NONE;
      }
      break;
    default:
      break;
  }
}

static void taskServo(void* arg) {
  TickType_t last = xTaskGetTickCount();
  const TickType_t period = pdMS_TO_TICKS(1000 / 50);

  for (;;) {
    uint32_t now = millis();
    bool kill = (digitalRead(KILL_PIN) == LOW);

    if (xSemaphoreTake(g_mutex, portMAX_DELAY) == pdTRUE) {
      if (kill) {
        for (int i = 0; i < NUM_CH; i++) tgt_pulse[i] = cur_pulse[i];
        sweep_active = false;
        motionAbort();
      } else {
        sweepTick(now);
        motionTick(now);
      }

      for (int i = 0; i < NUM_CH; i++) {
        int16_t err = (int16_t)tgt_pulse[i] - (int16_t)cur_pulse[i];
        if (abs(err) <= INT_SPEED_TICK) {
          cur_pulse[i] = tgt_pulse[i];
        } else {
          cur_pulse[i] = (uint16_t)((int16_t)cur_pulse[i] + (err > 0 ? INT_SPEED_TICK : -INT_SPEED_TICK));
        }
        if (cur_pulse[i] != last_written[i]) {
          writePulseHW(i, cur_pulse[i]);
          last_written[i] = cur_pulse[i];
        }
      }
      xSemaphoreGive(g_mutex);
    }

    vTaskDelayUntil(&last, period);
  }
}

// ===========================================================================
// JSON helpers (khai bao truoc khi su dung ben duoi)
// ===========================================================================
String exportJson();

// ===========================================================================
// NVS
// ===========================================================================
static void loadCal() {
  size_t sz = prefs.getBytes("chans", &cal, sizeof(cal));
  cal_loaded = (sz == sizeof(cal));
}

static void saveCal() {
  prefs.putBytes("chans", &cal, sizeof(cal));
  cal_loaded = true;
  String j = exportJson();
  Serial.println("[calib] da luu NVS; JSON:");
  Serial.println(j);
}

static void resetCalDefault() {
  for (int i = 0; i < NUM_CH; i++) {
    cal[i].pulse_home = PWM_DEFAULT_HOME;
    cal[i].pulse_min = PWM_DEFAULT_MIN;
    cal[i].pulse_max = PWM_DEFAULT_MAX;
  }
  sweep_active = false;
}

// ===========================================================================
// IMU (MPU6050) — doc raw cho pose-test
// ===========================================================================
static bool mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

static bool mpuReadBytes(uint8_t reg, uint8_t* buf, uint8_t len) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU6050_ADDR, (int)len) != len) return false;
  for (uint8_t i = 0; i < len; i++) buf[i] = Wire.read();
  return true;
}

static void initIMU() {
  uint8_t who = 0;
  mpu_ok = mpuReadBytes(0x75, &who, 1) && (who == 0x68);
  if (!mpu_ok) return;
  mpuWrite(0x6B, 0x00);   // wake
  mpuWrite(0x1C, 0x00);   // accel +-2g
  mpuWrite(0x1B, 0x00);   // gyro +-250dps
  delay(50);
}

static void readIMU() {
  if (!mpu_ok) return;
  uint8_t buf[14];
  if (!mpuReadBytes(0x3B, buf, 14)) return;
  int16_t ax = (int16_t)((buf[0] << 8) | buf[1]);
  int16_t ay = (int16_t)((buf[2] << 8) | buf[3]);
  int16_t az = (int16_t)((buf[4] << 8) | buf[5]);
  int16_t gx = (int16_t)((buf[8] << 8) | buf[9]);
  int16_t gy = (int16_t)((buf[10] << 8) | buf[11]);
  int16_t gz = (int16_t)((buf[12] << 8) | buf[13]);
  cur_ax = ax / 16384.0f; cur_ay = ay / 16384.0f; cur_az = az / 16384.0f;
  cur_gx = gx / 131.0f;   cur_gy = gy / 131.0f;   cur_gz = gz / 131.0f;
}

// ===========================================================================
// Xay dung JSON
// ===========================================================================
String exportJson() {
  DynamicJsonDocument doc(JSON_DOC_MAX);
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
    j["pulse_home"] = cal[i].pulse_home;
    j["pulse_min"] = cal[i].pulse_min;
    j["pulse_max"] = cal[i].pulse_max;
    j["direction"] = 1;
  }
  String out;
  serializeJson(doc, out);
  return out;
}

String stateJson() {
  DynamicJsonDocument doc(JSON_DOC_MAX);
  JsonObject wifi = doc.createNestedObject("wifi");
  wifi["ap_ip"] = WiFi.softAPIP().toString();
  wifi["clients"] = WiFi.softAPgetStationNum();

  JsonObject status = doc.createNestedObject("status");
  status["pca"] = true;
  status["mpu"] = mpu_ok;
  status["kill"] = (digitalRead(KILL_PIN) == LOW);
  status["cal_loaded"] = cal_loaded;
  status["sweep"] = sweep_active;
  status["motion"] = kPhaseNames[(int)mo_phase];

  JsonArray chans = doc.createNestedArray("channels");
  for (int i = 0; i < NUM_CH; i++) {
    JsonObject c = chans.createNestedObject();
    c["ch"] = i;
    c["name"] = kSciNames[i];
    c["vn"] = kVnNames[i];
    c["pulse_cur"] = cur_pulse[i];
    c["pulse_target"] = tgt_pulse[i];
    c["home"] = cal[i].pulse_home;
    c["min"] = cal[i].pulse_min;
    c["max"] = cal[i].pulse_max;
    c["angle"] = map(constrain(tgt_pulse[i], PWM_DEFAULT_MIN, PWM_DEFAULT_MAX),
                     PWM_DEFAULT_MIN, PWM_DEFAULT_MAX, 0, 180);
  }
  String out;
  serializeJson(doc, out);
  return out;
}

String imuJson() {
  DynamicJsonDocument doc(512);
  doc["ok"] = mpu_ok;
  doc["ax"] = cur_ax;
  doc["ay"] = cur_ay;
  doc["az"] = cur_az;
  doc["gx"] = cur_gx;
  doc["gy"] = cur_gy;
  doc["gz"] = cur_gz;
  float roll = (atan2f(cur_ay, cur_az) * 180.0f) / PI;
  float pitch = (atan2f(-cur_ax, sqrtf(cur_ay * cur_ay + cur_az * cur_az)) * 180.0f) / PI;
  doc["roll"] = roll;
  doc["pitch"] = pitch;
  String out;
  serializeJson(doc, out);
  return out;
}

// ===========================================================================
// Web API
// ===========================================================================
static void respondJson(const String& body) { server.send(200, "application/json", body); }
static void respondErr(const char* e) { server.send(400, "application/json", String("{\"err\":\"") + e + "\"}"); }

static void handleApiState() { respondJson(stateJson()); }
static void handleApiImu() {
  if (xSemaphoreTake(g_mutex, portMAX_DELAY) == pdTRUE) {
    readIMU();
    xSemaphoreGive(g_mutex);
  }
  respondJson(imuJson());
}
static void handleApiExport(){ respondJson(exportJson()); }

static void handleApiServo() {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server.arg("plain")) != DeserializationError::Ok) return respondErr("bad json");
  int ch = doc["ch"] | -1;
  if (ch < 0 || ch >= NUM_CH) return respondErr("ch");
  if (mo_phase != MP_IDLE) return respondErr("motion");
  if (doc.containsKey("pulse")) {
    setTargetPulse(ch, (uint16_t)(int)doc["pulse"]);
  } else if (doc.containsKey("angle")) {
    setTargetPulse(ch, angleToPulse((int)doc["angle"]));
  } else {
    return respondErr("pulse|angle");
  }
  respondJson("{\"ok\":true}");
}

static void handleApiMark() {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server.arg("plain")) != DeserializationError::Ok) return respondErr("bad json");
  int ch = doc["ch"] | -1;
  if (ch < 0 || ch >= NUM_CH) return respondErr("ch");
  const char* edge = doc["edge"] | "";
  uint16_t p = tgt_pulse[ch];
  if (strcmp(edge, "min") == 0) cal[ch].pulse_min = p;
  else if (strcmp(edge, "max") == 0) cal[ch].pulse_max = p;
  else if (strcmp(edge, "home") == 0) cal[ch].pulse_home = p;
  else return respondErr("edge");
  respondJson("{\"ok\":true}");
}

static void handleApiSweep() {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server.arg("plain")) != DeserializationError::Ok) return respondErr("bad json");
  int ch = doc["ch"] | -1;
  if (ch < 0 || ch >= NUM_CH) return respondErr("ch");
  if (mo_phase != MP_IDLE) return respondErr("motion");
  xSemaphoreTake(g_mutex, portMAX_DELAY);
  sweep_ch = ch;
  sweep_to = constrain((int)(doc["to"] | PWM_DEFAULT_HOME), kSafeMin[ch], kSafeMax[ch]);
  sweep_step = max(1, (int)(doc["step"] | 5));
  sweep_hold_ms = max(20UL, (uint32_t)(doc["hold"] | 120));
  sweep_last_ms = millis();
  sweep_active = true;
  xSemaphoreGive(g_mutex);
  respondJson("{\"ok\":true}");
}

static void handleApiStop() {
  xSemaphoreTake(g_mutex, portMAX_DELAY);
  sweep_active = false;
  motionAbort();
  // Giu nguyen vi tri hien tai thay vi tiep tuc noi suy toi muc tieu cu.
  for (int i = 0; i < NUM_CH; i++) tgt_pulse[i] = cur_pulse[i];
  xSemaphoreGive(g_mutex);
  respondJson("{\"ok\":true}");
}

static void handleApiMotion() {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server.arg("plain")) != DeserializationError::Ok) return respondErr("bad json");
  const char* name = doc["name"] | "";
  float param = doc["param"] | 0.0f;
  uint32_t rest = doc["rest"] | (int)MOTION_REST_DEFAULT_MS;
  xSemaphoreTake(g_mutex, portMAX_DELAY);
  const char* err = motionStart(name, param, rest, digitalRead(KILL_PIN) == LOW);
  xSemaphoreGive(g_mutex);
  if (err) return respondErr(err);
  respondJson("{\"ok\":true}");
}

static void handleApiSave() {
  xSemaphoreTake(g_mutex, portMAX_DELAY);
  saveCal();
  xSemaphoreGive(g_mutex);
  respondJson("{\"ok\":true}");
}

static void handleApiReset() {
  xSemaphoreTake(g_mutex, portMAX_DELAY);
  resetCalDefault();
  for (int i = 0; i < NUM_CH; i++) {
    uint16_t home = constrain(cal[i].pulse_home, kSafeMin[i], kSafeMax[i]);
    tgt_pulse[i] = cur_pulse[i] = last_written[i] = home;
  }
  xSemaphoreGive(g_mutex);
  respondJson("{\"ok\":true}");
}

// ===========================================================================
// Web UI (trang host tren ESP32)
// ===========================================================================
static const char PAGE_HTML[] PROGMEM = R"rawliteral(<!DOCTYPE html>
<html lang="vi"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Calib17 — Hiệu chỉnh 17DOF</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#101418;color:#e6edf3}
 header{position:sticky;top:0;background:#161b22;padding:10px 14px;border-bottom:1px solid #2d333b;z-index:9}
 .status{font:12px monospace;color:#8b949e}
 h1{font-size:18px;margin:0}
 .wrap{max-width:920px;margin:0 auto;padding:12px}
 .card{background:#161b22;border:1px solid #2d333b;border-radius:8px;padding:10px;margin-bottom:10px}
 .card h2{font-size:14px;margin:0 0 8px}
 table{width:100%;border-collapse:collapse}
 td{padding:4px 6px;vertical-align:middle;border-bottom:1px solid #21262d}
 th{font-size:11px;color:#8b949e;text-align:left}
 .sci{color:#7ee787;font:11px monospace}
 .vn{color:#d2a8ff;font-size:12px;font-weight:600}
 input[type=range]{width:100%}
 .btn{margin:2px;padding:4px 8px;border:1px solid #333;border-radius:5px;background:#21262d;color:#e6edf3;cursor:pointer;font-size:12px;user-select:none}
 .btn:hover{background:#30363d}
 .btn.warn{background:#462a1a;border-color:#7a4a1f}
 .btn.danger{background:#5c1a1a;border-color:#8a2a2a}
 .pulse{font:12px monospace;color:#79c0ff}
 .hmx{font:11px monospace;color:#8b949e;white-space:nowrap}
 textarea{width:100%;height:180px;background:#0d1117;color:#7ee787;font:11px monospace;border:1px solid #2d333b;border-radius:5px}
 .kv{color:#8b949e;font-size:13px}
 .box input{background:#0d1117;border:1px solid #2d333b;color:#e6edf3;padding:3px 6px;border-radius:4px;width:70px;text-align:center}
 #toast{position:fixed;bottom:10px;left:50%;transform:translateX(-50%);background:#1f6feb;color:#fff;padding:6px 14px;border-radius:20px;display:none;font-size:13px;z-index:10}
 .ok{color:#7ee787}
 .no{color:#f85149}
</style></head><body>
<header>
 <h1>Calib17 — ESP32-S3 · 17DOF</h1>
 <div class="status" id="st-status">đang nạp…</div>
</header>
<div class="wrap">
 <div class="card"><h2>Chung</h2>
  <span class="btn" onclick="doSave()">SAVE (NVS)</span>
  <span class="btn" onclick="doReset()">RESET tất cả</span>
  <span class="btn" onclick="doExport()">EXPORT JSON</span>
  <span style="float:right" class="kv">AP: <b id="st-ip">?</b> · client: <b id="st-cli">?</b></span>
 </div>

 <div class="card"><h2>Khớp (16× MG995 PCA9685 + cổ MG90 LEDC GPIO18)</h2>
  <table id="tbl"></table>
 </div>

 <div class="card box"><h2>Sweep tự động</h2>
  Kênh <input inputmode="numeric" id="sw-ch" value="0"> · Đến <input inputmode="numeric" id="sw-to" value="600">
  · Bước <input inputmode="numeric" id="sw-step" value="5"> · Giữ (ms) <input inputmode="numeric" id="sw-hold" value="120">
  <span class="btn" onclick="doSweep()">RUN</span> <span class="btn danger" onclick="stopSweep()">STOP</span>
 </div>

 <div class="card box"><h2>Động tác (giữ robot trên giá đỡ)</h2>
  Tham số <input inputmode="decimal" id="mo-param" value="" placeholder="mặc định"> · Nghỉ (ms) <input inputmode="numeric" id="mo-rest" value="1500">
  <div class="kv">Wave/Bow/Squat: thời gian (s) · Walk: quãng đường (m) · Turn: góc (độ). Mỗi động tác tự về HOME trước/sau và nghỉ giữa các lệnh.</div>
  <span class="btn" onclick="doMotion('wave')">Vẫy tay</span>
  <span class="btn" onclick="doMotion('bow')">Cúi chào</span>
  <span class="btn" onclick="doMotion('squat')">Squat</span>
  <span class="btn" onclick="doMotion('walk')">Đi bộ</span>
  <span class="btn" onclick="doMotion('turn_left')">Quay trái</span>
  <span class="btn" onclick="doMotion('turn_right')">Quay phải</span>
  <span class="btn" onclick="doMotion('home')">Về HOME</span>
  <span class="btn danger" onclick="stopSweep()">STOP</span>
 </div>

 <div class="card"><h2>Pose-test IMU (MPU6050)</h2>
  <div id="imuz" class="kv">đang đọc…</div>
  <div style="font-size:12px;color:#8b949e;margin-top:6px">
   Đặt robot trên sàn phẳng. MPU nằm ngang trong thân, mặt LED quay xuống → đứng yên thì <b>az ≈ -1 g</b>.
   Nghiêng về trước/sau (pitch), trái/phải (roll) để kiểm tra dấu từng trục. Ghi lại trục nào là "forward" cho PID sau này.
  </div>
 </div>

 <div class="card"><h2>EXPORT JSON (dán vào features/configs/calib/robot17_calib.json)</h2>
  <textarea id="expout" placeholder="bấm EXPORT JSON…"></textarea><br>
  <span class="btn" onclick="copyExp()">Copy</span>
 </div>
</div>
<div id="toast"></div>

<script>
let state=null, draggingCh=-1;

const $=id=>document.getElementById(id);
const toast=m=>{let t=$('toast');t.textContent=m;t.style.display='block';setTimeout(()=>t.style.display='none',1500)};
const post=async(url,obj)=>{try{let r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(obj||{})});return await r.json()}catch(e){return{}}};

function renderTable(){
 let h='<tr><th>Kênh</th><th>Khớp</th><th>Góc (0-180)</th><th>pulse cur→tgt</th><th>home/min/max</th><th>Thao tác</th></tr>';
 for(let i=0;i<state.channels.length;i++){
  const c=state.channels[i];
  h+='<tr id="row-'+c.ch+'">'
    +'<td>'+c.ch+'</td>'
    +'<td><span class="vn">'+c.vn+'</span><br><span class="sci">'+c.name+'</span></td>'
    +'<td style="min-width:140px"><input type="range" min="0" max="180" value="'+c.angle+'" data-ch="'+c.ch
    +'" oninput="sliderMove(this)" onblur="endDrag()" onmouseup="endDrag()" ontouchend="endDrag()"></td>'
    +'<td class="pulse">'+c.pulse_cur+' → '+c.pulse_target+'</td>'
    +'<td class="hmx">H '+c.home+' · M '+c.min+' · X '+c.max+'</td>'
    +'<td nowrap>'
    +'<span class="btn" onclick="nudge('+c.ch+',-10)">-10</span>'
    +'<span class="btn" onclick="nudge('+c.ch+',-1)">-1</span>'
    +'<span class="btn" onclick="goHome('+c.ch+')">HOME</span>'
    +'<span class="btn warn" onclick="mark('+c.ch+',\'home\')">Ghi HOME</span>'
    +'<span class="btn warn" onclick="mark('+c.ch+',\'min\')">MIN</span>'
    +'<span class="btn warn" onclick="mark('+c.ch+',\'max\')">MAX</span>'
    +'<span class="btn" onclick="nudge('+c.ch+',1)">+1</span>'
    +'<span class="btn" onclick="nudge('+c.ch+',10)">+10</span>'
    +'</td></tr>';
 }
 $('tbl').innerHTML=h;
}

function updateRows(){
 for(let i=0;i<state.channels.length;i++){
  const c=state.channels[i], row=$('row-'+c.ch);
  if(!row)continue;
  const sl=row.querySelector('input[type=range]');
  if(draggingCh!==c.ch && sl){ sl.value=c.angle; }
  row.querySelector('.pulse').innerHTML=c.pulse_cur+' → '+c.pulse_target;
  row.querySelector('.hmx').innerHTML='H '+c.home+' · M '+c.min+' · X '+c.max;
 }
}

function sliderMove(el){
 draggingCh=parseInt(el.dataset.ch,10);
 const angle=parseInt(el.value,10);
 state.channels[draggingCh].angle=angle;
 state.channels[draggingCh].pulse_target=Math.round(150+(angle/180)*(600-150));
 post('/api/servo',{ch:draggingCh,angle:angle});
}
function endDrag(){draggingCh=-1}
function nudge(ch,dp){
 const tgt=Math.max(80,Math.min(720,(state.channels[ch]?.pulse_target||0)+dp));
 state.channels[ch].pulse_target=tgt; state.channels[ch].angle=Math.round((tgt-150)/(600-150)*180);
 updateRows(); post('/api/servo',{ch:ch,pulse:tgt});
}
function goHome(ch){post('/api/servo',{ch:ch,pulse:state.channels[ch].home})}
function mark(ch,edge){post('/api/mark',{ch:ch,edge:edge}).then(()=>toast('đã ghi '+edge+' kênh '+ch))}
function stopSweep(){post('/api/stop').then(()=>toast('STOP sweep'))}
async function doSweep(){
 const ch=parseInt($('sw-ch').value||0), to=parseInt($('sw-to').value||600),
       step=parseInt($('sw-step').value||5), hold=parseInt($('sw-hold').value||120);
 await post('/api/sweep',{ch:ch,to:to,step:step,hold:hold});
 toast('sweep kênh '+ch+' → '+to);
}
async function doMotion(name){
 const r=await post('/api/motion',{name:name,param:parseFloat($('mo-param').value||0),rest:parseInt($('mo-rest').value||1500)});
 toast(r.ok?'chạy '+name:'không chạy: '+(r.err||'lỗi'));
}
function doSave(){post('/api/save').then(()=>toast('đã lưu NVS'))}
function doReset(){if(confirm('Reset toàn bộ calibration?'))post('/api/reset').then(()=>toast('đã reset'))}
async function doExport(){let r=await fetch('/api/export');$('expout').value=await r.text();toast('đã export')}
function copyExp(){const t=$('expout');t.select();document.execCommand('copy');toast('đã copy')}

const yn=b=>b?'<span class="ok">●</span>':'<span class="no">●</span>';

async function refresh(){
 try{
  let r=await fetch('/api/state'); state=await r.json();
  $('st-ip').textContent=state.wifi.ap_ip;
  $('st-cli').textContent=state.wifi.clients;
  const s=state.status;
  $('st-status').innerHTML='PCA '+yn(true)+' MPU '+yn(s.mpu)+' KILL '+yn(!s.kill)
   +' · calib '+(s.cal_loaded?'NVS':'default')+' · sweep '+(s.sweep?'RUN':'nghỉ')+' · motion '+s.motion;
  if(!$('tbl').rows.length) renderTable(); else updateRows();
 }catch(e){}
}

async function refreshIMU(){
 try{
  let r=await fetch('/api/imu'); let d=await r.json();
  $('imuz').innerHTML='ax '+d.ax.toFixed(2)+' · ay '+d.ay.toFixed(2)+' · az <b>'+d.az.toFixed(2)+'</b> g'
   +'<br>roll '+d.roll.toFixed(1)+'° · pitch '+d.pitch.toFixed(1)+'°'
   +(d.ok?' · <span class="ok">MPU OK</span>':' · <span class="no">MPU KHÔNG THẤY</span>');
 }catch(e){}
}
setInterval(refresh,400);
setInterval(refreshIMU,300);
refresh(); refreshIMU();
</script>
</body></html>)rawliteral";

static void handleRoot() { server.send_P(200, "text/html", PAGE_HTML); }

// ===========================================================================
// I2C scan (boot log)
// ===========================================================================
static void scanI2C() {
  Serial.print("[i2c] devices:");
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) Serial.printf(" 0x%02X", addr);
  }
  Serial.println();
}

// ===========================================================================
// setup / loop
// ===========================================================================
void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== Calib17 boot ===");

  pinMode(KILL_PIN, INPUT_PULLUP);

  g_mutex = xSemaphoreCreateMutex();

  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(I2C_CLOCK);
  scanI2C();

  if (!pca.begin()) {
    Serial.println("[FATAL] khong thay PCA9685 0x40! Kiem tra SDA=GPIO1, SCL=GPIO2, VCC=3.3V, GND chung.");
  } else {
    pca.setOscillatorFrequency(PCA9685_OSC);
    pca.setPWMFreq(SERVO_FREQ);
    pca.setOscillatorFrequency(PCA9685_OSC);  // Adafruit khuyen nghi set lai sau setPWMFreq
    pca.setPWMFreq(SERVO_FREQ);
  }

  ledcAttach(NECK_GPIO, NECK_LEDC_FREQ, NECK_LEDC_RES);
  ledcAttach(SHOULDER_RIGHT_GPIO, NECK_LEDC_FREQ, NECK_LEDC_RES);

  resetCalDefault();

  prefs.begin("calib17", false);
  loadCal();
  Serial.printf("[calib] NVS: %s\n", cal_loaded ? "da load" : "mac dinh 150/600/375");

  initIMU();
  Serial.printf("[imu] MPU6050: %s\n", mpu_ok ? "OK (0x68)" : "khong thay - bo qua");

  for (int i = 0; i < NUM_CH; i++) {
    uint16_t home = constrain(cal[i].pulse_home, kSafeMin[i], kSafeMax[i]);
    cur_pulse[i] = tgt_pulse[i] = last_written[i] = home;
  }

  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS, AP_CHANNEL);
  Serial.println("[net] SoftAP: " + String(AP_SSID) + " -> http://192.168.4.1");

  server.on("/", handleRoot);
  server.on("/api/state", handleApiState);
  server.on("/api/imu", handleApiImu);
  server.on("/api/export", handleApiExport);
  server.on("/api/servo", HTTP_POST, handleApiServo);
  server.on("/api/mark", HTTP_POST, handleApiMark);
  server.on("/api/sweep", HTTP_POST, handleApiSweep);
  server.on("/api/stop", HTTP_POST, handleApiStop);
  server.on("/api/motion", HTTP_POST, handleApiMotion);
  server.on("/api/save", HTTP_POST, handleApiSave);
  server.on("/api/reset", HTTP_POST, handleApiReset);
  server.begin();

  Serial.println("=== Calib17 ready ===");

  xTaskCreatePinnedToCore(taskServo, "servo", 4096, nullptr, 8, nullptr, 1);
}

void loop() {
  server.handleClient();
  vTaskDelay(pdMS_TO_TICKS(2));
}