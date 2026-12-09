#include <WiFi.h>
#include <WebSocketsClient.h>
#include <esp_system.h>
#include <Preferences.h>
#include <math.h>
#include "Comms.h"

// features/configs/robot_config.yaml: protocol.sensor_report_hz = 10, heartbeat_interval = 1.0
#define SENSOR_INTERVAL_MS 100
#define STATUS_INTERVAL_MS 1000

static const char kApPasswordChars[] =
    "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789";
static const size_t kApPasswordLength = 12;

static void generateApPassword(char* password, size_t buffer_size) {
  const size_t char_count = sizeof(kApPasswordChars) - 1;
  for (size_t i = 0; i + 1 < buffer_size; ++i) {
    password[i] = kApPasswordChars[esp_random() % char_count];
  }
  password[buffer_size - 1] = '\0';
}

static bool loadOrCreateApPassword(char* password, size_t buffer_size) {
  Preferences preferences;
  if (!preferences.begin("humanoid17", false)) return false;

  String stored_password = preferences.getString("ap_password", "");
  if (stored_password.length() == kApPasswordLength) {
    stored_password.toCharArray(password, buffer_size);
    preferences.end();
    return true;
  }

  generateApPassword(password, buffer_size);
  bool stored = preferences.putString("ap_password", password) > 0;
  preferences.end();
  return stored;
}

static WebSocketsClient webSocket;
static Comms* g_comms = nullptr;

void onWebSocketEvent(WStype_t type, uint8_t* payload, size_t length) {
  if (g_comms == nullptr) return;
  switch (type) {
    case WStype_CONNECTED:
      g_comms->onConnected();
      break;
    case WStype_DISCONNECTED:
      Serial.println("[Comms] WebSocket disconnected");
      break;
    case WStype_ERROR:
      Serial.println("[Comms] WebSocket error");
      break;
    case WStype_TEXT:
      g_comms->handleText(payload, length);
      break;
    default:
      break;
  }
}

void Comms::onConnected() {
  Serial.println("[Comms] WebSocket connected");
  if (safety_) safety_->kick();
  state_ = "ready";
  sendStatus();
  sendConfig();
}

Comms::Comms()
    : port_(8080), ap_started_(false), servo_(nullptr), motion_(nullptr),
      safety_(nullptr), gait_(nullptr), last_battery_(0.0f), state_("boot"),
      pending_status_(false), last_sensor_ms_(0),
      last_status_ms_(0) {
  last_imu_ = ImuData();
  last_imu_.quat[0] = 1.0f;
}

void Comms::begin(const char* ap_ssid, const char* host, uint16_t port,
                  ServoDriver* servo, MotionPlayer* motion, Safety* safety,
                  GaitController* gait) {
  strncpy(ap_ssid_, ap_ssid, sizeof(ap_ssid_) - 1);
  ap_ssid_[sizeof(ap_ssid_) - 1] = '\0';
  strncpy(host_, host, sizeof(host_) - 1); host_[sizeof(host_) - 1] = '\0';
  port_ = port;
  servo_ = servo;
  motion_ = motion;
  safety_ = safety;
  gait_ = gait;
  g_comms = this;

  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);

  const IPAddress ap_ip(192, 168, 4, 1);
  const IPAddress ap_subnet(255, 255, 255, 0);
  char ap_password[kApPasswordLength + 1];
  if (!loadOrCreateApPassword(ap_password, sizeof(ap_password))) {
    Serial.println("[Comms] Failed to load or save AP password");
    state_ = "error";
    return;
  }
  if (!WiFi.softAPConfig(ap_ip, ap_ip, ap_subnet) ||
      !WiFi.softAP(ap_ssid_, ap_password, 1, false, 1)) {
    Serial.println("[Comms] Failed to start WiFi access point");
    state_ = "error";
    return;
  }
  ap_started_ = true;
  Serial.printf("[Comms] AP SSID: %s\n", ap_ssid_);
  Serial.printf("[Comms] AP password: %s\n", ap_password);
  Serial.printf("[Comms] AP IP: %s\n", WiFi.softAPIP().toString().c_str());
  Serial.printf("[Comms] Hub target: %s:%u\n", host_, port_);

  webSocket.begin(host_, port_, "/ws/robot");
  webSocket.setReconnectInterval(1000);
  webSocket.onEvent(onWebSocketEvent);
  webSocket.enableHeartbeat(15000, 3000, 2);

  last_sensor_ms_ = millis();
  last_status_ms_ = millis();
}

bool Comms::connected() const { return webSocket.isConnected(); }

void Comms::loop() {
  if (!ap_started_) return;
  webSocket.loop();

  unsigned long now = millis();

  if (pending_status_ || (now - last_status_ms_ >= STATUS_INTERVAL_MS)) {
    last_status_ms_ = now;
    pending_status_ = false;
    sendStatus();
  }

  if (now - last_sensor_ms_ >= SENSOR_INTERVAL_MS) {
    last_sensor_ms_ = now;
    sendSensor();
  }
}

void Comms::requestStatus() { pending_status_ = true; }

void Comms::sendJson(JsonDocument& doc) {
  char buf[2048];
  size_t n = serializeJson(doc, buf, sizeof(buf));
  webSocket.sendTXT(buf, n);
}

void Comms::handleText(uint8_t* payload, size_t length) {
  StaticJsonDocument<2048> doc;
  DeserializationError err = deserializeJson(doc, payload, length);
  if (err) {
    sendError("bad_json", err.c_str());
    return;
  }

  // Ho tro ca giao thuc cu ("type") va lenh moi ("cmd"); uu tien "cmd".
  const char* cmd = doc["cmd"] | "";
  if (cmd == nullptr || cmd[0] == '\0') cmd = doc["type"] | "";
  if (safety_) safety_->kick();  // moi lenh hop le reset watchdog

  if (strcmp(cmd, "set_joints") == 0) {
    JsonArray arr = doc["angles"].as<JsonArray>();
    float angles[ROBOT17_NUM_JOINTS];
    int i = 0;
    for (JsonVariant v : arr) {
      if (i >= ROBOT17_NUM_JOINTS) break;
      float a = v | 0.0f;
      if (isnan(a) || fabsf(a) > 10.0f) a = 0.0f;  // du lieu loi -> bo qua
      angles[i++] = a;
    }
    if (i != ROBOT17_NUM_JOINTS) {
      sendError("bad_angles", "Expected 17 angles");
      return;
    }
    float speed = doc["speed"] | 1.0f;
    if (gait_) gait_->abort();  // lenh tay uu tien hon gait
    if (motion_) motion_->stop();
    if (servo_) servo_->setTargets(angles, ROBOT17_NUM_JOINTS, speed);
    state_ = "running";
  } else if (strcmp(cmd, "motion") == 0) {
    const char* name = doc["name"] | "";
    if (gait_) gait_->abort();
    if (motion_ && motion_->play(name)) {
      state_ = "running";
    } else {
      sendError("invalid_motion", name);
    }
  } else if (strcmp(cmd, "home") == 0) {
    if (gait_) gait_->abort();
    if (motion_) motion_->stop();
    if (servo_) servo_->homeAll();
    state_ = "homing";
  } else if (strcmp(cmd, "stop") == 0) {
    if (gait_) gait_->abort();
    if (motion_) motion_->stop();
    if (servo_) servo_->freeze();
    state_ = "stopped";
  } else if (strcmp(cmd, "estop") == 0) {
    // Dung khan cap: huy gait/motion va dong bang tai vi tri hien tai.
    if (gait_) gait_->abort();
    if (motion_) motion_->stop();
    if (servo_) servo_->freeze();
    state_ = "error";
  } else if (strcmp(cmd, "walk") == 0) {
    float vx = doc["vx"] | 0.0f;
    float vy = doc["vy"] | 0.0f;
    float wz = doc["wz"] | 0.0f;
    if (isnan(vx)) vx = 0.0f;
    if (isnan(vy)) vy = 0.0f;
    if (isnan(wz)) wz = 0.0f;
    if (gait_) {
      if (motion_) motion_->stop();
      gait_->setVelocity(vx, vy, wz);
      state_ = "running";
    } else {
      sendError("no_gait", "Gait controller not ready");
    }
  } else if (strcmp(cmd, "stop_walk") == 0) {
    if (gait_) {
      gait_->stop();  // ramp ve tu the an toan
      state_ = "stopped";
    } else {
      sendError("no_gait", "Gait controller not ready");
    }
  } else if (strcmp(cmd, "gait_params") == 0) {
    if (gait_) {
      // Cap nhat nong tung truong (tune ngoai doi, khong nap lai code)
      GaitParams p = gait_->params();
      if (doc.containsKey("crouch"))          p.crouch = doc["crouch"].as<float>();
      if (doc.containsKey("step_period_s"))   p.step_period_s = doc["step_period_s"].as<float>();
      if (doc.containsKey("sway_roll_rad"))   p.sway_roll_rad = doc["sway_roll_rad"].as<float>();
      if (doc.containsKey("lift_knee_rad"))   p.lift_knee_rad = doc["lift_knee_rad"].as<float>();
      if (doc.containsKey("stride_hip_rad"))  p.stride_hip_rad = doc["stride_hip_rad"].as<float>();
      if (doc.containsKey("imu_kp_pitch"))    p.imu_kp_pitch = doc["imu_kp_pitch"].as<float>();
      if (doc.containsKey("imu_kd_pitch"))    p.imu_kd_pitch = doc["imu_kd_pitch"].as<float>();
      if (doc.containsKey("imu_kp_roll"))     p.imu_kp_roll = doc["imu_kp_roll"].as<float>();
      if (doc.containsKey("imu_kd_roll"))     p.imu_kd_roll = doc["imu_kd_roll"].as<float>();
      if (doc.containsKey("ramp_in_s"))       p.ramp_in_s = doc["ramp_in_s"].as<float>();
      gait_->setParams(p);  // setParams tu clamp trong gioi han an toan
      state_ = "running";
    } else {
      sendError("no_gait", "Gait controller not ready");
    }
  } else if (strcmp(cmd, "config") == 0) {
    sendConfig();
  } else if (strcmp(cmd, "task") == 0) {
    // task xu ly o hub/AI server; ESP32 chi bao da nhan
    state_ = "running";
  } else {
    sendError("unknown_type", cmd);
  }
}

void Comms::updateSensorCache(const ImuData& imu, float battery) {
  last_imu_ = imu;
  last_battery_ = battery;
}

void Comms::sendStatus() {
  if (!webSocket.isConnected()) return;
  StaticJsonDocument<256> doc;
  doc["type"] = "status";
  doc["state"] = state_;
  doc["wifi_rssi"] = WiFi.RSSI();
  doc["uptime"] = millis() / 1000.0f;
  doc["hub_connected"] = webSocket.isConnected();
  sendJson(doc);
}

void Comms::sendSensor() {
  if (!webSocket.isConnected() || servo_ == nullptr) return;

  StaticJsonDocument<1024> doc;
  doc["type"] = "sensor";
  doc["timestamp"] = millis() / 1000.0f;

  float angles[ROBOT17_NUM_JOINTS];
  servo_->getCurrentRadArray(angles, ROBOT17_NUM_JOINTS);
  JsonArray aref = doc.createNestedArray("angles_ref");
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) aref.add(angles[i]);

  JsonObject imu = doc.createNestedObject("imu");
  JsonArray q = imu.createNestedArray("orientation");
  for (int i = 0; i < 4; i++) q.add(last_imu_.quat[i]);
  JsonArray ac = imu.createNestedArray("accel");
  for (int i = 0; i < 3; i++) ac.add(last_imu_.accel[i]);
  JsonArray gy = imu.createNestedArray("gyro");
  for (int i = 0; i < 3; i++) gy.add(last_imu_.gyro[i]);
  imu["roll"] = last_imu_.roll;
  imu["pitch"] = last_imu_.pitch;
  imu["yaw"] = last_imu_.yaw;

  doc["battery"] = last_battery_;
  doc["gait_active"] = (gait_ != nullptr) ? gait_->active() : false;
  sendJson(doc);
}

void Comms::sendConfig() {
  if (!webSocket.isConnected()) return;
  StaticJsonDocument<4096> doc;
  doc["type"] = "config_resp";
  doc["dof"] = ROBOT17_NUM_JOINTS;
  doc["pwm_frequency"] = ROBOT17_PWM_FREQ;
  doc["pulse_min"] = ROBOT17_PULSE_MIN;
  doc["pulse_max"] = ROBOT17_PULSE_MAX;

  JsonArray joints = doc.createNestedArray("joints");
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    JsonObject j = joints.createNestedObject();
    j["name"] = kRobot17Joints[i].name;
    j["min"] = kRobot17Joints[i].min_deg / RAD2DEG;
    j["max"] = kRobot17Joints[i].max_deg / RAD2DEG;
    j["home"] = kRobot17Joints[i].home_deg / RAD2DEG;
  }
  sendJson(doc);
}

void Comms::sendError(const char* code, const char* msg) {
  if (!webSocket.isConnected()) return;
  StaticJsonDocument<256> doc;
  doc["type"] = "error";
  doc["code"] = code;
  doc["message"] = msg;
  sendJson(doc);
}