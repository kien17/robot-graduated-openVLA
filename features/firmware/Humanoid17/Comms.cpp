#include <WiFi.h>
#include <WebSocketsClient.h>
#include "Comms.h"

// features/configs/robot_config.yaml: protocol.sensor_report_hz = 10, heartbeat_interval = 1.0
#define SENSOR_INTERVAL_MS 100
#define STATUS_INTERVAL_MS 1000
#define WIFI_RETRY_MS 5000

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
    : port_(8080), servo_(nullptr), motion_(nullptr), safety_(nullptr),
      last_battery_(0.0f), state_("boot"), pending_status_(false),
      last_wifi_try_ms_(0), last_sensor_ms_(0), last_status_ms_(0) {
  last_imu_ = ImuData();
  last_imu_.quat[0] = 1.0f;
}

void Comms::begin(const char* ssid, const char* pass, const char* host, uint16_t port,
                  ServoDriver* servo, MotionPlayer* motion, Safety* safety) {
  strncpy(ssid_, ssid, sizeof(ssid_) - 1); ssid_[sizeof(ssid_) - 1] = '\0';
  strncpy(pass_, pass, sizeof(pass_) - 1); pass_[sizeof(pass_) - 1] = '\0';
  strncpy(host_, host, sizeof(host_) - 1); host_[sizeof(host_) - 1] = '\0';
  port_ = port;
  servo_ = servo;
  motion_ = motion;
  safety_ = safety;
  g_comms = this;

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  ensureWifi();

  webSocket.begin(host_, port_, "/ws/robot");
  webSocket.setReconnectInterval(1000);
  webSocket.onEvent(onWebSocketEvent);
  webSocket.enableHeartbeat(15000, 3000, 2);

  last_wifi_try_ms_ = millis();
  last_sensor_ms_ = millis();
  last_status_ms_ = millis();
}

void Comms::ensureWifi() {
  if (WiFi.status() == WL_CONNECTED) return;
  unsigned long now = millis();
  if (now - last_wifi_try_ms_ < WIFI_RETRY_MS) return;
  last_wifi_try_ms_ = now;
  Serial.printf("[Comms] WiFi connecting to '%s'...\n", ssid_);
  WiFi.disconnect(true);
  WiFi.begin(ssid_, pass_);
}

bool Comms::connected() const { return webSocket.isConnected(); }

void Comms::loop() {
  ensureWifi();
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

  const char* type = doc["type"] | "";
  if (safety_) safety_->kick();  // moi lenh hop le reset watchdog

  if (strcmp(type, "set_joints") == 0) {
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
    if (motion_) motion_->stop();
    if (servo_) servo_->setTargets(angles, ROBOT17_NUM_JOINTS, speed);
    state_ = "running";
  } else if (strcmp(type, "motion") == 0) {
    const char* name = doc["name"] | "";
    if (motion_ && motion_->play(name)) {
      state_ = "running";
    } else {
      sendError("invalid_motion", name);
    }
  } else if (strcmp(type, "home") == 0) {
    if (motion_) motion_->stop();
    if (servo_) servo_->homeAll();
    state_ = "homing";
  } else if (strcmp(type, "stop") == 0) {
    if (motion_) motion_->stop();
    if (servo_) servo_->freeze();
    state_ = "stopped";
  } else if (strcmp(type, "config") == 0) {
    sendConfig();
  } else if (strcmp(type, "task") == 0) {
    // task xu ly o hub/AI server; ESP32 chi bao da nhan
    state_ = "running";
  } else {
    sendError("unknown_type", type);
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

  doc["battery"] = last_battery_;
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