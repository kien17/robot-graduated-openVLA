#include "CalibWeb.h"
#include <WiFi.h>
#include "config_pins.h"
#include "web_ui.h"

CalibWeb::CalibWeb(uint16_t port)
    : server_(port),
      storage_(nullptr),
      servo_(nullptr),
      imu_(nullptr),
      motion_(nullptr),
      camera_(nullptr),
      balance_(nullptr),
      walk_(nullptr) {
  state_buf_.reserve(6144);
}

void CalibWeb::begin(CalibStorage* storage, ServoHal* servo, ImuSensor* imu,
                     MotionEngine* motion, CameraStream* camera, BalanceController* balance,
                     RlWalkController* walk) {
  storage_ = storage;
  servo_ = servo;
  imu_ = imu;
  motion_ = motion;
  camera_ = camera;
  balance_ = balance;
  walk_ = walk;

  server_.on("/",               [this]() { handleRoot(); });
  server_.on("/api/state",      [this]() { handleApiState(); });
  server_.on("/api/imu",        [this]() { handleApiImu(); });
  server_.on("/api/export",     [this]() { handleApiExport(); });
  server_.on("/api/servo",  HTTP_POST, [this]() { handleApiServo(); });
  server_.on("/api/servo/group", HTTP_POST, [this]() { handleApiServoGroup(); });
  server_.on("/api/mark",   HTTP_POST, [this]() { handleApiMark(); });
  server_.on("/api/sweep",  HTTP_POST, [this]() { handleApiSweep(); });
  server_.on("/api/stop",   HTTP_POST, [this]() { handleApiStop(); });
  server_.on("/api/motion", HTTP_POST, [this]() { handleApiMotion(); });
  server_.on("/api/save",   HTTP_POST, [this]() { handleApiSave(); });
  server_.on("/api/reset",  HTTP_POST, [this]() { handleApiReset(); });
  server_.on("/api/balance", HTTP_POST, [this]() { handleApiBalance(); });
  server_.on("/api/walk",   HTTP_POST, [this]() { handleApiWalk(); });
  server_.on("/api/cam/snapshot", [this]() { handleApiCamSnapshot(); });

  server_.begin();
}

void CalibWeb::handleClient() {
  server_.handleClient();
}

void CalibWeb::respondJson(const String& body) {
  server_.send(200, "application/json", body);
}

void CalibWeb::respondErr(const char* err) {
  server_.send(400, "application/json", String("{\"err\":\"") + err + "\"}");
}

void CalibWeb::handleRoot() {
  server_.send_P(200, "text/html", PAGE_HTML);
}

void CalibWeb::handleApiState() {
  ServoSnapshot s_snap = servo_->snapshot();
  CalibEntry c_snap[NUM_CH];
  storage_->copyAll(c_snap);

  state_doc_.clear();
  JsonObject wifi = state_doc_.createNestedObject("wifi");
  wifi["ap_ip"]   = WiFi.softAPIP().toString();
  wifi["clients"] = WiFi.softAPgetStationNum();

  JsonObject status = state_doc_.createNestedObject("status");
  status["pca"]        = servo_->pcaOk();
  status["mpu"]        = imu_->isOk();
  status["cam"]        = camera_ ? camera_->isOk() : false;
  status["cam_ws"]     = camera_ ? camera_->isWsConnected() : false;
  status["kill"]       = (digitalRead(KILL_PIN) == LOW);
  status["cal_loaded"] = storage_->isLoaded();
  status["sweep"]      = s_snap.sweep_active;
  status["motion"]     = motion_->phaseName();

  if (balance_) {
    BalanceStatus bst = balance_->getStatus();
    BalanceConfig bcf = balance_->getConfig();
    JsonObject bal = state_doc_.createNestedObject("balance");
    bal["enabled"]     = bst.enabled;
    bal["fall_cutoff"] = bst.fall_cutoff;
    bal["pitch"]       = bst.pitch_deg;
    bal["error"]       = bst.error_deg;
    bal["output_deg"]  = bst.output_rad * 57.29578f;
    bal["kp"]          = bcf.kp;
    bal["ki"]          = bcf.ki;
    bal["kd"]          = bcf.kd;
    bal["target"]      = bcf.target_pitch;
    bal["ankle_w"]     = bcf.ankle_weight;
    bal["hip_w"]       = bcf.hip_weight;
    bal["dir"]         = bcf.dir;
  }

  if (walk_) {
    JsonObject w = state_doc_.createNestedObject("walk");
    w["active"] = walk_->active();
    w["use_rl"] = walk_->useRl();
    w["phase"]  = walk_->phase();
    w["pose_test"] = walk_->poseTestActive();
    w["pose"] = walk_->poseName();
    w["crouch_trim"] = walk_->crouchTrim();
    w["imu_roll_dir"] = (int)walk_->imuRollDir();
    w["imu_pitch_dir"] = (int)walk_->imuPitchDir();
    JsonArray jdirs = w.createNestedArray("joint_dir");
    for (int i = 0; i < NUM_CH; i++) {
      jdirs.add((int)walk_->jointDir(i));
    }
  }

  JsonArray chans = state_doc_.createNestedArray("channels");
  for (int i = 0; i < NUM_CH; i++) {
    JsonObject c = chans.createNestedObject();
    c["ch"]           = i;
    c["name"]         = CalibStorage::sciName(i);
    c["vn"]           = CalibStorage::vnName(i);
    c["pulse_cur"]    = s_snap.cur[i];
    c["pulse_target"] = s_snap.tgt[i];
    c["home"]         = c_snap[i].pulse_home;
    c["min"]          = c_snap[i].pulse_min;
    c["max"]          = c_snap[i].pulse_max;
    c["angle"]        = map(constrain(s_snap.tgt[i], PWM_DEFAULT_MIN, PWM_DEFAULT_MAX),
                            PWM_DEFAULT_MIN, PWM_DEFAULT_MAX, 0, 180);
  }

  state_buf_ = "";
  serializeJson(state_doc_, state_buf_);
  respondJson(state_buf_);
}

void CalibWeb::handleApiImu() {
  ImuSample s = imu_->snapshot();

  StaticJsonDocument<384> doc;
  doc["ok"]    = s.ok;
  doc["ax"]    = s.ax;
  doc["ay"]    = s.ay;
  doc["az"]    = s.az;
  doc["gx"]    = s.gx;
  doc["gy"]    = s.gy;
  doc["gz"]    = s.gz;
  doc["roll"]  = s.roll_deg;
  doc["pitch"] = s.pitch_deg;

  String out;
  serializeJson(doc, out);
  respondJson(out);
}

void CalibWeb::handleApiExport() {
  respondJson(storage_->exportJson());
}

void CalibWeb::handleApiServo() {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server_.arg("plain")) != DeserializationError::Ok) {
    return respondErr("bad json");
  }
  int ch = doc["ch"] | -1;
  if (ch < 0 || ch >= NUM_CH) return respondErr("ch");
  if (motion_->phase() != MP_IDLE) return respondErr("motion");

  if (doc.containsKey("pulse")) {
    servo_->setTargetPulse(ch, (uint16_t)(int)doc["pulse"]);
  } else if (doc.containsKey("angle")) {
    servo_->setTargetPulse(ch, ServoHal::angleToPulse((int)doc["angle"]));
  } else {
    return respondErr("pulse|angle");
  }
  respondJson("{\"ok\":true}");
}

void CalibWeb::handleApiServoGroup() {
  StaticJsonDocument<128> doc;
  if (deserializeJson(doc, server_.arg("plain")) != DeserializationError::Ok) {
    return respondErr("bad json");
  }
  if (motion_->phase() != MP_IDLE) return respondErr("motion");
  if (servo_->snapshot().sweep_active) return respondErr("sweep");
  if (digitalRead(KILL_PIN) == LOW) return respondErr("kill");

  const char* action = doc["action"] | "";
  if (strcmp(action, "plus10_home") == 0) {
    servo_->adjustFirst16Degrees(10, true);
  } else if (strcmp(action, "minus10_current") == 0) {
    servo_->adjustFirst16Degrees(-10, false);
  } else {
    return respondErr("action");
  }
  respondJson("{\"ok\":true}");
}

void CalibWeb::handleApiMark() {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server_.arg("plain")) != DeserializationError::Ok) {
    return respondErr("bad json");
  }
  int ch = doc["ch"] | -1;
  if (ch < 0 || ch >= NUM_CH) return respondErr("ch");
  const char* edge = doc["edge"] | "";
  if (strcmp(edge, "min") != 0 && strcmp(edge, "max") != 0 && strcmp(edge, "home") != 0) {
    return respondErr("edge");
  }
  uint16_t p = servo_->getTargetPulse(ch);
  storage_->setMark(ch, edge, p);
  respondJson("{\"ok\":true}");
}

void CalibWeb::handleApiSweep() {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server_.arg("plain")) != DeserializationError::Ok) {
    return respondErr("bad json");
  }
  int ch = doc["ch"] | -1;
  if (ch < 0 || ch >= NUM_CH) return respondErr("ch");
  if (motion_->phase() != MP_IDLE) return respondErr("motion");

  int to = doc["to"] | PWM_DEFAULT_HOME;
  int step = doc["step"] | 5;
  uint32_t hold = doc["hold"] | 120;
  servo_->startSweep(ch, to, step, hold);
  respondJson("{\"ok\":true}");
}

void CalibWeb::handleApiStop() {
  if (balance_) balance_->setEnabled(false);
  if (walk_) walk_->stop();
  motion_->abort();
  servo_->stopAll();
  respondJson("{\"ok\":true}");
}

void CalibWeb::handleApiMotion() {
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server_.arg("plain")) != DeserializationError::Ok) {
    return respondErr("bad json");
  }
  const char* name = doc["name"] | "";
  float param = doc["param"] | 0.0f;
  uint32_t rest = doc["rest"] | (int)MOTION_REST_DEFAULT_MS;
  const char* err = motion_->start(name, param, rest, digitalRead(KILL_PIN) == LOW);
  if (err) return respondErr(err);
  respondJson("{\"ok\":true}");
}

void CalibWeb::handleApiSave() {
  storage_->save();
  respondJson("{\"ok\":true}");
}

void CalibWeb::handleApiReset() {
  storage_->resetDefault();
  servo_->resetToHome();
  respondJson("{\"ok\":true}");
}

void CalibWeb::handleApiCamSnapshot() {
  if (camera_) camera_->sendSnapshot(server_);
}

void CalibWeb::handleApiBalance() {
  if (!balance_) return respondErr("no balance");
  StaticJsonDocument<384> doc;
  if (deserializeJson(doc, server_.arg("plain")) != DeserializationError::Ok) {
    return respondErr("bad json");
  }

  if (doc["zero_pitch"] | false) {
    ImuSample s = imu_->snapshot();
    if (!s.ok) return respondErr("imu");
    balance_->setTargetFromCurrent(s.pitch_deg);
    return respondJson("{\"ok\":true}");
  }

  BalanceConfig cfg = balance_->getConfig();
  if (doc.containsKey("kp"))           cfg.kp           = doc["kp"].as<float>();
  if (doc.containsKey("ki"))           cfg.ki           = doc["ki"].as<float>();
  if (doc.containsKey("kd"))           cfg.kd           = doc["kd"].as<float>();
  if (doc.containsKey("target"))       cfg.target_pitch = doc["target"].as<float>();
  if (doc.containsKey("ankle_w"))      cfg.ankle_weight = doc["ankle_w"].as<float>();
  if (doc.containsKey("hip_w"))        cfg.hip_weight   = doc["hip_w"].as<float>();
  if (doc.containsKey("dir"))          cfg.dir          = (doc["dir"].as<int>() >= 0) ? 1 : -1;
  if (doc.containsKey("enabled"))      cfg.enabled      = doc["enabled"].as<bool>();

  balance_->setConfig(cfg);
  respondJson("{\"ok\":true}");
}

void CalibWeb::handleApiWalk() {
  if (!walk_) return respondErr("no walk");
  StaticJsonDocument<512> doc;
  if (deserializeJson(doc, server_.arg("plain")) != DeserializationError::Ok) {
    return respondErr("bad json");
  }

  const char* action = doc["action"] | "";
  if (strcmp(action, "stop") == 0) {
    // Smooth stand-up back to HOME (0.8s) instead of freezing in crouch.
    walk_->stop();
    return respondJson("{\"ok\":true,\"active\":true,\"stopping\":true}");
  }

  if (strcmp(action, "config") == 0) {
    if (doc.containsKey("crouch_trim")) {
      walk_->setCrouchTrim(doc["crouch_trim"].as<float>());
    }
    if (doc.containsKey("imu_roll_dir")) {
      walk_->setImuRollDir((int8_t)(doc["imu_roll_dir"].as<int>() >= 0 ? 1 : -1));
    }
    if (doc.containsKey("imu_pitch_dir")) {
      walk_->setImuPitchDir((int8_t)(doc["imu_pitch_dir"].as<int>() >= 0 ? 1 : -1));
    }
    if (doc.containsKey("flip_joint")) {
      int idx = doc["flip_joint"].as<int>();
      if (idx < 0 || idx >= NUM_CH) return respondErr("idx");
      walk_->flipJointDir(idx);
    }
    if (doc.containsKey("set_joint_dir")) {
      // Optional explicit set: {"set_joint_dir":{"idx":0,"dir":-1}}
      JsonVariant v = doc["set_joint_dir"];
      int idx = v["idx"] | -1;
      int dir = v["dir"] | 1;
      if (idx < 0 || idx >= NUM_CH) return respondErr("idx");
      walk_->setJointDir(idx, (int8_t)(dir >= 0 ? 1 : -1));
    }
    StaticJsonDocument<256> out;
    out["ok"] = true;
    out["crouch_trim"] = walk_->crouchTrim();
    out["imu_roll_dir"] = (int)walk_->imuRollDir();
    out["imu_pitch_dir"] = (int)walk_->imuPitchDir();
    String resp;
    serializeJson(out, resp);
    return respondJson(resp);
  }

  if (strcmp(action, "pose_test") == 0) {
    const char* pose = doc["pose"] | "crouch";
    if (digitalRead(KILL_PIN) == LOW) return respondErr("kill active");
    if (motion_ && motion_->phase() != MP_IDLE) return respondErr("motion busy");
    if (servo_ && servo_->snapshot().sweep_active) return respondErr("sweep busy");
    if (balance_) {
      balance_->setEnabled(false);
      balance_->resetIntegral();
    }
    if (!walk_->startPoseTest(pose)) return respondErr("bad pose");
    StaticJsonDocument<128> out;
    out["ok"] = true;
    out["active"] = true;
    out["pose_test"] = true;
    out["pose"] = walk_->poseName();
    String resp;
    serializeJson(out, resp);
    return respondJson(resp);
  }

  if (strcmp(action, "start") != 0) {
    return respondErr("bad action");
  }

  if (digitalRead(KILL_PIN) == LOW) return respondErr("kill active");
  if (motion_ && motion_->phase() != MP_IDLE) return respondErr("motion busy");
  if (servo_ && servo_->snapshot().sweep_active) return respondErr("sweep busy");
  if (imu_ && !imu_->snapshot().ok) return respondErr("imu not ok");

  float vx = doc["vx"] | 0.10f;
  float vy = doc["vy"] | 0.0f;
  float wz = doc["wz"] | 0.0f;
  bool use_rl = doc["use_rl"] | false;

  if (vx < -0.10f) vx = -0.10f;
  if (vx >  0.25f) vx =  0.25f;
  if (vy < -0.10f) vy = -0.10f;
  if (vy >  0.10f) vy =  0.10f;
  if (wz < -0.40f) wz = -0.40f;
  if (wz >  0.40f) wz =  0.40f;

  if (balance_) {
    balance_->setEnabled(false);
    balance_->resetIntegral();
  }
  walk_->start(vx, vy, wz, use_rl);

  String resp = "{\"ok\":true,\"active\":true,\"use_rl\":";
  resp += use_rl ? "true" : "false";
  resp += "}";
  respondJson(resp);
}
