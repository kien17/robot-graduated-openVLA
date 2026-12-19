// Gioi han TCP connect timeout ngan de khong chan loop mang khi PC chua chay hub.py
#define WEBSOCKETS_TCP_TIMEOUT 400

#include <WiFi.h>
#include <WebServer.h>
#include <WebSocketsClient.h>
#include <WebSocketsServer.h>
#include "Comms.h"

// features/configs/robot_config.yaml: protocol.sensor_report_hz = 10, heartbeat_interval = 1.0
#define SENSOR_INTERVAL_MS 100
#define STATUS_INTERVAL_MS 1000
#define WIFI_RETRY_MS 5000
#define HUB_RECONNECT_MS 5000

static WebSocketsClient hubWsClient;
static WebSocketsServer* g_ws_server = nullptr;
static WebServer httpServer(80);
static Comms* g_comms = nullptr;

// Buffer JSON tinh (chi dung trong taskNet) de tranh tran stack FreeRTOS
static StaticJsonDocument<4096> g_tx_doc;
static StaticJsonDocument<2048> g_rx_doc;
static char g_json_buf[2560];

// Trang dieu khien nhe luu trong Flash (PROGMEM), mo truc tiep tai http://192.168.4.1/
static const char kIndexHtml[] PROGMEM = R"rawliteral(<!DOCTYPE html>
<html lang="vi"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Otto Humanoid 17DOF (ESP32 AP)</title>
<style>
body{background:#0f1420;color:#d7e0f4;font-family:system-ui,sans-serif;margin:0;padding:14px}
header{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding-bottom:10px;border-bottom:1px solid #2a3550}
h1{font-size:16px;margin:0}.badge{padding:3px 10px;border-radius:99px;font-size:12px;background:#f87171;color:#fff}
.badge.on{background:#34d399;color:#06281b}.card{background:#171e2e;border:1px solid #2a3550;border-radius:10px;padding:12px;margin-top:12px}
h2{font-size:12px;text-transform:uppercase;color:#7c89a8;margin:0 0 8px}
.btns{display:flex;flex-wrap:wrap;gap:6px}
button{background:#1f2940;color:#d7e0f4;border:1px solid #2a3550;border-radius:7px;padding:7px 12px;cursor:pointer;font-size:13px}
button:hover{border-color:#38bdf8}.home{background:#1e3a5f}.stop{background:#5f1e1e}
.jrow{display:grid;grid-template-columns:135px 1fr 56px;align-items:center;gap:8px;padding:2px 0;font-size:12px}
input[type=range]{width:100%;accent-color:#38bdf8}
#log{height:140px;overflow-y:auto;background:#0b101a;border-radius:6px;padding:8px;font-family:monospace;font-size:11px;color:#7c89a8}
</style></head><body>
<header><h1>Otto Humanoid 17DOF</h1><span id="conn" class="badge">OFFLINE</span>
<span style="font-size:12px;color:#7c89a8;margin-left:auto">State: <b id="st">-</b> | Uptime: <b id="up">-</b> | IMU: <b id="imu">-</b></span>
</header>
<div class="card"><h2>Dieu khien nhanh & Motion Preset</h2>
<div class="btns" id="mbtns">
<button class="home" onclick="send({type:'home'})">Home</button>
<button class="stop" onclick="send({type:'stop'})">Stop</button>
</div></div>
<div class="card"><h2>Dieu khien 17 khop (radian)</h2><div id="joints">Dang tai cau hinh tu ESP32...</div></div>
<div class="card"><h2>Log</h2><div id="log"></div></div>
<script>
let ws,joints=[],angles=[],dirty=false;
const motions=['stand','sit','bow','wave','raise_right','raise_left','head_left','head_right'];
const mb=document.getElementById('mbtns');
motions.forEach(m=>{const b=document.createElement('button');b.textContent=m;b.onclick=()=>send({type:'motion',name:m});mb.appendChild(b);});
function log(s){const d=document.getElementById('log');d.innerHTML+=`<div>[${new Date().toLocaleTimeString()}] ${s}</div>`;d.scrollTop=d.scrollHeight;}
function send(o){if(ws&&ws.readyState===1)ws.send(JSON.stringify(o));}
function buildJoints(list){
  joints=list;angles=list.map(j=>j.home||0);
  const el=document.getElementById('joints');el.innerHTML='';
  list.forEach((j,i)=>{
    const r=document.createElement('div');r.className='jrow';
    r.innerHTML=`<span>${j.name}</span><input type="range" min="${j.min}" max="${j.max}" step="0.01" value="${j.home||0}"><span id="jv${i}">${(j.home||0).toFixed(2)}</span>`;
    const inp=r.querySelector('input');
    inp.oninput=()=>{angles[i]=parseFloat(inp.value);document.getElementById('jv'+i).textContent=angles[i].toFixed(2);dirty=true;};
    el.appendChild(r);
  });
}
setInterval(()=>{if(dirty){dirty=false;send({type:'set_joints',angles:angles,speed:0.6});}},60);
function connect(){
  ws=new WebSocket(`ws://${location.hostname}:81/`);
  const c=document.getElementById('conn');
  ws.onopen=()=>{c.textContent='ONLINE';c.className='badge on';log('Da ket noi ESP32 WebSocket');send({type:'config'});};
  ws.onclose=()=>{c.textContent='OFFLINE';c.className='badge';setTimeout(connect,2000);};
  ws.onmessage=(e)=>{
    let m;try{m=JSON.parse(e.data);}catch{return;}
    if(m.type==='status'){document.getElementById('st').textContent=m.state||'-';document.getElementById('up').textContent=(m.uptime||0).toFixed(0)+'s';}
    else if(m.type==='sensor'&&m.imu&&m.imu.orientation){const q=m.imu.orientation;document.getElementById('imu').textContent=`q=[${q.map(x=>x.toFixed(2)).join(',')}]`;}
    else if(m.type==='config_resp'&&m.joints){buildJoints(m.joints);log(`Nhan config ${m.dof} DOF`);}
    else if(m.type==='error'){log(`ERR ${m.code}: ${m.message}`);}
  };
}
connect();
</script></body></html>)rawliteral";

static void onHubWsEvent(WStype_t type, uint8_t* payload, size_t length) {
  if (g_comms == nullptr) return;
  switch (type) {
    case WStype_CONNECTED:
      g_comms->onHubConnected();
      break;
    case WStype_DISCONNECTED:
      g_comms->onHubDisconnected();
      break;
    case WStype_ERROR:
      Serial.println("[Comms] Hub WebSocket error");
      break;
    case WStype_TEXT:
      g_comms->handleText(payload, length);
      break;
    default:
      break;
  }
}

static void onDirectWsEvent(uint8_t num, WStype_t type, uint8_t* payload, size_t length) {
  if (g_comms == nullptr) return;
  switch (type) {
    case WStype_CONNECTED:
      g_comms->onDirectClientConnected(num);
      break;
    case WStype_DISCONNECTED:
      Serial.printf("[Comms] Direct WS client #%u disconnected\n", num);
      break;
    case WStype_TEXT:
      g_comms->handleText(payload, length);
      break;
    default:
      break;
  }
}

void Comms::onHubConnected() {
  hub_was_connected_ = true;
  Serial.println("[Comms] Hub WebSocket connected");
  if (safety_) safety_->kick();
  state_ = "ready";
  sendStatus();
  sendConfig();
}

void Comms::onHubDisconnected() {
  if (hub_was_connected_) {
    hub_was_connected_ = false;
    Serial.println("[Comms] Hub WebSocket disconnected");
  }
}

void Comms::onDirectClientConnected(uint8_t client_num) {
  if (g_ws_server) {
    IPAddress ip = g_ws_server->remoteIP(client_num);
    Serial.printf("[Comms] Direct WS client #%u connected (%s)\n",
                  client_num, ip.toString().c_str());
  }
  if (safety_) safety_->kick();
  if (strcmp(state_, "boot") == 0) state_ = "ready";
  sendStatus();
  sendConfig();
}

Comms::Comms()
    : port_(8080), ws_server_port_(81), ap_mode_(true), wifi_started_(false),
      hub_ws_started_(false), hub_was_connected_(false),
      servo_(nullptr), motion_(nullptr), safety_(nullptr),
      last_battery_(0.0f), state_("boot"), pending_status_(false),
      last_wifi_try_ms_(0), last_sensor_ms_(0), last_status_ms_(0) {
  ssid_[0] = '\0';
  pass_[0] = '\0';
  host_[0] = '\0';
  last_imu_ = ImuData();
  last_imu_.quat[0] = 1.0f;
}

void Comms::begin(const char* ssid, const char* pass, const char* host, uint16_t port,
                  ServoDriver* servo, MotionPlayer* motion, Safety* safety,
                  bool ap_mode, uint16_t ws_server_port) {
  strncpy(ssid_, ssid ? ssid : "", sizeof(ssid_) - 1); ssid_[sizeof(ssid_) - 1] = '\0';
  strncpy(pass_, pass ? pass : "", sizeof(pass_) - 1); pass_[sizeof(pass_) - 1] = '\0';
  strncpy(host_, host ? host : "", sizeof(host_) - 1); host_[sizeof(host_) - 1] = '\0';
  port_ = port;
  ws_server_port_ = ws_server_port;
  ap_mode_ = ap_mode;
  servo_ = servo;
  motion_ = motion;
  safety_ = safety;
  g_comms = this;

  WiFi.persistent(false);

  if (ap_mode_) {
    WiFi.mode(WIFI_AP);
    bool ok = false;
    if (strlen(pass_) >= 8) {
      ok = WiFi.softAP(ssid_, pass_);
    } else {
      // WPA2 yeu cau mat khau >= 8 ky tu; neu ngan hon thi phat WiFi mo
      ok = WiFi.softAP(ssid_);
    }
    WiFi.setSleep(false);
    wifi_started_ = ok;
    IPAddress ip = WiFi.softAPIP();
    Serial.printf("[Comms] WiFi AP %s: SSID='%s', IP=%s\n",
                  ok ? "started" : "FAILED", ssid_, ip.toString().c_str());
    Serial.printf("[Comms] Web UI: http://%s/  |  Direct WS: ws://%s:%u/\n",
                  ip.toString().c_str(), ip.toString().c_str(), ws_server_port_);
  } else {
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    ensureWifi();
  }

  // HTTP server phuc vu trang dieu khien truc tiep
  httpServer.on("/", HTTP_GET, []() {
    httpServer.send_P(200, "text/html; charset=utf-8", kIndexHtml);
  });
  httpServer.begin();

  // WebSocket server truc tiep tren ESP32 (port 81)
  if (g_ws_server == nullptr) {
    g_ws_server = new WebSocketsServer(ws_server_port_);
  }
  g_ws_server->begin();
  g_ws_server->onEvent(onDirectWsEvent);

  // Tuy chon: WebSocket client ket noi toi PC hub neu host_ duoc cau hinh
  if (strlen(host_) > 0 && port_ > 0) {
    hubWsClient.begin(host_, port_, "/ws/robot");
    hubWsClient.setReconnectInterval(HUB_RECONNECT_MS);
    hubWsClient.onEvent(onHubWsEvent);
    hubWsClient.enableHeartbeat(15000, 3000, 2);
    hub_ws_started_ = true;
  }

  unsigned long now = millis();
  last_sensor_ms_ = now;
  last_status_ms_ = now;
}

void Comms::ensureWifi() {
  if (ap_mode_) return;  // Che do AP luon duy tri boi ESP-IDF, khong disconnect/reconnect
  if (WiFi.status() == WL_CONNECTED) return;

  unsigned long now = millis();
  if (wifi_started_ && (now - last_wifi_try_ms_ < WIFI_RETRY_MS)) return;

  last_wifi_try_ms_ = now;
  wifi_started_ = true;
  Serial.printf("[Comms] WiFi STA connecting to '%s'...\n", ssid_);
  WiFi.begin(ssid_, pass_);
}

bool Comms::connected() const {
  bool direct_ok = (g_ws_server != nullptr) && (g_ws_server->connectedClients() > 0);
  return direct_ok || hubWsClient.isConnected();
}

void Comms::loop() {
  ensureWifi();

  httpServer.handleClient();
  if (g_ws_server) {
    g_ws_server->loop();
  }

  // Chi chay hubWsClient.loop() khi mang san sang va chua co client ket noi truc tiep vao WS server
  if (hub_ws_started_) {
    bool direct_active = (g_ws_server != nullptr) && (g_ws_server->connectedClients() > 0);
    bool net_ready = ap_mode_ ? (WiFi.softAPgetStationNum() > 0) : (WiFi.status() == WL_CONNECTED);
    if (net_ready && (!direct_active || hubWsClient.isConnected())) {
      hubWsClient.loop();
    }
  }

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
  if (!connected()) return;
  size_t n = serializeJson(doc, g_json_buf, sizeof(g_json_buf));
  if (n == 0) return;

  if (hubWsClient.isConnected()) {
    hubWsClient.sendTXT(g_json_buf, n);
  }
  if (g_ws_server && g_ws_server->connectedClients() > 0) {
    g_ws_server->broadcastTXT(g_json_buf, n);
  }
}

void Comms::handleText(uint8_t* payload, size_t length) {
  g_rx_doc.clear();
  DeserializationError err = deserializeJson(g_rx_doc, payload, length);
  if (err) {
    sendError("bad_json", err.c_str());
    return;
  }

  const char* type = g_rx_doc["type"] | "";
  if (safety_) safety_->kick();  // moi lenh hop le reset watchdog

  if (strcmp(type, "set_joints") == 0) {
    JsonArray arr = g_rx_doc["angles"].as<JsonArray>();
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
    float speed = g_rx_doc["speed"] | 1.0f;
    if (motion_) motion_->stop();
    if (servo_) servo_->setTargets(angles, ROBOT17_NUM_JOINTS, speed);
    state_ = "running";
  } else if (strcmp(type, "motion") == 0) {
    const char* name = g_rx_doc["name"] | "";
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
  if (!connected()) return;
  g_tx_doc.clear();
  g_tx_doc["type"] = "status";
  g_tx_doc["state"] = state_;
  g_tx_doc["wifi_rssi"] = ap_mode_ ? 0 : WiFi.RSSI();
  g_tx_doc["ap_clients"] = ap_mode_ ? (int)WiFi.softAPgetStationNum() : 0;
  g_tx_doc["uptime"] = millis() / 1000.0f;
  g_tx_doc["hub_connected"] = connected();
  sendJson(g_tx_doc);
}

void Comms::sendSensor() {
  if (!connected() || servo_ == nullptr) return;

  g_tx_doc.clear();
  g_tx_doc["type"] = "sensor";
  g_tx_doc["timestamp"] = millis() / 1000.0f;

  float angles[ROBOT17_NUM_JOINTS];
  servo_->getCurrentRadArray(angles, ROBOT17_NUM_JOINTS);
  JsonArray aref = g_tx_doc.createNestedArray("angles_ref");
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) aref.add(angles[i]);

  JsonObject imu = g_tx_doc.createNestedObject("imu");
  JsonArray q = imu.createNestedArray("orientation");
  for (int i = 0; i < 4; i++) q.add(last_imu_.quat[i]);
  JsonArray ac = imu.createNestedArray("accel");
  for (int i = 0; i < 3; i++) ac.add(last_imu_.accel[i]);
  JsonArray gy = imu.createNestedArray("gyro");
  for (int i = 0; i < 3; i++) gy.add(last_imu_.gyro[i]);

  g_tx_doc["battery"] = last_battery_;
  sendJson(g_tx_doc);
}

void Comms::sendConfig() {
  if (!connected()) return;
  g_tx_doc.clear();
  g_tx_doc["type"] = "config_resp";
  g_tx_doc["dof"] = ROBOT17_NUM_JOINTS;
  g_tx_doc["pwm_frequency"] = ROBOT17_PWM_FREQ;
  g_tx_doc["pulse_min"] = ROBOT17_PULSE_MIN;
  g_tx_doc["pulse_max"] = ROBOT17_PULSE_MAX;

  JsonArray joints = g_tx_doc.createNestedArray("joints");
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    JsonObject j = joints.createNestedObject();
    j["name"] = kRobot17Joints[i].name;
    j["min"] = kRobot17Joints[i].min_deg / RAD2DEG;
    j["max"] = kRobot17Joints[i].max_deg / RAD2DEG;
    j["home"] = kRobot17Joints[i].home_deg / RAD2DEG;
  }
  sendJson(g_tx_doc);
}

void Comms::sendError(const char* code, const char* msg) {
  if (!connected()) return;
  g_tx_doc.clear();
  g_tx_doc["type"] = "error";
  g_tx_doc["code"] = code;
  g_tx_doc["message"] = msg;
  sendJson(g_tx_doc);
}
