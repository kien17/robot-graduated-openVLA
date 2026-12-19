#ifndef COMMS_H
#define COMMS_H

#include <Arduino.h>
#include <ArduinoJson.h>
#include "ServoDriver.h"
#include "MotionPlayer.h"
#include "Safety.h"
#include "Sensors.h"

// Giao tiep mang tren ESP32-S3:
//  - Che do mac dinh: WiFi Access Point (ESP32 tu phat WiFi, IP 192.168.4.1)
//      + HTTP Web Panel truc tiep tai http://192.168.4.1/
//      + WebSocket Server truc tiep tai ws://192.168.4.1:81
//      + Tuy chon WebSocket Client ket noi toi PC Hub ws://<hub_ip>:<hub_port>/ws/robot
//  - Nhan: set_joints / motion / home / stop / task / config
//  - Gui: sensor (10Hz) / status (1Hz) / config_resp / error
// Toan bo I/O mang duoc goi tu NET TASK (khong goi tu task khac).
class Comms {
 public:
  Comms();

  void begin(const char* ssid, const char* pass, const char* host, uint16_t port,
             ServoDriver* servo, MotionPlayer* motion, Safety* safety,
             bool ap_mode = true, uint16_t ws_server_port = 81);
  void loop();
  bool connected() const;

  void updateSensorCache(const ImuData& imu, float battery);
  void setState(const char* state) { state_ = state; }
  const char* getState() const { return state_; }
  void requestStatus();  // dat co gui status o vong loop tiep theo

  void sendError(const char* code, const char* msg);

  // Callbacks cho WebSocket client & server (goi tu free functions trong Comms.cpp)
  void onHubConnected();
  void onHubDisconnected();
  void onDirectClientConnected(uint8_t client_num);
  void handleText(uint8_t* payload, size_t length);

 private:
  void sendStatus();
  void sendSensor();
  void sendConfig();
  void sendJson(JsonDocument& doc);
  void ensureWifi();

  char ssid_[33];
  char pass_[65];
  char host_[64];
  uint16_t port_;
  uint16_t ws_server_port_;
  bool ap_mode_;
  bool wifi_started_;
  bool hub_ws_started_;
  bool hub_was_connected_;

  ServoDriver* servo_;
  MotionPlayer* motion_;
  Safety* safety_;

  ImuData last_imu_;
  float last_battery_;
  const char* state_;
  volatile bool pending_status_;

  unsigned long last_wifi_try_ms_;
  unsigned long last_sensor_ms_;
  unsigned long last_status_ms_;
};

#endif  // COMMS_H
