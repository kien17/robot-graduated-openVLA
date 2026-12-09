#ifndef COMMS_H
#define COMMS_H

#include <Arduino.h>
#include <ArduinoJson.h>
#include "ServoDriver.h"
#include "MotionPlayer.h"
#include "Safety.h"
#include "Sensors.h"
#include "GaitController.h"

// Giao tiep voi hub tren PC:
//  - ESP32 = WebSocket CLIENT -> ws://<hub_ip>:<hub_port>/ws/robot
//  - Nhan: set_joints / motion / home / stop / task / config
//          + walk / stop_walk / gait_params (truong "cmd" hoac "type")
//  - Gui: sensor (10Hz) / status (1Hz) / config_resp / error
// Toan bo I/O mang duoc goi tu NET TASK (khong goi tu task khac).
class Comms {
 public:
  Comms();

  void begin(const char* ssid, const char* pass, const char* host, uint16_t port,
             ServoDriver* servo, MotionPlayer* motion, Safety* safety,
             GaitController* gait);
  void loop();
  bool connected() const;

  void updateSensorCache(const ImuData& imu, float battery);
  void setState(const char* state) { state_ = state; }
  void requestStatus();  // dat co gui status o vong loop tiep theo

  void sendError(const char* code, const char* msg);

  // Callback cho WebSocket event (goi tu free function trong Comms.cpp)
  void onConnected();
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

  ServoDriver* servo_;
  MotionPlayer* motion_;
  Safety* safety_;
  GaitController* gait_;

  ImuData last_imu_;
  float last_battery_;
  const char* state_;
  bool pending_status_;

  unsigned long last_wifi_try_ms_;
  unsigned long last_sensor_ms_;
  unsigned long last_status_ms_;
};

#endif  // COMMS_H