#ifndef CALIB17_WEB_H
#define CALIB17_WEB_H

#include <Arduino.h>
#include <WebServer.h>
#include <ArduinoJson.h>
#include "CalibStorage.h"
#include "ServoHal.h"
#include "ImuSensor.h"
#include "MotionEngine.h"
#include "CameraStream.h"
#include "BalanceController.h"

class CalibWeb {
 public:
  CalibWeb(uint16_t port = 80);

  void begin(CalibStorage* storage, ServoHal* servo, ImuSensor* imu,
             MotionEngine* motion, CameraStream* camera, BalanceController* balance);
  void handleClient();

 private:
  void respondJson(const String& body);
  void respondErr(const char* err);

  void handleRoot();
  void handleApiState();
  void handleApiImu();
  void handleApiExport();
  void handleApiServo();
  void handleApiServoGroup();
  void handleApiMark();
  void handleApiSweep();
  void handleApiStop();
  void handleApiMotion();
  void handleApiSave();
  void handleApiReset();
  void handleApiCamSnapshot();
  void handleApiBalance();

  WebServer server_;
  CalibStorage* storage_;
  ServoHal* servo_;
  ImuSensor* imu_;
  MotionEngine* motion_;
  CameraStream* camera_;
  BalanceController* balance_;

  StaticJsonDocument<6144> state_doc_;
  String state_buf_;
};

#endif  // CALIB17_WEB_H
