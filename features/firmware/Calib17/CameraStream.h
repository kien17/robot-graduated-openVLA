#ifndef CALIB17_CAMERA_STREAM_H
#define CALIB17_CAMERA_STREAM_H

#include <Arduino.h>
#include <WebServer.h>
#include "config_pins.h"

class CameraStream {
 public:
  CameraStream();

  bool begin();
  void startTask();
  void startStreamServer(uint16_t port = 81);
  void sendSnapshot(WebServer& server);

  bool isOk() const { return cam_ok_; }
  bool isWsConnected() const { return ws_connected_; }
  SemaphoreHandle_t mutex() const { return cam_mutex_; }

 private:
  static void taskEntry(void* pv);
  void loopTick();

  bool cam_ok_;
  volatile bool ws_connected_;
  SemaphoreHandle_t cam_mutex_;
};

#endif  // CALIB17_CAMERA_STREAM_H
