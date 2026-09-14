#ifndef MOTIONPLAYER_H
#define MOTIONPLAYER_H

#include <Arduino.h>
#include "ServoDriver.h"

#define MOTION_MAX_KEYFRAMES 10

struct MotionKeyframe {
  const float* angles;  // mang 17 goc (radian)
  float duration;       // giay de toi tu keyframe truoc (frame 0 bo qua)
};

struct MotionDef {
  const char* name;
  const MotionKeyframe* frames;
  int num_frames;
  bool loop;
};

// Phat cac chuyen dong mau ngay tren ESP32 (timing on dinh, khong phu thuoc WiFi).
class MotionPlayer {
 public:
  MotionPlayer();

  void begin(ServoDriver* servo);
  bool play(const char* name);  // tra ve false neu khong co motion
  void stop();                  // dung, giu pose hien tai
  void update(float dt);        // goi tu servo task

  bool active() const { return active_; }
  const char* currentName() const { return current_name_; }
  static bool exists(const char* name);

 private:
  void pushPose(const float* a);
  void lerpPose(const float* a, const float* b, float t, float* out);

  ServoDriver* servo_;
  const MotionDef* motion_;
  int frame_;
  float elapsed_;
  bool active_;
  const char* current_name_;
};

#endif  // MOTIONPLAYER_H