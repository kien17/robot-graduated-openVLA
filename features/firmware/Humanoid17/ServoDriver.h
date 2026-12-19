#ifndef SERVODRIVER_H
#define SERVODRIVER_H

#include <Arduino.h>
#include <Adafruit_PWMServoDriver.h>
#include "robot17_config.h"

#define RAD2DEG (180.0f / 3.14159265f)


class ServoDriver {
 public:
  ServoDriver();

  // Wire.begin(SDA, SCL) + khoi tao 2 PCA9685 (0x40/0x41) + PWMFreq
  void begin();
  // Loi dieu hanh 50Hz: noi suy toi target, ghi PWM
  void update(float dt);

  // Dat target cho tung joint (radian, co clamp [min,max])
  void setTarget(int idx, float rad);
  // Dat mang 17 target (radian); n < NUMP -> chi cap nhat cac chi so dau
  void setTargets(const float* rad, int n, float speed_scale);
  void homeAll();
  // Dong bang tai vi tri hien tai (khong chay tiep)
  void freeze();

  float getCurrentRad(int idx) const;
  void getCurrentRadArray(float* out, int n) const;
  float getMaxSpeed() const { return ROBOT17_MAX_SPEED_DPS / RAD2DEG; }
  void setSpeedScale(float s) { speed_scale_ = constrain(s, 0.01f, 1.0f); }
  bool started() const { return started_; }

 private:
  void writePWM(int idx, float deg);

  float current_rad_[ROBOT17_NUM_JOINTS];
  float target_rad_[ROBOT17_NUM_JOINTS];
  uint16_t last_pulse_[ROBOT17_NUM_JOINTS];
  float speed_scale_;
  bool started_;
  bool pca1_ok_;
  bool pca2_ok_;

  Adafruit_PWMServoDriver pca1_;  // board 1 -> 0x40
  Adafruit_PWMServoDriver pca2_;  // board 2 -> 0x41
};


#endif  // SERVODRIVER_H