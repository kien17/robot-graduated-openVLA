#include <Wire.h>
#include "ServoDriver.h"

#define PCA9685_ADDR_BOARD1 0x40
#define PCA9685_ADDR_BOARD2 0x41
#define I2C_SDA 1  // theo WIRING_17DOF.md: GPIO1 = SDA
#define I2C_SCL 2  // theo WIRING_17DOF.md: GPIO2 = SCL


static bool probeI2CDevice(uint8_t addr) {
  Wire.beginTransmission(addr);
  return Wire.endTransmission() == 0;
}

ServoDriver::ServoDriver()
    : speed_scale_(1.0f), started_(false), pca1_ok_(false), pca2_ok_(false),
      pca1_(PCA9685_ADDR_BOARD1), pca2_(PCA9685_ADDR_BOARD2) {
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    current_rad_[i] = 0.0f;
    target_rad_[i] = 0.0f;
    last_pulse_[i] = 0xFFFF;
  }
}

void ServoDriver::begin() {
  Wire.begin(I2C_SDA, I2C_SCL);  // BAT BUOC truoc khi begin() PCA9685 (wiring doc)
  Wire.setTimeOut(20);           // tranh treo bus khi chua dau mach I2C

  pca1_ok_ = probeI2CDevice(PCA9685_ADDR_BOARD1);
  pca2_ok_ = probeI2CDevice(PCA9685_ADDR_BOARD2);

  if (pca1_ok_) {
    pca1_.begin();
    pca1_.setPWMFreq(ROBOT17_PWM_FREQ);
    Serial.println("[Servo] PCA9685 #1 (0x40) OK");
  } else {
    Serial.println("[Servo] PCA9685 #1 (0x40) not found (bo qua ghi I2C board 1)");
  }

  if (pca2_ok_) {
    pca2_.begin();
    pca2_.setPWMFreq(ROBOT17_PWM_FREQ);
    Serial.println("[Servo] PCA9685 #2 (0x41) OK");
  } else {
    Serial.println("[Servo] PCA9685 #2 (0x41) not found (bo qua ghi I2C board 2)");
  }

  // Home tai boot: target = home, nen auto vi tri tu do
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    current_rad_[i] = kRobot17Joints[i].home_deg / RAD2DEG;
    target_rad_[i] = kRobot17Joints[i].home_deg / RAD2DEG;
    last_pulse_[i] = 0xFFFF;
    writePWM(i, kRobot17Joints[i].home_deg);
  }

  started_ = true;
}

void ServoDriver::update(float dt) {
  if (!started_) return;
  if (dt <= 0.0f) dt = 0.02f;

  float max_step = getMaxSpeed() * dt * speed_scale_;

  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    float err = target_rad_[i] - current_rad_[i];
    float step = constrain(err, -max_step, max_step);
    current_rad_[i] += step;
    if (fabsf(err) < 0.0005f) current_rad_[i] = target_rad_[i];

    float deg = current_rad_[i] * RAD2DEG;
    writePWM(i, deg);
  }
}

void ServoDriver::setTarget(int idx, float rad) {
  if (idx < 0 || idx >= ROBOT17_NUM_JOINTS) return;
  if (isnan(rad)) rad = 0.0f;
  rad = constrain(rad, kRobot17Joints[idx].min_deg / RAD2DEG,
                       kRobot17Joints[idx].max_deg / RAD2DEG);
  target_rad_[idx] = rad;
}

void ServoDriver::setTargets(const float* rad, int n, float speed_scale) {
  setSpeedScale(speed_scale);
  int m = min(n, ROBOT17_NUM_JOINTS);
  for (int i = 0; i < m; i++) setTarget(i, rad[i]);
}

void ServoDriver::homeAll() {
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    target_rad_[i] = kRobot17Joints[i].home_deg / RAD2DEG;
  }
}

void ServoDriver::freeze() {
  for (int i = 0; i < ROBOT17_NUM_JOINTS; i++) {
    target_rad_[i] = current_rad_[i];
  }
}

float ServoDriver::getCurrentRad(int idx) const {
  if (idx < 0 || idx >= ROBOT17_NUM_JOINTS) return 0.0f;
  return current_rad_[idx];
}

void ServoDriver::getCurrentRadArray(float* out, int n) const {
  for (int i = 0; i < min(n, (int)ROBOT17_NUM_JOINTS); i++) {
    out[i] = current_rad_[i];
  }
}

void ServoDriver::writePWM(int idx, float deg) {
  // Ap dung direction + offset (hieu chinh) truoc khi tinh pulse
  deg = deg * kRobot17Joints[idx].direction + kRobot17Joints[idx].offset_deg;

  float pulse =
      ROBOT17_PULSE_MIN + (deg / 180.0f) * (ROBOT17_PULSE_MAX - ROBOT17_PULSE_MIN);
  pulse = constrain(pulse, (float)ROBOT17_PULSE_MIN, (float)ROBOT17_PULSE_MAX);
  uint16_t p = (uint16_t)pulse;

  if (last_pulse_[idx] == p) return;
  last_pulse_[idx] = p;

  if (kRobot17Joints[idx].board == 1) {
    if (pca1_ok_) pca1_.setPWM(kRobot17Joints[idx].channel, 0, p);
  } else {
    if (pca2_ok_) pca2_.setPWM(kRobot17Joints[idx].channel, 0, p);
  }
}