#include "ImuSensor.h"
#include <Wire.h>
#include <math.h>
#include "config_pins.h"

static constexpr float kImuFilterAlpha = 0.98f;  // Complementary filter (gyro 98% + accel 2%)

ImuSensor::ImuSensor()
    : i2c_mutex_(nullptr),
      mux_(portMUX_INITIALIZER_UNLOCKED),
      ok_(false),
      filter_init_(false),
      last_read_ms_(0),
      filt_roll_(0.0f),
      filt_pitch_(0.0f) {
  memset(&sample_, 0, sizeof(sample_));
}

bool ImuSensor::writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

bool ImuSensor::readBytes(uint8_t reg, uint8_t* buf, uint8_t len) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU6050_ADDR, (int)len) != len) return false;
  for (uint8_t i = 0; i < len; i++) buf[i] = Wire.read();
  return true;
}

bool ImuSensor::begin(SemaphoreHandle_t i2c_mutex) {
  i2c_mutex_ = i2c_mutex;
  uint8_t who = 0;
  bool found = false;

  if (i2c_mutex_ && xSemaphoreTake(i2c_mutex_, portMAX_DELAY) == pdTRUE) {
    found = readBytes(0x75, &who, 1) && (who == 0x68);
    if (found) {
      writeReg(0x6B, 0x00);  // wake
      writeReg(0x1C, 0x00);  // accel +-2g
      writeReg(0x1B, 0x00);  // gyro +-250dps
    }
    xSemaphoreGive(i2c_mutex_);
  }

  ok_ = found;
  filter_init_ = false;
  last_read_ms_ = millis();

  portENTER_CRITICAL(&mux_);
  sample_.ok = found;
  portEXIT_CRITICAL(&mux_);

  if (found) delay(50);
  return found;
}

bool ImuSensor::readNow() {
  if (!ok_) return false;
  uint8_t buf[14];
  bool read_ok = false;

  if (i2c_mutex_ && xSemaphoreTake(i2c_mutex_, portMAX_DELAY) == pdTRUE) {
    read_ok = readBytes(0x3B, buf, 14);
    xSemaphoreGive(i2c_mutex_);
  }
  if (!read_ok) return false;

  int16_t ax = (int16_t)((buf[0] << 8) | buf[1]);
  int16_t ay = (int16_t)((buf[2] << 8) | buf[3]);
  int16_t az = (int16_t)((buf[4] << 8) | buf[5]);
  int16_t gx = (int16_t)((buf[8] << 8) | buf[9]);
  int16_t gy = (int16_t)((buf[10] << 8) | buf[11]);
  int16_t gz = (int16_t)((buf[12] << 8) | buf[13]);

  float fax = ax / 16384.0f, fay = ay / 16384.0f, faz = az / 16384.0f;
  float fgx = gx / 131.0f,   fgy = gy / 131.0f,   fgz = gz / 131.0f;

  float acc_roll  = (atan2f(fay, faz) * 180.0f) / PI;
  float acc_pitch = (atan2f(-fax, sqrtf(fay * fay + faz * faz)) * 180.0f) / PI;

  uint32_t now = millis();
  float dt = (now - last_read_ms_) / 1000.0f;
  last_read_ms_ = now;
  if (dt <= 0.0f || dt > 0.25f) dt = 0.02f;

  portENTER_CRITICAL(&mux_);
  if (!filter_init_) {
    filt_roll_  = acc_roll;
    filt_pitch_ = acc_pitch;
    filter_init_ = true;
  } else {
    filt_roll_  = kImuFilterAlpha * (filt_roll_  + fgx * dt) + (1.0f - kImuFilterAlpha) * acc_roll;
    filt_pitch_ = kImuFilterAlpha * (filt_pitch_ + fgy * dt) + (1.0f - kImuFilterAlpha) * acc_pitch;
  }

  sample_.ok = true;
  sample_.ax = fax; sample_.ay = fay; sample_.az = faz;
  sample_.gx = fgx; sample_.gy = fgy; sample_.gz = fgz;
  sample_.roll_deg  = filt_roll_;
  sample_.pitch_deg = filt_pitch_;
  portEXIT_CRITICAL(&mux_);
  return true;
}

ImuSample ImuSensor::snapshot() const {
  ImuSample s;
  portENTER_CRITICAL(&mux_);
  s = sample_;
  portEXIT_CRITICAL(&mux_);
  return s;
}
