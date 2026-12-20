#include "ImuSensor.h"
#include <Wire.h>
#include <math.h>
#include "config_pins.h"

static constexpr float kImuFilterAlpha = 0.98f;  // Complementary filter (gyro 98% + accel 2%)

float ImuSensor::wrap180(float deg) {
  while (deg > 180.0f) deg -= 360.0f;
  while (deg < -180.0f) deg += 360.0f;
  return deg;
}

ImuSensor::ImuSensor()
    : i2c_mutex_(nullptr),
      mux_(portMUX_INITIALIZER_UNLOCKED),
      ok_(false),
      filter_init_(false),
      upside_down_(false),
      last_read_ms_(0),
      filt_roll_(0.0f),
      filt_pitch_(0.0f),
      roll_offset_(0.0f),
      pitch_offset_(0.0f),
      gx_bias_(0.0f),
      gy_bias_(0.0f),
      gz_bias_(0.0f) {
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
      writeReg(0x1A, 0x03);  // DLPF ~42-44Hz giam nhieu rung servo
      writeReg(0x1C, 0x00);  // accel +-2g
      writeReg(0x1B, 0x00);  // gyro +-250dps
    }
    xSemaphoreGive(i2c_mutex_);
  }

  ok_ = found;
  filter_init_ = false;
  upside_down_ = false;
  roll_offset_ = 0.0f;
  pitch_offset_ = 0.0f;
  gx_bias_ = gy_bias_ = gz_bias_ = 0.0f;
  last_read_ms_ = millis();

  if (found) {
    delay(50);
    // Lay mau tinh luc khoi dong: tu nhan dien MPU gan up (az < 0),
    // hieu chuan gyro bias va zero goc nghieng lap dat (roll/pitch offset).
    float sax = 0.0f, say = 0.0f, saz = 0.0f;
    float sgx = 0.0f, sgy = 0.0f, sgz = 0.0f;
    int valid = 0;
    for (int i = 0; i < 40; ++i) {
      uint8_t buf[14];
      bool r = false;
      if (i2c_mutex_ && xSemaphoreTake(i2c_mutex_, portMAX_DELAY) == pdTRUE) {
        r = readBytes(0x3B, buf, 14);
        xSemaphoreGive(i2c_mutex_);
      }
      if (r) {
        int16_t ax = (int16_t)((buf[0] << 8) | buf[1]);
        int16_t ay = (int16_t)((buf[2] << 8) | buf[3]);
        int16_t az = (int16_t)((buf[4] << 8) | buf[5]);
        int16_t gx = (int16_t)((buf[8] << 8) | buf[9]);
        int16_t gy = (int16_t)((buf[10] << 8) | buf[11]);
        int16_t gz = (int16_t)((buf[12] << 8) | buf[13]);
        sax += ax / 16384.0f;
        say += ay / 16384.0f;
        saz += az / 16384.0f;
        sgx += gx / 131.0f;
        sgy += gy / 131.0f;
        sgz += gz / 131.0f;
        ++valid;
      }
      delay(3);
    }

    if (valid > 0) {
      float ax0 = sax / valid;
      float ay0 = say / valid;
      float az0 = saz / valid;
      gx_bias_ = sgx / valid;
      gy_bias_ = sgy / valid;
      gz_bias_ = sgz / valid;

      // Neu cam bien gan up mat (LED quay xuong, az < 0): xoay he truc 180 do quanh truc X
      // de az duong (+1g), tranh nhay bien -180 <-> +180 cua atan2f(ay, az).
      if (az0 < 0.0f) {
        upside_down_ = true;
        ay0 = -ay0;
        az0 = -az0;
      }

      roll_offset_  = (atan2f(ay0, az0) * 180.0f) / PI;
      pitch_offset_ = (atan2f(-ax0, sqrtf(ay0 * ay0 + az0 * az0)) * 180.0f) / PI;
      Serial.printf("[imu] calib OK (%d samples): upside_down=%s, zero_roll=%.1f deg, zero_pitch=%.1f deg\n",
                    valid, upside_down_ ? "YES" : "NO", roll_offset_, pitch_offset_);
    }
    last_read_ms_ = millis();
  }

  portENTER_CRITICAL(&mux_);
  sample_.ok = found;
  portEXIT_CRITICAL(&mux_);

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

  float fax = ax / 16384.0f;
  float fay = ay / 16384.0f;
  float faz = az / 16384.0f;
  float fgx = (gx / 131.0f) - gx_bias_;
  float fgy = (gy / 131.0f) - gy_bias_;
  float fgz = (gz / 131.0f) - gz_bias_;

  if (upside_down_) {
    // Xoay 180 do quanh truc X -> dua cam bien gan up ve he truc thang dung
    fay = -fay;
    faz = -faz;
    fgy = -fgy;
    fgz = -fgz;
  }

  float acc_roll  = wrap180(((atan2f(fay, faz) * 180.0f) / PI) - roll_offset_);
  float acc_pitch = wrap180(((atan2f(-fax, sqrtf(fay * fay + faz * faz)) * 180.0f) / PI) - pitch_offset_);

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
    float pred_roll  = wrap180(filt_roll_  + fgx * dt);
    float pred_pitch = wrap180(filt_pitch_ + fgy * dt);
    filt_roll_  = wrap180(pred_roll  + (1.0f - kImuFilterAlpha) * wrap180(acc_roll  - pred_roll));
    filt_pitch_ = wrap180(pred_pitch + (1.0f - kImuFilterAlpha) * wrap180(acc_pitch - pred_pitch));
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
