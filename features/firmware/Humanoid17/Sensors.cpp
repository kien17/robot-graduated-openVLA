#include <Wire.h>
#include "Sensors.h"

// MPU6050 (features/configs/robot_config.yaml: hardware.imu)
#define MPU6050_ADDR        0x68
#define MPU6050_REG_WHOAMI  0x75
#define MPU6050_REG_PWR_MGMT_1 0x6B
#define MPU6050_REG_ACCEL_CONFIG 0x1C
#define MPU6050_REG_GYRO_CONFIG  0x1B
#define MPU6050_REG_ACCEL_XOUT_H 0x3B

#define ACCEL_SCALE_4G  8192.0f     // LSB/g  (AFS_SEL=1 -> +-4g)
#define GYRO_SCALE_500  65.5f       // LSB/(deg/s) (+-500 dps)
#define DEG2RAD (3.14159265f / 180.0f)
#define GRAVITY 9.80665f

// Luu y ESP32-S3: TUYET DOI KHONG dung GPIO 26..37 (chan Flash / Octal PSRAM)!
// Khi chua dau mach chia ap pin, de battery_adc_pin = -1.
#define BATTERY_DIVIDER 2.0f

static bool isValidAdcPin(int pin) {
  if (pin < 0) return false;
#if defined(CONFIG_IDF_TARGET_ESP32S3)
  // Tren ESP32-S3, ADC chi nam o GPIO 1..20; GPIO 26..37 danh cho SPI Flash / OPI PSRAM.
  if (pin < 1 || pin > 20) return false;
#endif
  return true;
}

Sensors::Sensors()
    : roll_(0), pitch_(0), yaw_(0), last_imu_ms_(0), battery_pin_(-1), imu_ok_(false) {}

void Sensors::begin(int battery_adc_pin) {
  if (isValidAdcPin(battery_adc_pin)) {
    battery_pin_ = battery_adc_pin;
    pinMode(battery_pin_, INPUT);
  } else {
    battery_pin_ = -1;
    if (battery_adc_pin >= 0) {
      Serial.printf("[Sensors] CANH BAO: GPIO %d khong hop le cho ADC tren ESP32-S3 -> tat doc pin\n",
                    battery_adc_pin);
    }
  }

  uint8_t who = 0;
  imu_ok_ = readBytes(MPU6050_ADDR, MPU6050_REG_WHOAMI, &who, 1) && (who == 0x68);
  if (!imu_ok_) {
    Serial.println("[Sensors] MPU6050 not found (bo qua IMU)");
    return;
  }

  writeReg(MPU6050_ADDR, MPU6050_REG_PWR_MGMT_1, 0x00);      // wake
  writeReg(MPU6050_ADDR, MPU6050_REG_ACCEL_CONFIG, 1 << 3);  // +-4g
  writeReg(MPU6050_ADDR, MPU6050_REG_GYRO_CONFIG, 1 << 3);   // +-500 dps
  delay(50);

  // Calibration offset don gian
  ImuData d;
  for (int i = 0; i < 50; i++) {
    readImu(d);
    delay(5);
  }
  last_imu_ms_ = millis();
  Serial.println("[Sensors] MPU6050 OK");
}

bool Sensors::writeReg(uint8_t addr, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

bool Sensors::readBytes(uint8_t addr, uint8_t reg, uint8_t* buf, uint8_t len) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)addr, (int)len) != len) return false;
  for (uint8_t i = 0; i < len; i++) buf[i] = Wire.read();
  return true;
}

bool Sensors::readImu(ImuData& out) {
  out = ImuData();
  if (!imu_ok_) {
    out.quat[0] = 1.0f;
    return false;
  }

  uint8_t buf[14];
  if (!readBytes(MPU6050_ADDR, MPU6050_REG_ACCEL_XOUT_H, buf, 14)) return false;

  int16_t axr = (int16_t)((buf[0] << 8) | buf[1]);
  int16_t ayr = (int16_t)((buf[2] << 8) | buf[3]);
  int16_t azr = (int16_t)((buf[4] << 8) | buf[5]);
  int16_t gxr = (int16_t)((buf[8] << 8) | buf[9]);
  int16_t gyr = (int16_t)((buf[10] << 8) | buf[11]);
  int16_t gzr = (int16_t)((buf[12] << 8) | buf[13]);

  float ax = (axr / ACCEL_SCALE_4G) * GRAVITY;
  float ay = (ayr / ACCEL_SCALE_4G) * GRAVITY;
  float az = (azr / ACCEL_SCALE_4G) * GRAVITY;
  float gx = (gxr / GYRO_SCALE_500) * DEG2RAD;
  float gy = (gyr / GYRO_SCALE_500) * DEG2RAD;
  float gz = (gzr / GYRO_SCALE_500) * DEG2RAD;

  unsigned long now = millis();
  float dt = (now - last_imu_ms_) / 1000.0f;
  last_imu_ms_ = now;
  if (dt <= 0 || dt > 0.5f) dt = 0.01f;

  updateOrientation(ax, ay, az, gx, gy, gz, dt);

  out.accel[0] = ax; out.accel[1] = ay; out.accel[2] = az;
  out.gyro[0] = gx;  out.gyro[1] = gy;  out.gyro[2] = gz;

  // Euler (roll,pitch,yaw) -> quaternion (ZYX)
  float cy = cosf(yaw_ * 0.5f),  sy = sinf(yaw_ * 0.5f);
  float cp = cosf(pitch_ * 0.5f), sp = sinf(pitch_ * 0.5f);
  float cr = cosf(roll_ * 0.5f),  sr = sinf(roll_ * 0.5f);
  out.quat[0] = cr * cp * cy + sr * sp * sy;  // w
  out.quat[1] = sr * cp * cy - cr * sp * sy;  // x
  out.quat[2] = cr * sp * cy + sr * cp * sy;  // y
  out.quat[3] = cr * cp * sy - sr * sp * cy;  // z
  return true;
}

void Sensors::updateOrientation(float ax, float ay, float az, float gx, float gy, float gz, float dt) {
  // Bo loc bo sung don gian (accel chinh roll/pitch, gyro tich phan)
  float acc_roll = atan2f(ay, az);
  float acc_pitch = atan2f(-ax, sqrtf(ay * ay + az * az));

  const float alpha = 0.98f;
  roll_ = alpha * (roll_ + gx * dt) + (1.0f - alpha) * acc_roll;
  pitch_ = alpha * (pitch_ + gy * dt) + (1.0f - alpha) * acc_pitch;
  yaw_ += gz * dt;
}

float Sensors::readBatteryVolts() {
  if (battery_pin_ < 0) return 0.0f;
  long raw = 0;
  for (int i = 0; i < 8; i++) raw += analogRead(battery_pin_);
  raw /= 8;
  float v = (raw / 4095.0f) * 3.3f * BATTERY_DIVIDER;
  return v;
}