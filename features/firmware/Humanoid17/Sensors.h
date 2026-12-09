#ifndef SENSORS_H
#define SENSORS_H

#include <Arduino.h>
#include <math.h>

struct ImuData {
  float quat[4];   // [w,x,y,z]
  float accel[3];  // m/s^2
  float gyro[3];   // rad/s
  float roll;      // rad (da loc complementary)
  float pitch;     // rad (da loc complementary)
  float yaw;       // rad (tich phan gyro)
};

class Sensors {
 public:
  Sensors();
  void begin();               // bat dau IMU + ADC pin; khong crash neu IMU loi
  bool imuOk() const { return imu_ok_; }
  bool readImu(ImuData& out);
  float readBatteryVolts();

  // Gia tri Euler da loc (rad)
  float roll() const { return roll_; }
  float pitch() const { return pitch_; }
  float yaw() const { return yaw_; }

 private:
  bool writeReg(uint8_t addr, uint8_t reg, uint8_t val);
  bool readBytes(uint8_t addr, uint8_t reg, uint8_t* buf, uint8_t len);

  void updateOrientation(float ax, float ay, float az, float gx, float gy, float gz, float dt);
  float roll_, pitch_, yaw_;   // (rad)
  unsigned long last_imu_us_;
  bool imu_ok_;
};

#endif  // SENSORS_H