#ifndef SENSORS_H
#define SENSORS_H

#include <Arduino.h>
#include <math.h>

struct ImuData {
  float quat[4];   // [w,x,y,z]
  float accel[3];  // m/s^2
  float gyro[3];   // rad/s
};

class Sensors {
 public:
  Sensors();
  void begin(int battery_adc_pin = -1);  // bat dau IMU + ADC pin (-1 = tat); khong crash neu chua dau mach
  bool imuOk() const { return imu_ok_; }
  bool readImu(ImuData& out);
  float readBatteryVolts();

 private:
  bool writeReg(uint8_t addr, uint8_t reg, uint8_t val);
  bool readBytes(uint8_t addr, uint8_t reg, uint8_t* buf, uint8_t len);

  void updateOrientation(float ax, float ay, float az, float gx, float gy, float gz, float dt);
  float roll_, pitch_, yaw_;   // (rad)
  unsigned long last_imu_ms_;
  int battery_pin_;
  bool imu_ok_;
};

#endif  // SENSORS_H