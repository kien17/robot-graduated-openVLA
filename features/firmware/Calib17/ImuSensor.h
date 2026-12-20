#ifndef CALIB17_IMU_SENSOR_H
#define CALIB17_IMU_SENSOR_H

#include <Arduino.h>

struct ImuSample {
  bool ok;
  float ax, ay, az;
  float gx, gy, gz;
  float roll_deg;
  float pitch_deg;
};

class ImuSensor {
 public:
  ImuSensor();

  bool begin(SemaphoreHandle_t i2c_mutex);
  bool readNow();
  bool isOk() const { return ok_; }
  ImuSample snapshot() const;

 private:
  bool writeReg(uint8_t reg, uint8_t val);
  bool readBytes(uint8_t reg, uint8_t* buf, uint8_t len);
  static float wrap180(float deg);

  SemaphoreHandle_t i2c_mutex_;
  mutable portMUX_TYPE mux_;
  bool ok_;
  bool filter_init_;
  bool upside_down_;
  uint32_t last_read_ms_;
  float filt_roll_;
  float filt_pitch_;
  float roll_offset_;
  float pitch_offset_;
  float gx_bias_;
  float gy_bias_;
  float gz_bias_;
  ImuSample sample_;
};

#endif  // CALIB17_IMU_SENSOR_H
