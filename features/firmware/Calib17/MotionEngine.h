#ifndef CALIB17_MOTION_ENGINE_H
#define CALIB17_MOTION_ENGINE_H

#include <Arduino.h>
#include "motion_types.h"
#include "ServoHal.h"

class MotionEngine {
 public:
  MotionEngine();

  void begin(ServoHal* servo);

  // Tra ve nullptr neu bat dau duoc, nguoc lai la ten loi ("name", "kill", "rest", "busy").
  const char* start(const char* name, float param, uint32_t rest_ms, bool kill_active);
  void abort();
  void tick(uint32_t now_ms);

  MotionPhase phase() const { return phase_; }
  const char* phaseName() const;

 private:
  static bool parseName(const char* name, MotionKind& out_kind);
  static void computePose(MotionKind kind, float t_s, float dur_s, float param, float* out_rad);

  ServoHal* servo_;
  mutable portMUX_TYPE mux_;
  volatile MotionPhase phase_;
  MotionKind kind_;
  float param_;
  float dur_s_;
  uint32_t phase_ms_;
  uint32_t rest_ms_;
};

#endif  // CALIB17_MOTION_ENGINE_H
