#ifndef SAFETY_H
#define SAFETY_H

#include <Arduino.h>

// Wrapper an toan phia ESP32:
//  - Kill switch (GPIO, tuy chon): keo xuong GND -> dung ngay (freeze + home)
//  - Watchdog: khong nhan lenh trong X giay -> ve home
class Safety {
 public:
  Safety();

  void begin(int kill_switch_pin, float watchdog_timeout_s, bool estop_active_low = true);
  void kick();                       // reset watchdog (goi khi nhan lenh)
  void setKillEnabled(bool en) { kill_enabled_ = en; }

  // Tra ve true neu co su kien can xu ly (kill switch kich hoat / watchdog).
  // out_is_kill: true = kill switch, false = watchdog
  bool check(bool& out_is_kill);

  void setWatchdogTimeout(float s) { watchdog_timeout_ms_ = (uint32_t)(s * 1000.0f); }
  bool killTriggered() const { return kill_triggered_; }

 private:
  int kill_pin_;
  bool kill_enabled_;
  bool kill_active_low_;
  bool kill_triggered_;
  uint32_t watchdog_timeout_ms_;
  uint32_t last_cmd_ms_;
};

#endif  // SAFETY_H