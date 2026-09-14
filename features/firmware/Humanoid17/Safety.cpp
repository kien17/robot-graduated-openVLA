#include "Safety.h"

Safety::Safety()
    : kill_pin_(-1), kill_enabled_(false), kill_active_low_(true),
      kill_triggered_(false), watchdog_timeout_ms_(3000), last_cmd_ms_(0) {}

void Safety::begin(int kill_switch_pin, float watchdog_timeout_s, bool estop_active_low) {
  kill_pin_ = kill_switch_pin;
  kill_active_low_ = estop_active_low;
  watchdog_timeout_ms_ = (uint32_t)(watchdog_timeout_s * 1000.0f);
  last_cmd_ms_ = millis();

  kill_enabled_ = (kill_pin_ >= 0);
  if (kill_enabled_) {
    pinMode(kill_pin_, kill_active_low_ ? INPUT_PULLUP : INPUT);
  }
}

void Safety::kick() { last_cmd_ms_ = millis(); }

bool Safety::check(bool& out_is_kill) {
  out_is_kill = false;

  // Kill switch: chi kich hoat 1 lan cho toi khi duoc reset qua kick()
  if (kill_enabled_) {
    int v = digitalRead(kill_pin_);
    bool active = kill_active_low_ ? (v == LOW) : (v == HIGH);
    if (active && !kill_triggered_) {
      kill_triggered_ = true;
      out_is_kill = true;
      return true;
    }
  }

  // Watchdog
  if (watchdog_timeout_ms_ > 0 && (millis() - last_cmd_ms_ > watchdog_timeout_ms_)) {
    last_cmd_ms_ = millis();  // tranh trigger lien tuc
    out_is_kill = false;
    return true;
  }

  return false;
}