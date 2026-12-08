#ifndef CALIB17_CALIB_STORAGE_H
#define CALIB17_CALIB_STORAGE_H

#include <Arduino.h>
#include <Preferences.h>
#include "motion_types.h"

struct CalibEntry {
  uint16_t pulse_home;
  uint16_t pulse_min;
  uint16_t pulse_max;
};

class CalibStorage {
 public:
  CalibStorage();

  void begin();
  bool load();
  void save();
  void resetDefault();

  bool isLoaded() const { return loaded_; }

  CalibEntry getEntry(int idx) const;
  void setMark(int idx, const char* edge, uint16_t pulse);

  // Thread-safe copy toan bo bang calib
  void copyAll(CalibEntry* out) const;

  // Xuat JSON chuan calib_17dof.json
  String exportJson() const;

  static const char* sciName(int idx);
  static const char* vnName(int idx);

 private:
  mutable portMUX_TYPE mux_;
  Preferences prefs_;
  CalibEntry entries_[NUM_CH];
  bool loaded_;
};

#endif  // CALIB17_CALIB_STORAGE_H
