/*
 * Calib17 — Cong cu hieu chinh (calibration) 17DOF tren ESP32-S3 (Modular Architecture)
 *
 * Kien truc module hoa dong bo voi Humanoid17:
 *   - config_pins.h   : Bang chan + compile-time guard chong trung chan Camera
 *   - CalibStorage    : NVS Preferences + Export JSON chuan calib_17dof.json
 *   - ServoHal        : PCA9685 (0x40) + LEDC (ch0, ch1), clamp an toan, noi suy 50Hz
 *   - ImuSensor       : MPU6050 (0x68) dung chung g_i2c_mutex
 *   - MotionEngine    : State machine dong tac mau (wave, bow, squat, walk, turn)
 *   - CameraStream    : (Optional #if ENABLE_CAMERA) esp_camera + WebSocket /ws/camera (Core 0)
 *   - CalibWeb        : WebServer (:80) + REST API (/api/*) + web_ui.h
 *
 * Libraries (Arduino Library Manager):
 *   - Adafruit PWM Servo Driver Library
 *   - ArduinoJson (v6)
 *   - WebSockets (Links2004) by Markus Sattler (khi ENABLE_CAMERA=1)
 */

#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>

#include "config_pins.h"
#include "motion_types.h"
#include "CalibStorage.h"
#include "ServoHal.h"
#include "ImuSensor.h"
#include "MotionEngine.h"
#include "CameraStream.h"
#include "BalanceController.h"
#include "RlWalkController.h"
#include "CalibWeb.h"

SemaphoreHandle_t g_i2c_mutex = nullptr;

CalibStorage      g_storage;
ServoHal          g_servo;
ImuSensor         g_imu;
MotionEngine      g_motion;
CameraStream      g_camera;
BalanceController g_balance;
RlWalkController  g_rl_walk;
CalibWeb          g_web(80);

// ---------------------------------------------------------------------------
// Task: Servo @ 50Hz (Core 1) — IMU + Balance PID + motion + noi suy PWM
// ---------------------------------------------------------------------------
static void taskServo(void* arg) {
  TickType_t last = xTaskGetTickCount();
  const TickType_t period = pdMS_TO_TICKS(1000 / SERVO_FREQ);
  const float dt_s = 1.0f / (float)SERVO_FREQ;

  for (;;) {
    uint32_t now = millis();
    bool kill = (digitalRead(KILL_PIN) == LOW);

    g_imu.readNow();

    if (kill) {
      g_motion.abort();
      g_balance.resetIntegral();
      g_rl_walk.abort();
    } else if (g_motion.phase() != MP_IDLE) {
      g_motion.tick(now);
    } else if (!g_servo.snapshot().sweep_active) {
      float walk_rad[NUM_CH];
      if (g_rl_walk.update(g_imu.snapshot(), dt_s, walk_rad)) {
        // RL/CPG output is already in MJCF joint axis frame; do NOT apply kSimSign again.
        g_servo.applyRawRad(walk_rad, g_rl_walk.jointDirs());
      } else {
        float bal_rad[NUM_CH];
        if (g_balance.update(g_imu.snapshot(), dt_s, bal_rad)) {
          g_servo.applyPoseRad(bal_rad);
        }
      }
    }
    g_servo.tick(now, kill);

    vTaskDelayUntil(&last, period);
  }
}

static void scanI2C() {
  Serial.print("[i2c] devices:");
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) Serial.printf(" 0x%02X", addr);
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n=== Calib17 boot (modular) ===");

  pinMode(KILL_PIN, INPUT_PULLUP);
  g_i2c_mutex = xSemaphoreCreateMutex();

  // Khoi tao Camera DAU TIEN (dung LEDC_TIMER_0/CH_0 giong code test) truoc Servo & WiFi
  g_camera.begin();

  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(I2C_CLOCK);
  scanI2C();

  g_storage.begin();
  Serial.printf("[calib] NVS: %s\n", g_storage.isLoaded() ? "da load" : "mac dinh 150/600/375");

  g_servo.begin(g_i2c_mutex, &g_storage);
  g_motion.begin(&g_servo);
  g_rl_walk.begin();

  g_imu.begin(g_i2c_mutex);
  Serial.printf("[imu] MPU6050: %s\n", g_imu.isOk() ? "OK (0x68)" : "khong thay - bo qua");

  WiFi.mode(WIFI_AP_STA);
  WiFi.softAP(AP_SSID, AP_PASS, AP_CHANNEL);
  Serial.println("[net] SoftAP: " + String(AP_SSID) + " -> http://192.168.4.1");
  if (strlen(STA_SSID) > 0) {
    Serial.printf("[net] Ket noi STA WiFi: %s...\n", STA_SSID);
    WiFi.begin(STA_SSID, STA_PASS);
  }

  g_camera.startStreamServer(81);
  g_camera.startTask();

  g_web.begin(&g_storage, &g_servo, &g_imu, &g_motion, &g_camera, &g_balance, &g_rl_walk);
  Serial.println("=== Calib17 ready ===");

  // 8192 words/bytes stack margin: RL walk MLP uses ~0.8KB local stack.
  xTaskCreatePinnedToCore(taskServo, "servo", 8192, nullptr, 8, nullptr, 1);
}

void loop() {
  g_web.handleClient();
  vTaskDelay(pdMS_TO_TICKS(2));
}
