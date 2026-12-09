/*
 * Humanoid17 — Firmware ESP32-S3 cho robot 17DOF (bridge-only)
 *
 * Kien truc: ESP32 = WebSocket CLIENT -> hub tren PC (features/server/hub.py).
 *   - Servo task (50Hz): noi suy 17 servo qua 2x PCA9685 + gait/balance
 *   - Net task: WiFi + WebSocket, nhan lenh, gui telemetry
 *   - Sensor task (50Hz): MPU6050 + pin (telemetry van gui ~10Hz)
 *   - Safety task: kill switch + watchdog -> home
 *
 * Cau hinh joint sinh tu features/configs/robot_config.yaml qua features/firmware/tools/gen_config.py.
 * Giao thuc: docs/protocol.md
 *
 * Libraries (Arduino Library Manager):
 *   - Adafruit PWM Servo Driver Library
 *   - ArduinoJson (v6)
 *   - WebSockets (Links2004) by Markus Sattler
 */

#include <Arduino.h>
#include <Wire.h>
#include "robot17_config.h"
#include "ServoDriver.h"
#include "MotionPlayer.h"
#include "Sensors.h"
#include "Safety.h"
#include "GaitController.h"
#include "Comms.h"

// ==== Cau hinh mang (dong bo voi features/configs/robot_config.yaml: hardware.esp32) ====
#define WIFI_SSID       "OttoAI"
#define WIFI_PASSWORD   "otto1234"
#define AP_SSID         "Humanoid17-Setup"
#define HUB_HOST        "192.168.4.2"     // Dat IP WiFi cua PC chay hub thanh dia chi nay
#define HUB_PORT        8080

// ==== An toan (configs: hardware.safety) ====
#define KILL_SWITCH_PIN 4                 // -1 = disable
#define WATCHDOG_S      (float)3.0

// ==== Chu ky task ====
#define SERVO_HZ        50
#define SENSOR_HZ       50   // dong bo voi SERVO_HZ de IMU kip vong can bang
#define SAFETY_HZ       20

ServoDriver  servo;
MotionPlayer motion;
Sensors      sensors;
Safety       safety;
GaitController gait;
Comms        comms;

SemaphoreHandle_t g_i2c_mutex = nullptr;

// Cache cam bien chia se giua sensor task va net task
static ImuData g_imu;
static float   g_battery = 0.0f;
static portMUX_TYPE g_sensor_mux = portMUX_INITIALIZER_UNLOCKED;


// ---------------------------------------------------------------------------
// Task: Servo @ 50Hz — noi suy + ghi PWM
// ---------------------------------------------------------------------------
static void taskServo(void* arg) {
  TickType_t last = xTaskGetTickCount();
  const TickType_t period = pdMS_TO_TICKS(1000 / SERVO_HZ);
  unsigned long last_us = micros();

  for (;;) {
    unsigned long now_us = micros();
    float dt = (now_us - last_us) / 1000000.0f;
    last_us = now_us;
    if (dt < 0.001f || dt > 0.1f) dt = 1.0f / SERVO_HZ;

    // Snapshot IMU (cap nhat boi sensor task @50Hz)
    ImuData imu;
    portENTER_CRITICAL(&g_sensor_mux);
    imu = g_imu;
    portEXIT_CRITICAL(&g_sensor_mux);

    if (xSemaphoreTake(g_i2c_mutex, portMAX_DELAY) == pdTRUE) {
      // Uu tien gait neu dang di bo, neu khong moi phat motion preset.
      if (gait.active()) {
        gait.update(dt, imu);
      } else {
        motion.update(dt);
      }
      servo.update(dt);
      xSemaphoreGive(g_i2c_mutex);
    }
    vTaskDelayUntil(&last, period);
  }
}

// ---------------------------------------------------------------------------
// Task: Sensor @ 50Hz — MPU6050 + pin, cap nhat cache
// (telemetry WebSocket van gui ~10Hz trong Comms::loop)
// ---------------------------------------------------------------------------
static void taskSensor(void* arg) {
  TickType_t last = xTaskGetTickCount();
  const TickType_t period = pdMS_TO_TICKS(1000 / SENSOR_HZ);

  for (;;) {
    ImuData imu;
    float battery = 0.0f;

    if (xSemaphoreTake(g_i2c_mutex, portMAX_DELAY) == pdTRUE) {
      sensors.readImu(imu);
      battery = sensors.readBatteryVolts();
      xSemaphoreGive(g_i2c_mutex);
    }

    portENTER_CRITICAL(&g_sensor_mux);
    g_imu = imu;
    g_battery = battery;
    portEXIT_CRITICAL(&g_sensor_mux);

    vTaskDelayUntil(&last, period);
  }
}

// ---------------------------------------------------------------------------
// Task: Net — WiFi + WebSocket (toan bo I/O mang o day)
// ---------------------------------------------------------------------------
static void taskNet(void* arg) {
  for (;;) {
    // cap nhat cache cam bien cho telemetry
    ImuData imu;
    float battery;
    portENTER_CRITICAL(&g_sensor_mux);
    imu = g_imu;
    battery = g_battery;
    portEXIT_CRITICAL(&g_sensor_mux);
    comms.updateSensorCache(imu, battery);

    comms.loop();
    vTaskDelay(pdMS_TO_TICKS(10));
  }
}

// ---------------------------------------------------------------------------
// Task: Safety @ 20Hz — kill switch + watchdog
// ---------------------------------------------------------------------------
static void taskSafety(void* arg) {
  const TickType_t period = pdMS_TO_TICKS(1000 / SAFETY_HZ);

  for (;;) {
    bool is_kill = false;
    if (safety.check(is_kill)) {
      if (is_kill) {
        Serial.println("[Safety] KILL SWITCH -> freeze");
        if (gait.active()) gait.abort();  // dung gait ngay, khong de no ghi de freeze
        motion.stop();
        if (xSemaphoreTake(g_i2c_mutex, portMAX_DELAY) == pdTRUE) {
          servo.freeze();
          xSemaphoreGive(g_i2c_mutex);
        }
        comms.setState("error");
      } else {
        Serial.println("[Safety] watchdog -> home");
        if (gait.active()) gait.abort();
        motion.stop();
        if (xSemaphoreTake(g_i2c_mutex, portMAX_DELAY) == pdTRUE) {
          servo.homeAll();
          xSemaphoreGive(g_i2c_mutex);
        }
        comms.setState("homing");
      }
      comms.requestStatus();
    }
    vTaskDelay(period);
  }
}


void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== Humanoid17 boot ===");

  g_i2c_mutex = xSemaphoreCreateMutex();
  if (g_i2c_mutex == nullptr) {
    Serial.println("[FATAL] khong tao duoc i2c mutex");
    while (true) delay(1000);
  }

  // 1. Servo: Wire.begin(1,2) + 2x PCA9685 + home
  servo.begin();
  motion.begin(&servo);
  gait.begin(&servo);
  Serial.println("[main] servo + motion + gait ready");

  // 2. Cam bien (dung chung bus I2C)
  sensors.begin();

  // 3. An toan
  safety.begin(KILL_SWITCH_PIN, WATCHDOG_S);
  comms.setState("ready");

  // 4. Mang
  comms.begin(AP_SSID, HUB_HOST, HUB_PORT, &servo, &motion,
              &safety, &gait);
  Serial.println("[main] comms started");

  // 5. Tasks
  xTaskCreatePinnedToCore(taskNet,    "net",    8192, nullptr, 2, nullptr, 0);
  xTaskCreatePinnedToCore(taskSensor, "sensor", 4096, nullptr, 3, nullptr, 0);
  xTaskCreatePinnedToCore(taskServo,  "servo",  6144, nullptr, 10, nullptr, 1);
  xTaskCreatePinnedToCore(taskSafety, "safety", 2048, nullptr, 5, nullptr, 1);

  Serial.println("[main] tasks started");
}


void loop() {
  // Khong dung: moi viec chay trong cac FreeRTOS task o tren.
  vTaskDelay(pdMS_TO_TICKS(1000));
}