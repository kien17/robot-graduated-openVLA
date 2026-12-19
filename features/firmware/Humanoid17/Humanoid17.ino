/*
 * Humanoid17 — Firmware ESP32-S3 cho robot 17DOF
 *
 * Kien truc:
 *   - Che do mac dinh (WIFI_AP_MODE = 1): ESP32 tu phat WiFi "OttoAI" (IP 192.168.4.1)
 *       + Web UI dieu khien truc tiep: http://192.168.4.1/
 *       + WebSocket Server truc tiep:  ws://192.168.4.1:81/
 *       + Tuy chon ket noi PC Hub:     ws://192.168.4.2:8080/ws/robot
 *   - Servo task (50Hz): noi suy 17 servo qua 2x PCA9685
 *   - Net task: WiFi AP/STA + HTTP + WebSocket, nhan lenh, gui telemetry
 *   - Sensor task (10Hz): MPU6050 + pin (tu bo qua neu chua dau mach)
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
#include "Comms.h"

// ==== Cau hinh mang ====
#define WIFI_AP_MODE    1                 // 1 = ESP32 tu phat WiFi (AP), 0 = bat WiFi co san (STA)
#define WIFI_SSID       "OttoAI"
#define WIFI_PASSWORD   "otto1234"        // >= 8 ky tu cho WPA2
#define HUB_HOST        "192.168.4.2"     // IP PC khi bat WiFi ESP32 (de "" neu khong dung hub.py)
#define HUB_PORT        8080
#define WS_SERVER_PORT  81                // WebSocket server tren ESP32: ws://192.168.4.1:81

// ==== Cau hinh phan cung / an toan (-1 = disable khi chua dau mach vao ESP32) ====
// LUU Y ESP32-S3: TUYET DOI KHONG dung GPIO 26..37 (chan SPI Flash / Octal PSRAM)!
#define BATTERY_ADC_PIN -1                // -1 = chua dau mach chia ap pin (chi dung GPIO 1..20 tren S3)
#define KILL_SWITCH_PIN -1                // -1 = chua dau nut dung khan cap
#define WATCHDOG_S      (float)3.0

// ==== Chu ky task ====
#define SERVO_HZ        50
#define SENSOR_HZ       10
#define SAFETY_HZ       20

ServoDriver  servo;
MotionPlayer motion;
Sensors      sensors;
Safety       safety;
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
  const float dt = 1.0f / SERVO_HZ;

  for (;;) {
    if (xSemaphoreTake(g_i2c_mutex, portMAX_DELAY) == pdTRUE) {
      servo.update(dt);
      xSemaphoreGive(g_i2c_mutex);
    }
    motion.update(dt);
    vTaskDelayUntil(&last, period);
  }
}

// ---------------------------------------------------------------------------
// Task: Sensor @ 10Hz — MPU6050 + pin, cap nhat cache
// ---------------------------------------------------------------------------
static void taskSensor(void* arg) {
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

    vTaskDelay(period);
  }
}

// ---------------------------------------------------------------------------
// Task: Net — WiFi AP/STA + HTTP + WebSocket (toan bo I/O mang o day)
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
        motion.stop();
        servo.freeze();
        comms.setState("error");
        comms.requestStatus();
      } else if (strcmp(comms.getState(), "running") == 0 && !motion.active()) {
        // Chi dua ve home khi robot dang o trang thai nhan lenh lien tuc ma bi dut ket noi
        Serial.println("[Safety] watchdog -> home");
        motion.stop();
        servo.homeAll();
        comms.setState("homing");
        comms.requestStatus();
      }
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

  // 1. Servo: Wire.begin(1,2) + do tim 2x PCA9685 + home
  servo.begin();
  motion.begin(&servo);
  Serial.println("[main] servo + motion ready");

  // 2. Cam bien (dung chung bus I2C; tat ADC pin khi BATTERY_ADC_PIN = -1)
  sensors.begin(BATTERY_ADC_PIN);

  // 3. An toan
  safety.begin(KILL_SWITCH_PIN, WATCHDOG_S);
  comms.setState("ready");

  // 4. Mang (WIFI_AP_MODE = 1 -> ESP32 tu phat WiFi "OttoAI")
  comms.begin(WIFI_SSID, WIFI_PASSWORD, HUB_HOST, HUB_PORT,
              &servo, &motion, &safety, WIFI_AP_MODE != 0, WS_SERVER_PORT);
  Serial.println("[main] comms started");

  // 5. Tasks (cap du stack cho ESP-IDF v5 / Arduino-ESP32 4.x)
  xTaskCreatePinnedToCore(taskNet,    "net",    16384, nullptr, 2,  nullptr, 0);
  xTaskCreatePinnedToCore(taskSensor, "sensor",  6144, nullptr, 3,  nullptr, 0);
  xTaskCreatePinnedToCore(taskServo,  "servo",   6144, nullptr, 10, nullptr, 1);
  xTaskCreatePinnedToCore(taskSafety, "safety",  4096, nullptr, 5,  nullptr, 1);

  Serial.println("[main] tasks started");
}


void loop() {
  // Khong dung: moi viec chay trong cac FreeRTOS task o tren.
  vTaskDelay(pdMS_TO_TICKS(1000));
}
