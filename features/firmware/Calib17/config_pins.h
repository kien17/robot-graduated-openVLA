#ifndef CALIB17_CONFIG_PINS_H
#define CALIB17_CONFIG_PINS_H

/*
 * Calib17 — Pin map & Hardware Configuration (ESP32-S3).
 *
 * Ho tro 2 che do phan cung:
 *   - ENABLE_CAMERA = 0 : ESP32-S3 WROOM tran (I2C=1/2, KILL=4, SR=9, NECK=18)
 *   - ENABLE_CAMERA = 1 : 1 board ESP32-S3 CAM chung (tu dong doi KILL/SR/NECK
 *                         sang GPIO an toan khong trung voi chan Camera)
 *
 * Kiem tra xung dot chan GPIO duoc thuc hien ngay luc bien dich (#error).
 */

// ===========================================================================
// Che do Camera
// ===========================================================================
#define ENABLE_CAMERA          1           // 1 = bat camera stream, 0 = tat camera

// ---- Chon kieu chan Camera (chi dung khi ENABLE_CAMERA == 1) ----
#define CAMERA_MODEL_FREENOVE_ESP32S3_CAM
// #define CAMERA_MODEL_XIAO_ESP32S3
// #define CAMERA_MODEL_AI_THINKER_ESP32S3_CAM

// ===========================================================================
// I2C (PCA9685 0x40 + MPU6050 0x68)
// ===========================================================================
#define PIN_I2C_SDA            1
#define PIN_I2C_SCL            2
#define I2C_CLOCK              100000

// ===========================================================================
// PCA9685 #1 (16 MG995)
// ===========================================================================
#define PCA9685_ADDR           0x40
#define PCA9685_OSC            27000000
#define SERVO_FREQ             50          // Hz

#define PWM_DEFAULT_MIN        150
#define PWM_DEFAULT_MAX        600
#define PWM_DEFAULT_HOME       375         // ~90 deg
#define PWM_HARD_LO            80          // clamp an toan tuyet doi
#define PWM_HARD_HI            720

// Gioi han an toan THEO KHOP
#define PWM_SAFE_DEFAULT_MIN   80
#define PWM_SAFE_DEFAULT_MAX   720
#define PWM_SAFE_CH9_MIN       200         // Kenh 9 (vai phai): bien hep tranh vang co cau
#define PWM_SAFE_CH9_MAX       520

// ===========================================================================
// LEDC Servo & Kill Switch (tach theo che do Camera de tranh trung chan)
// ===========================================================================
#define NECK_LEDC_CHANNEL      2           // Ch2/Ch3 -> Timer 1 (de danh Timer 0 + Ch0 cho Camera)
#define SHOULDER_RIGHT_CH      9
#define SHOULDER_RIGHT_LEDC_CH 3           // Ghim cung ch3, Timer 1 (Core 3.x)
#define SERVO_LEDC_RES         14          // bit (ESP32-S3 LEDC toi da 14-bit)
#define SERVO_LEDC_FREQ        50          // Hz

#if ENABLE_CAMERA
  // Board ESP32-S3 CAM dung chung: dung cac GPIO trong, tranh chan Camera & PSRAM (26..37)
  #if defined(CAMERA_MODEL_FREENOVE_ESP32S3_CAM)
    #define KILL_PIN             41        // Input INPUT_PULLUP (tranh Camera & SD/LED)
    #define SHOULDER_RIGHT_GPIO  14        // Vai phai (bypass PCA ch9) -> GPIO14 (3.3V chuan)
    #define NECK_GPIO            21        // Co MG90 -> GPIO21 (3.3V chuan, tranh LED GPIO48)
  #elif defined(CAMERA_MODEL_XIAO_ESP32S3)
    #define KILL_PIN             4
    #define SHOULDER_RIGHT_GPIO  9
    #define NECK_GPIO            3         // XIAO CAM dung GPIO18 cho D2 -> doi sang GPIO3
  #elif defined(CAMERA_MODEL_AI_THINKER_ESP32S3_CAM)
    #define KILL_PIN             3         // AI-Thinker CAM dung 4..18, 21 -> doi sang 3/47/48
    #define SHOULDER_RIGHT_GPIO  47
    #define NECK_GPIO            48
  #endif
#else
  // ESP32-S3 khi tat camera (ENABLE_CAMERA = 0) — dong bo chan servo 14/21
  #define KILL_PIN               4         // Active-low (noi GND = KILL)
  #define SHOULDER_RIGHT_GPIO    14        // Vai phai (bypass PCA ch9) -> GPIO14
  #define NECK_GPIO              21        // Co MG90 -> GPIO21
#endif

// ===========================================================================
// WiFi & Hub
// ===========================================================================
#define AP_SSID                "OttoAI-Calib"
#define AP_PASS                "otto1234"
#define AP_CHANNEL             1

#define STA_SSID               ""          // Dien ten WiFi nha/lab de stream Camera len Hub PC
#define STA_PASS               ""          // Dien mat khau WiFi
#define HUB_HOST               "192.168.1.100"
#define HUB_PORT               8080
#define HUB_CAM_PATH           "/ws/camera"
#define CAM_TARGET_FPS         15

// ===========================================================================
// MPU6050
// ===========================================================================
#define MPU6050_ADDR           0x68

// ===========================================================================
// Camera Pinout & Compile-Time Conflict Guard
// ===========================================================================
#if ENABLE_CAMERA
  #if defined(CAMERA_MODEL_FREENOVE_ESP32S3_CAM)
    #define CAM_PIN_PWDN  -1
    #define CAM_PIN_RESET -1
    #define CAM_PIN_XCLK  15
    #define CAM_PIN_SIOD   4
    #define CAM_PIN_SIOC   5
    #define CAM_PIN_D7    16
    #define CAM_PIN_D6    17
    #define CAM_PIN_D5    18
    #define CAM_PIN_D4    12
    #define CAM_PIN_D3    10
    #define CAM_PIN_D2     8
    #define CAM_PIN_D1     9
    #define CAM_PIN_D0    11
    #define CAM_PIN_VSYNC  6
    #define CAM_PIN_HREF   7
    #define CAM_PIN_PCLK  13
  #elif defined(CAMERA_MODEL_XIAO_ESP32S3)
    #define CAM_PIN_PWDN  -1
    #define CAM_PIN_RESET -1
    #define CAM_PIN_XCLK  10
    #define CAM_PIN_SIOD  40
    #define CAM_PIN_SIOC  39
    #define CAM_PIN_D7    48
    #define CAM_PIN_D6    11
    #define CAM_PIN_D5    12
    #define CAM_PIN_D4    14
    #define CAM_PIN_D3    16
    #define CAM_PIN_D2    18
    #define CAM_PIN_D1    17
    #define CAM_PIN_D0    15
    #define CAM_PIN_VSYNC 38
    #define CAM_PIN_HREF  47
    #define CAM_PIN_PCLK  13
  #elif defined(CAMERA_MODEL_AI_THINKER_ESP32S3_CAM)
    #define CAM_PIN_PWDN  -1
    #define CAM_PIN_RESET -1
    #define CAM_PIN_XCLK  10
    #define CAM_PIN_SIOD  21
    #define CAM_PIN_SIOC  14
    #define CAM_PIN_D7    11
    #define CAM_PIN_D6     9
    #define CAM_PIN_D5     8
    #define CAM_PIN_D4     6
    #define CAM_PIN_D3     5
    #define CAM_PIN_D2     4
    #define CAM_PIN_D1    17
    #define CAM_PIN_D0    18
    #define CAM_PIN_VSYNC 13
    #define CAM_PIN_HREF  12
    #define CAM_PIN_PCLK   7
  #else
    #error "Chua chon CAMERA_MODEL_* trong config_pins.h!"
  #endif

  #define PIN_COLLIDES_WITH_CAM(p) ( \
    (p) == CAM_PIN_XCLK || (p) == CAM_PIN_SIOD || (p) == CAM_PIN_SIOC || \
    (p) == CAM_PIN_D7   || (p) == CAM_PIN_D6   || (p) == CAM_PIN_D5   || \
    (p) == CAM_PIN_D4   || (p) == CAM_PIN_D3   || (p) == CAM_PIN_D2   || \
    (p) == CAM_PIN_D1   || (p) == CAM_PIN_D0   || (p) == CAM_PIN_VSYNC|| \
    (p) == CAM_PIN_HREF || (p) == CAM_PIN_PCLK )

  #if PIN_COLLIDES_WITH_CAM(PIN_I2C_SDA) || PIN_COLLIDES_WITH_CAM(PIN_I2C_SCL)
    #error "Xung dot chan GPIO: I2C (SDA/SCL) dang trung voi chan Camera!"
  #endif
  #if PIN_COLLIDES_WITH_CAM(KILL_PIN)
    #error "Xung dot chan GPIO: KILL_PIN dang trung voi chan Camera!"
  #endif
  #if PIN_COLLIDES_WITH_CAM(SHOULDER_RIGHT_GPIO)
    #error "Xung dot chan GPIO: SHOULDER_RIGHT_GPIO dang trung voi chan Camera!"
  #endif
  #if PIN_COLLIDES_WITH_CAM(NECK_GPIO)
    #error "Xung dot chan GPIO: NECK_GPIO dang trung voi chan Camera!"
  #endif
#endif

#endif  // CALIB17_CONFIG_PINS_H
