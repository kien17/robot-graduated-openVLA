#ifndef CALIB17_CONFIG_PINS_H
#define CALIB17_CONFIG_PINS_H

/*
 * Calib17 — Pin map (ESP32-S3 WROOM modul tran).
 * Dong bo voi Wiring 17DOF:
 *   - I2C:  SDA GPIO1, SCL GPIO2
 *   - PCA9685 #1: 0x40 (16 ken h, ch 0-15)
 *   - Co MG90: LEDC truc tiep tu ESP32 (GPIO18)
 *   - Kill switch GPIO4 (active-low)
 *   - MPU6050 tren cung bus I2C (0x68)
 */

// ---- I2C ----
#define PIN_I2C_SDA  1
#define PIN_I2C_SCL  2
#define I2C_CLOCK    100000

// ---- PCA9685 #1 (16 MG995) ----
#define PCA9685_ADDR      0x40
#define PCA9685_OSC       27000000
#define SERVO_FREQ        50          // Hz

// Pham vi xung mac dinh (dung cac hamg cua code test: map(0..180 -> 150..600))
#define PWM_DEFAULT_MIN   150
#define PWM_DEFAULT_MAX   600
#define PWM_DEFAULT_HOME  375         // tuong ung 90 do
#define PWM_HARD_LO       80          // clamp an toan tuyet doi
#define PWM_HARD_HI       720

// ---- Gioi han an toan THEO KHOP (clamp moi lenh vao bien cua tung kenh) ----
// Mac dinh moi kenh bang PWM_HARD_LO/HI.
#define PWM_SAFE_DEFAULT_MIN   80
#define PWM_SAFE_DEFAULT_MAX   720
// Kenh 9 (vai phai): bien hep de tranh vang ra ngoai co cau - DIEU CHINH O DAY.
#define PWM_SAFE_CH9_MIN       200
#define PWM_SAFE_CH9_MAX       520

// ---- Co MG90 (LEDC truc tiep) ----
#define NECK_GPIO            18          // chan 18 (da xac nhan lai)
#define NECK_LEDC_CHANNEL    0
#define NECK_LEDC_RES        16         // bit
#define NECK_LEDC_FREQ       50         // Hz

// ---- Vai phai (kenh 9) da noi TRUC TIEP vao GPIO9 (bypass PCA ch9 hong) ----
#define SHOULDER_RIGHT_CH        9
#define SHOULDER_RIGHT_GPIO      9        // chan 9 (da xac nhan lai)
#define SHOULDER_RIGHT_LEDC_CH   1

// ---- An toan ----
#define KILL_PIN           4           // nha khi nhap (noi GND = KILL)

// ---- WiFi SoftAP ----
#define AP_SSID            "OttoAI-Calib"
#define AP_PASS            "otto1234"
#define AP_CHANNEL         1

// ---- MPU6050 ----
#define MPU6050_ADDR       0x68

#endif  // CALIB17_CONFIG_PINS_H