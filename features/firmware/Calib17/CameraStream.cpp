#include "CameraStream.h"

#if ENABLE_CAMERA
#include <WiFi.h>
#include "esp_camera.h"
#include <WebSocketsClient.h>

static WebSocketsClient g_ws_cam;
static CameraStream* g_cam_instance = nullptr;
static volatile bool g_ws_cam_connected = false;

static void onWsCamEvent(WStype_t type, uint8_t* payload, size_t length) {
  switch (type) {
    case WStype_DISCONNECTED:
      g_ws_cam_connected = false;
      break;
    case WStype_CONNECTED:
      Serial.printf("[cam-ws] Ket noi thanh cong ws://%s:%d%s\n",
                    HUB_HOST, HUB_PORT, HUB_CAM_PATH);
      g_ws_cam_connected = true;
      break;
    default:
      break;
  }
}

CameraStream::CameraStream() : cam_ok_(false), ws_connected_(false) {
  g_cam_instance = this;
}

bool CameraStream::begin() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_2;
  config.ledc_timer   = LEDC_TIMER_1;
  config.pin_d0       = CAM_PIN_D0;
  config.pin_d1       = CAM_PIN_D1;
  config.pin_d2       = CAM_PIN_D2;
  config.pin_d3       = CAM_PIN_D3;
  config.pin_d4       = CAM_PIN_D4;
  config.pin_d5       = CAM_PIN_D5;
  config.pin_d6       = CAM_PIN_D6;
  config.pin_d7       = CAM_PIN_D7;
  config.pin_xclk     = CAM_PIN_XCLK;
  config.pin_pclk     = CAM_PIN_PCLK;
  config.pin_vsync    = CAM_PIN_VSYNC;
  config.pin_href     = CAM_PIN_HREF;
  config.pin_sccb_sda = CAM_PIN_SIOD;
  config.pin_sccb_scl = CAM_PIN_SIOC;
  config.pin_pwdn     = CAM_PIN_PWDN;
  config.pin_reset    = CAM_PIN_RESET;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    config.frame_size   = FRAMESIZE_QVGA;  // 320x240
    config.jpeg_quality = 12;
    config.fb_count     = 2;
    config.grab_mode    = CAMERA_GRAB_LATEST;
  } else {
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 15;
    config.fb_count     = 1;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[camera] Khoi tao camera that bai (0x%x) - bo qua\n", err);
    cam_ok_ = false;
    return false;
  }

  cam_ok_ = true;
  Serial.println("[camera] Camera OK (QVGA JPEG).");

  if (strlen(STA_SSID) > 0 && strlen(HUB_HOST) > 0) {
    g_ws_cam.begin(HUB_HOST, HUB_PORT, HUB_CAM_PATH);
    g_ws_cam.onEvent(onWsCamEvent);
    g_ws_cam.setReconnectInterval(2000);
    g_ws_cam.enableHeartbeat(15000, 3000, 2);
  }
  return true;
}

void CameraStream::startTask() {
  if (!cam_ok_) return;
  xTaskCreatePinnedToCore(taskEntry, "taskCam", 4096, this, 2, nullptr, 0);
  Serial.println("[camera] Task stream camera chay tren Core 0");
}

void CameraStream::taskEntry(void* pv) {
  CameraStream* self = static_cast<CameraStream*>(pv);
  const TickType_t interval = pdMS_TO_TICKS(1000 / CAM_TARGET_FPS);
  TickType_t last_wake = xTaskGetTickCount();

  for (;;) {
    self->loopTick();
    vTaskDelayUntil(&last_wake, interval);
  }
}

void CameraStream::loopTick() {
  ws_connected_ = g_ws_cam_connected;

  if (strlen(STA_SSID) == 0 || WiFi.status() != WL_CONNECTED) {
    return;
  }

  g_ws_cam.loop();
  ws_connected_ = g_ws_cam_connected;

  if (cam_ok_ && g_ws_cam_connected) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) {
      g_ws_cam.sendBIN(fb->buf, fb->len);
      esp_camera_fb_return(fb);
    }
  }
}

void CameraStream::sendSnapshot(WebServer& server) {
  if (!cam_ok_) {
    server.send(503, "text/plain", "Camera chua khoi tao hoac khong thay");
    return;
  }
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    server.send(500, "text/plain", "Khong chup duoc frame");
    return;
  }
  server.sendHeader("Content-Type", "image/jpeg");
  server.sendHeader("Content-Disposition", "inline; filename=capture.jpg");
  server.send_P(200, "image/jpeg", (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

#else

CameraStream::CameraStream() : cam_ok_(false), ws_connected_(false) {}
bool CameraStream::begin() { return false; }
void CameraStream::startTask() {}
void CameraStream::loopTick() {}
void CameraStream::taskEntry(void* pv) { vTaskDelete(nullptr); }
void CameraStream::sendSnapshot(WebServer& server) {
  server.send(503, "text/plain", "Camera module da tat (ENABLE_CAMERA=0)");
}

#endif
