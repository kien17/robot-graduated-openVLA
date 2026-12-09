#include "CameraStream.h"

#if ENABLE_CAMERA
#include <WiFi.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include <WebSocketsClient.h>

static WebSocketsClient g_ws_cam;
static CameraStream* g_cam_instance = nullptr;
static volatile bool g_ws_cam_connected = false;
static httpd_handle_t g_stream_httpd = nullptr;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char* kStreamContentType = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* kStreamBoundary    = "\r\n--" PART_BOUNDARY "\r\n";
static const char* kStreamPart        = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t mjpegStreamHandler(httpd_req_t* req) {
  if (!g_cam_instance || !g_cam_instance->isOk()) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  esp_err_t res = httpd_resp_set_type(req, kStreamContentType);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  char part_buf[64];
  SemaphoreHandle_t mtx = g_cam_instance->mutex();

  while (true) {
    camera_fb_t* fb = nullptr;
    if (!mtx || xSemaphoreTake(mtx, pdMS_TO_TICKS(100)) == pdTRUE) {
      fb = esp_camera_fb_get();
      if (!fb) {
        vTaskDelay(pdMS_TO_TICKS(50));
        fb = esp_camera_fb_get();
      }
      if (fb) {
        size_t hlen = snprintf(part_buf, sizeof(part_buf), kStreamPart, fb->len);
        res = httpd_resp_send_chunk(req, kStreamBoundary, strlen(kStreamBoundary));
        if (res == ESP_OK) res = httpd_resp_send_chunk(req, part_buf, hlen);
        if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
        esp_camera_fb_return(fb);
      } else {
        Serial.println("[camera] mjpegStreamHandler: esp_camera_fb_get() NULL");
        res = ESP_FAIL;
      }
      if (mtx) xSemaphoreGive(mtx);
    } else {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    if (res != ESP_OK) break;
    vTaskDelay(pdMS_TO_TICKS(20));
  }
  return res;
}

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

CameraStream::CameraStream() : cam_ok_(false), ws_connected_(false), cam_mutex_(nullptr) {
  g_cam_instance = this;
}

bool CameraStream::begin() {
  if (!cam_mutex_) cam_mutex_ = xSemaphoreCreateMutex();
  bool has_psram = psramFound();
  Serial.printf("[camera] PSRAM: %s\n", has_psram ? "OK" : "NOT detected");

  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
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
  config.xclk_freq_hz = 10000000;        // 10 MHz on dinh cho OV3660
  config.pixel_format = PIXFORMAT_JPEG;

  if (has_psram) {
    config.frame_size   = FRAMESIZE_QVGA;  // 320x240
    config.jpeg_quality = 12;
    config.fb_count     = 2;
    config.grab_mode    = CAMERA_GRAB_LATEST;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
  } else {
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 15;
    config.fb_count     = 1;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
    config.fb_location  = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    delay(300);
    err = esp_camera_init(&config);
  }
  if (err != ESP_OK) {
    Serial.printf("[camera] Khoi tao camera that bai (0x%x) - bo qua\n", err);
    cam_ok_ = false;
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    Serial.printf("[camera] Sensor PID: 0x%x\n", s->id.PID);
    if (s->id.PID == OV3660_PID) {
      s->set_vflip(s, 0);
      s->set_hmirror(s, 1);
      s->set_brightness(s, 1);
      s->set_saturation(s, -2);
    }
  }

  cam_ok_ = true;
  Serial.println("[camera] Camera OK (QVGA JPEG @ 10MHz).");

  // Warm-up test 1 frame ngay luc khoi dong
  camera_fb_t* test_fb = esp_camera_fb_get();
  if (test_fb) {
    Serial.printf("[camera] Boot test frame OK: %u bytes\n", (unsigned)test_fb->len);
    esp_camera_fb_return(test_fb);
  } else {
    Serial.println("[camera] CANH BAO: Boot test frame NULL (kiem tra nguon 3.3V / OPI PSRAM / XCLK)");
  }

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

void CameraStream::startStreamServer(uint16_t port) {
  if (!cam_ok_ || g_stream_httpd != nullptr) return;
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = port;
  cfg.ctrl_port   = 32769;
  httpd_uri_t stream_uri = {
    .uri      = "/stream",
    .method   = HTTP_GET,
    .handler  = mjpegStreamHandler,
    .user_ctx = nullptr
  };
  if (httpd_start(&g_stream_httpd, &cfg) == ESP_OK) {
    httpd_register_uri_handler(g_stream_httpd, &stream_uri);
    Serial.printf("[camera] MJPEG live stream: http://%s:%u/stream\n",
                  WiFi.softAPIP().toString().c_str(), port);
  }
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
    if (!cam_mutex_ || xSemaphoreTake(cam_mutex_, pdMS_TO_TICKS(50)) == pdTRUE) {
      camera_fb_t* fb = esp_camera_fb_get();
      if (fb) {
        g_ws_cam.sendBIN(fb->buf, fb->len);
        esp_camera_fb_return(fb);
      }
      if (cam_mutex_) xSemaphoreGive(cam_mutex_);
    }
  }
}

void CameraStream::sendSnapshot(WebServer& server) {
  if (!cam_ok_) {
    server.send(503, "text/plain", "Camera chua khoi tao hoac khong thay");
    return;
  }
  if (cam_mutex_ && xSemaphoreTake(cam_mutex_, pdMS_TO_TICKS(200)) != pdTRUE) {
    server.send(503, "text/plain", "Camera dang ban");
    return;
  }
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    vTaskDelay(pdMS_TO_TICKS(30));
    fb = esp_camera_fb_get();
  }
  if (!fb) {
    if (cam_mutex_) xSemaphoreGive(cam_mutex_);
    server.send(500, "text/plain", "Khong chup duoc frame");
    return;
  }
  server.sendHeader("Content-Type", "image/jpeg");
  server.sendHeader("Content-Disposition", "inline; filename=capture.jpg");
  server.send_P(200, "image/jpeg", (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  if (cam_mutex_) xSemaphoreGive(cam_mutex_);
}

#else

CameraStream::CameraStream() : cam_ok_(false), ws_connected_(false), cam_mutex_(nullptr) {}
bool CameraStream::begin() { return false; }
void CameraStream::startTask() {}
void CameraStream::startStreamServer(uint16_t port) {}
void CameraStream::loopTick() {}
void CameraStream::taskEntry(void* pv) { vTaskDelete(nullptr); }
void CameraStream::sendSnapshot(WebServer& server) {
  server.send(503, "text/plain", "Camera module da tat (ENABLE_CAMERA=0)");
}

#endif
