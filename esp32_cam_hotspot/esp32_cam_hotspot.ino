/*
 * ESP32-CAM Standalone Offline Hotspot & Dual-Server Camera Firmware
 * -----------------------------------------------------------------
 * Board: AI-Thinker ESP32-CAM (OV2640)
 *
 * Network Role:
 *   Hosts a standalone offline Wi-Fi Access Point ("RobotCar_AI")
 *   so the Main ESP32 (192.168.4.2) and PC (192.168.4.x) connect in 1 direct hop
 *   with zero router or internet required.
 *
 * HTTP Servers (Two separate httpd_handle_t instances so streaming never blocks /capture):
 *   Port 80:
 *     - GET /capture  -> Flushes stale buffered frame and returns a crisp fresh JPEG
 *     - GET /status   -> JSON camera & SoftAP status
 *     - GET /led?val= -> Optional onboard flash LED brightness (0-255, default OFF)
 *   Port 81:
 *     - GET /stream   -> Live multipart/x-mixed-replace MJPEG stream
 */

#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_timer.h"
#include "img_converters.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"
#include "esp_wifi.h"
#include <lwip/sockets.h>
#include <WiFi.h>

// ===================== Wi-Fi Hotspot Configuration =====================
const char *AP_SSID = "RobotCar_AI";
const char *AP_PASS = "12345678";
const IPAddress AP_IP(192, 168, 4, 1);
const IPAddress AP_GATEWAY(192, 168, 4, 1);
const IPAddress AP_SUBNET(255, 255, 255, 0);

// ===================== AI-Thinker ESP32-CAM Pinout =====================
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

#define FLASH_LED_PIN      4

static httpd_handle_t control_httpd = NULL;
static httpd_handle_t stream_httpd  = NULL;
static bool           g_has_psram   = false;
static framesize_t    g_frame_size  = FRAMESIZE_SVGA;
static int            g_jpeg_qual   = 16;
static bool           g_hmirror     = false;
static bool           g_vflip       = false;
static bool           g_dcw         = true;

static const char *framesizeToName(framesize_t fs) {
  switch (fs) {
    case FRAMESIZE_QQVGA: return "qqvga";
    case FRAMESIZE_QVGA:  return "qvga";
    case FRAMESIZE_CIF:   return "cif";
    case FRAMESIZE_HVGA:  return "hvga";
    case FRAMESIZE_VGA:   return "vga";
    case FRAMESIZE_SVGA:  return "svga";
    case FRAMESIZE_XGA:   return "xga";
    case FRAMESIZE_HD:    return "hd";
    case FRAMESIZE_SXGA:  return "sxga";
    case FRAMESIZE_UXGA:  return "uxga";
    default:              return "custom";
  }
}

static bool nameToFramesize(const char *name, framesize_t &out_fs) {
  if (!name || !name[0]) return false;
  if (strcmp(name, "qqvga") == 0) { out_fs = FRAMESIZE_QQVGA; return true; }
  if (strcmp(name, "qvga")  == 0) { out_fs = FRAMESIZE_QVGA;  return true; }
  if (strcmp(name, "cif")   == 0) { out_fs = FRAMESIZE_CIF;   return true; }
  if (strcmp(name, "hvga")  == 0) { out_fs = FRAMESIZE_HVGA;  return true; }
  if (strcmp(name, "vga")   == 0) { out_fs = FRAMESIZE_VGA;   return true; }
  if (strcmp(name, "svga")  == 0) { out_fs = FRAMESIZE_SVGA;  return true; }
  if (strcmp(name, "xga")   == 0) { out_fs = FRAMESIZE_XGA;   return true; }
  if (strcmp(name, "hd")    == 0) { out_fs = FRAMESIZE_HD;    return true; }
  if (strcmp(name, "sxga")  == 0) { out_fs = FRAMESIZE_SXGA;  return true; }
  if (strcmp(name, "uxga")  == 0) { out_fs = FRAMESIZE_UXGA;  return true; }
  return false;
}

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *_STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *_STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char *_STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\nX-Timestamp: %ld.%06ld\r\n\r\n";

static void setFlashLed(int value) {
  int clamped = constrain(value, 0, 255);
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(FLASH_LED_PIN, clamped);
#else
  ledcWrite(7, clamped);
#endif
}

// Port 80: Single crisp JPEG capture (flushes 1 buffered frame so post-stop frame is fresh)
static esp_err_t capture_handler(httpd_req_t *req) {
  camera_fb_t *stale = esp_camera_fb_get();
  if (stale) {
    esp_camera_fb_return(stale);
  }

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate");

  esp_err_t res = ESP_OK;
  if (fb->format == PIXFORMAT_JPEG) {
    res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  } else {
    uint8_t *jpg_buf = NULL;
    size_t jpg_len = 0;
    if (frame2jpg(fb, 85, &jpg_buf, &jpg_len)) {
      res = httpd_resp_send(req, (const char *)jpg_buf, jpg_len);
      free(jpg_buf);
    } else {
      httpd_resp_send_500(req);
      res = ESP_FAIL;
    }
  }

  esp_camera_fb_return(fb);
  return res;
}

// Port 80: Health/Status endpoint
static esp_err_t status_handler(httpd_req_t *req) {
  char json[288];
  snprintf(
      json,
      sizeof(json),
      "{\"ok\":true,\"ssid\":\"%s\",\"ip\":\"%s\",\"clients\":%d,\"psram\":%s,"
      "\"framesize\":\"%s\",\"quality\":%d,\"hmirror\":%s,\"vflip\":%s,\"dcw\":%s}",
      AP_SSID,
      WiFi.softAPIP().toString().c_str(),
      WiFi.softAPgetStationNum(),
      g_has_psram ? "true" : "false",
      framesizeToName(g_frame_size),
      g_jpeg_qual,
      g_hmirror ? "true" : "false",
      g_vflip ? "true" : "false",
      g_dcw ? "true" : "false");
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, json, strlen(json));
}

// Port 80: Live sensor tuning (/control?framesize=svga&quality=16&hmirror=0&vflip=0&dcw=1)
static esp_err_t control_handler(httpd_req_t *req) {
  sensor_t *s = esp_camera_sensor_get();
  if (!s) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  char query[160];
  char val[24];
  bool ok = true;

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
    if (httpd_query_key_value(query, "framesize", val, sizeof(val)) == ESP_OK) {
      framesize_t fs = g_frame_size;
      if (nameToFramesize(val, fs)) {
        if (!g_has_psram && fs > FRAMESIZE_HVGA) {
          fs = FRAMESIZE_HVGA;
        }
        if (s->set_framesize && s->set_framesize(s, fs) == 0) {
          g_frame_size = fs;
        } else {
          ok = false;
        }
      } else {
        ok = false;
      }
    }
    if (httpd_query_key_value(query, "quality", val, sizeof(val)) == ESP_OK) {
      int q = constrain(atoi(val), 10, 40);
      if (s->set_quality && s->set_quality(s, q) == 0) {
        g_jpeg_qual = q;
      }
    }
    if (httpd_query_key_value(query, "hmirror", val, sizeof(val)) == ESP_OK) {
      int hm = atoi(val) ? 1 : 0;
      if (s->set_hmirror && s->set_hmirror(s, hm) == 0) {
        g_hmirror = (hm != 0);
      }
    }
    if (httpd_query_key_value(query, "vflip", val, sizeof(val)) == ESP_OK) {
      int vf = atoi(val) ? 1 : 0;
      if (s->set_vflip && s->set_vflip(s, vf) == 0) {
        g_vflip = (vf != 0);
      }
    }
    if (httpd_query_key_value(query, "dcw", val, sizeof(val)) == ESP_OK) {
      int d = atoi(val) ? 1 : 0;
      if (s->set_dcw && s->set_dcw(s, d) == 0) {
        g_dcw = (d != 0);
      }
    }
  }

  char resp[224];
  snprintf(
      resp,
      sizeof(resp),
      "{\"ok\":%s,\"framesize\":\"%s\",\"quality\":%d,\"hmirror\":%s,\"vflip\":%s,\"dcw\":%s}",
      ok ? "true" : "false",
      framesizeToName(g_frame_size),
      g_jpeg_qual,
      g_hmirror ? "true" : "false",
      g_vflip ? "true" : "false",
      g_dcw ? "true" : "false");
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, resp, strlen(resp));
}

// Port 80: Optional flash LED brightness control (/led?val=0..255)
static esp_err_t led_handler(httpd_req_t *req) {
  char query[32];
  char val_str[8];
  int val = 0;
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
    if (httpd_query_key_value(query, "val", val_str, sizeof(val_str)) == ESP_OK) {
      val = atoi(val_str);
    }
  }
  setFlashLed(val);
  char resp[48];
  snprintf(resp, sizeof(resp), "{\"led\":%d}", constrain(val, 0, 255));
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, resp, strlen(resp));
}

// Port 81: Dedicated low-latency MJPEG live stream server
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  struct timeval _timestamp;
  esp_err_t res = ESP_OK;
  size_t _jpg_buf_len = 0;
  uint8_t *_jpg_buf = NULL;
  char hdr_buf[192];

  // Disable Nagle's algorithm so every JPEG frame ships immediately
  int sockfd = httpd_req_to_sockfd(req);
  if (sockfd >= 0) {
    int nodelay = 1;
    setsockopt(sockfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
  }

  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK) {
    return res;
  }
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "X-Framerate", "30");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      res = ESP_FAIL;
    } else {
      _timestamp.tv_sec = fb->timestamp.tv_sec;
      _timestamp.tv_usec = fb->timestamp.tv_usec;
      if (fb->format != PIXFORMAT_JPEG) {
        bool jpeg_converted = frame2jpg(fb, 75, &_jpg_buf, &_jpg_buf_len);
        esp_camera_fb_return(fb);
        fb = NULL;
        if (!jpeg_converted) {
          res = ESP_FAIL;
        }
      } else {
        _jpg_buf_len = fb->len;
        _jpg_buf = fb->buf;
      }
    }

    // Send boundary + part header together (2 TCP writes/frame instead of 3)
    if (res == ESP_OK) {
      int hlen = snprintf(
          hdr_buf,
          sizeof(hdr_buf),
          "%s" "Content-Type: image/jpeg\r\nContent-Length: %u\r\nX-Timestamp: %ld.%06ld\r\n\r\n",
          _STREAM_BOUNDARY,
          (unsigned int)_jpg_buf_len,
          (long)_timestamp.tv_sec,
          (long)_timestamp.tv_usec);
      if (hlen > 0 && hlen < (int)sizeof(hdr_buf)) {
        res = httpd_resp_send_chunk(req, hdr_buf, (size_t)hlen);
      } else {
        res = ESP_FAIL;
      }
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)_jpg_buf, _jpg_buf_len);
    }

    if (fb) {
      esp_camera_fb_return(fb);
      fb = NULL;
      _jpg_buf = NULL;
    } else if (_jpg_buf) {
      free(_jpg_buf);
      _jpg_buf = NULL;
    }

    if (res != ESP_OK) {
      break;
    }
  }

  return res;
}

static void startCameraServers() {
  // 1) Control & Capture server on port 80
  httpd_config_t config80 = HTTPD_DEFAULT_CONFIG();
  config80.server_port       = 80;
  config80.ctrl_port         = 32768;
  config80.lru_purge_enable  = true;
  config80.send_wait_timeout = 2;
  config80.recv_wait_timeout = 2;

  httpd_uri_t capture_uri = { .uri = "/capture", .method = HTTP_GET, .handler = capture_handler, .user_ctx = NULL };
  httpd_uri_t status_uri  = { .uri = "/status",  .method = HTTP_GET, .handler = status_handler,  .user_ctx = NULL };
  httpd_uri_t control_uri = { .uri = "/control", .method = HTTP_GET, .handler = control_handler, .user_ctx = NULL };
  httpd_uri_t led_uri     = { .uri = "/led",     .method = HTTP_GET, .handler = led_handler,     .user_ctx = NULL };

  if (httpd_start(&control_httpd, &config80) == ESP_OK) {
    httpd_register_uri_handler(control_httpd, &capture_uri);
    httpd_register_uri_handler(control_httpd, &status_uri);
    httpd_register_uri_handler(control_httpd, &control_uri);
    httpd_register_uri_handler(control_httpd, &led_uri);
  }

  // 2) Live MJPEG stream server on port 81
  httpd_config_t config81 = HTTPD_DEFAULT_CONFIG();
  config81.server_port       = 81;
  config81.ctrl_port         = 32769;
  config81.lru_purge_enable  = true;
  config81.send_wait_timeout = 2;
  config81.recv_wait_timeout = 2;

  httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL };

  if (httpd_start(&stream_httpd, &config81) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
  }
}

void setup() {
  // Extra safeguard against brownout resets during Wi-Fi TX bursts
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  Serial.begin(115200);
  Serial.println();
  Serial.println("Starting ESP32-CAM RobotCar_AI Hotspot...");

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttachChannel(FLASH_LED_PIN, 5000, 8, 7);
#else
  ledcSetup(7, 5000, 8);
  ledcAttachPin(FLASH_LED_PIN, 7);
#endif
  setFlashLed(0);

  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  g_has_psram = psramFound();
  if (g_has_psram) {
    g_frame_size        = FRAMESIZE_SVGA; // 800x600 native 4:3 full-sensor FOV (no VGA crop)
    g_jpeg_qual         = 16;             // Smaller JPEGs = lower Wi-Fi latency
    config.frame_size   = g_frame_size;
    config.jpeg_quality = g_jpeg_qual;
    config.fb_count     = 2;
    config.grab_mode    = CAMERA_GRAB_LATEST;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
  } else {
    g_frame_size        = FRAMESIZE_CIF;  // 400x296 native full-sensor fallback
    g_jpeg_qual         = 16;
    config.frame_size   = g_frame_size;
    config.jpeg_quality = g_jpeg_qual;
    config.fb_count     = 1;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
    config.fb_location  = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err == ESP_ERR_NOT_SUPPORTED) {
    Serial.println("Sensor does not support hardware JPEG; retrying with RGB565 + software JPEG...");
    esp_camera_deinit();
    config.pixel_format = PIXFORMAT_RGB565;
    g_frame_size        = g_has_psram ? FRAMESIZE_QVGA : FRAMESIZE_QQVGA;
    config.frame_size   = g_frame_size;
    config.fb_count     = g_has_psram ? 2 : 1;
    config.grab_mode    = g_has_psram ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;
    config.fb_location  = g_has_psram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
    err = esp_camera_init(&config);
  }
  if (err == ESP_ERR_NOT_SUPPORTED) {
    Serial.println("Sensor does not support RGB565; retrying with GRAYSCALE + software JPEG...");
    esp_camera_deinit();
    config.pixel_format = PIXFORMAT_GRAYSCALE;
    g_frame_size        = g_has_psram ? FRAMESIZE_QVGA : FRAMESIZE_QQVGA;
    config.frame_size   = g_frame_size;
    config.fb_count     = g_has_psram ? 2 : 1;
    config.grab_mode    = g_has_psram ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;
    config.fb_location  = g_has_psram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
    err = esp_camera_init(&config);
  }
  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x\n", err);
    delay(3000);
    ESP.restart();
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    Serial.printf("Camera initialized (PID=0x%04x, format=%d)\n", s->id.PID, (int)config.pixel_format);
    if (s->set_brightness) s->set_brightness(s, 0);
    if (s->set_contrast)   s->set_contrast(s, 1);
    if (s->set_saturation) s->set_saturation(s, 0);
    if (s->set_whitebal)   s->set_whitebal(s, 1);
    if (s->set_awb_gain)   s->set_awb_gain(s, 1);
    if (s->set_dcw)        s->set_dcw(s, 1);
    if (s->set_lenc)       s->set_lenc(s, 1);
  }

  WiFi.mode(WIFI_AP);
  WiFi.softAPConfig(AP_IP, AP_GATEWAY, AP_SUBNET);
  WiFi.softAP(AP_SSID, AP_PASS, 6, 0, 4); // Channel 6, visible, max 4 clients
  WiFi.setSleep(false);
  esp_wifi_set_ps(WIFI_PS_NONE);

  startCameraServers();

  Serial.print("Hotspot SSID: ");
  Serial.println(AP_SSID);
  Serial.print("Stream URL:   http://");
  Serial.print(WiFi.softAPIP());
  Serial.println(":81/stream");
  Serial.print("Capture URL:  http://");
  Serial.print(WiFi.softAPIP());
  Serial.println("/capture");
}

void loop() {
  // HTTP servers run asynchronously in FreeRTOS tasks
  delay(1000);
}
