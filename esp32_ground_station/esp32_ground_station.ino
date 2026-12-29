/*
 * ESP32 PC Ground Station (USB Serial <-> ESP-NOW Bridge)
 * -------------------------------------------------------
 * Board: Any standard ESP32 DevKit V1 / WROOM / S3 / C3 connected to PC via USB.
 * Zero third-party libraries required (uses built-in WiFi.h & esp_now.h).
 * Compatible with ESP32 Arduino Core v2.x, v3.0-3.2, and v3.3+.
 *
 * Purpose:
 *   - Bridges the PC AI Dashboard (USB Serial @ 115200 baud, JSON lines)
 *     to the Main ESP32 Car Controller over dedicated ESP-NOW (Channel 1).
 *   - Completely separates telemetry/ultrasonic/control traffic from the
 *     ESP32-CAM Wi-Fi hotspot (Channel 11), so the camera video stream has
 *     100% dedicated Wi-Fi bandwidth and never cuts off!
 *   - Zero-config auto-pairing: automatically discovers the Car Controller MAC
 *     on Channel 1 and upgrades from broadcast to hardware-ACK unicast.
 *
 * USB Serial Protocol (115200 baud, newline-terminated):
 *   PC -> Ground Station:
 *     PING       -> replies immediately with {"event":"GS_READY",...}
 *     CMD:START  -> sends ESP-NOW START command to car
 *     CMD:STOP   -> sends ESP-NOW STOP command to car
 *     ACK:<seq>  -> sends ESP-NOW obstacle ACK:<seq> to car
 *   Ground Station -> PC:
 *     {"event":"GS_READY","mac":"...","channel":1,"proto":"ESPNOW"}
 *     {"event":"TELEMETRY","state":"...","distance_cm":...,"servo_deg":...,"rssi":...,"link":"ESPNOW"}
 *     {"event":"OBSTACLE","distance_cm":...,"seq":...,"rssi":...,"link":"ESPNOW"}
 *     {"event":"GS_STATUS","car_linked":true,"rssi":...,"rx_count":...,"tx_ok":...,"tx_fail":...}
 */

#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_idf_version.h>
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include <string.h>
#include <stdlib.h>

// ===================== ESP-NOW Shared Protocol =====================
static const uint32_t RCAR_MAGIC     = 0x52434152UL; // "RCAR"
static const uint8_t  RCAR_PROTO_VER = 1;
static const uint8_t  ESPNOW_CHANNEL = 1;            // Isolated from ESP32-CAM AP Channel 11

#ifndef LED_BUILTIN
static const int STATUS_LED_PIN = 2; // Standard ESP32 DevKit blue onboard LED
#else
static const int STATUS_LED_PIN = LED_BUILTIN;
#endif

enum RcarMsgType : uint8_t {
  MSG_TELEMETRY    = 1,
  MSG_OBSTACLE     = 2,
  MSG_CMD_START    = 3,
  MSG_CMD_STOP     = 4,
  MSG_OBSTACLE_ACK = 5,
  MSG_GS_PING      = 6,
  MSG_CAR_HELLO    = 7,
};

typedef struct __attribute__((packed)) {
  uint32_t magic;
  uint8_t  version;
  uint8_t  msgType;
  uint8_t  carRunning;
  uint8_t  servoDeg;
  uint32_t seq;
  float    distanceCm;
  char     state[24];
} RcarPacket;

struct RxQueueItem {
  uint8_t    mac[6];
  int8_t     rssi;
  RcarPacket pkt;
};

static const uint8_t BROADCAST_MAC[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

static QueueHandle_t    g_rxQueue          = NULL;
static bool             g_carPeerKnown     = false;
static uint8_t          g_carMac[6]        = {0};
static int8_t           g_lastRssi         = 0;
static unsigned long    g_lastCarRxMs      = 0;
static unsigned long    g_lastPingMs       = 0;
static unsigned long    g_lastStatusMs     = 0;
static uint32_t         g_rxCount          = 0;
static volatile uint32_t g_txOkCount       = 0;
static volatile uint32_t g_txFailCount     = 0;
static volatile uint32_t g_consecTxFail    = 0;
static uint32_t         g_cmdSeq           = 0;
static char             g_serialBuf[128];
static size_t           g_serialLen        = 0;

static void macToStr(const uint8_t *mac, char *out, size_t outSize) {
  snprintf(out, outSize, "%02X:%02X:%02X:%02X:%02X:%02X",
           mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
}

static bool addOrUpdatePeer(const uint8_t *mac) {
  if (esp_now_is_peer_exist(mac)) {
    return true;
  }
  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, mac, 6);
  peer.channel = ESPNOW_CHANNEL;
  peer.ifidx   = WIFI_IF_STA;
  peer.encrypt = false;
  return (esp_now_add_peer(&peer) == ESP_OK);
}

static void learnCarPeer(const uint8_t *mac) {
  if (memcmp(mac, BROADCAST_MAC, 6) == 0) return;
  bool changed = (!g_carPeerKnown || memcmp(g_carMac, mac, 6) != 0);
  if (changed) {
    if (g_carPeerKnown && esp_now_is_peer_exist(g_carMac)) {
      esp_now_del_peer(g_carMac);
    }
    memcpy(g_carMac, mac, 6);
    if (addOrUpdatePeer(g_carMac)) {
      g_carPeerKnown = true;
      g_consecTxFail = 0;
    }
  } else {
    g_consecTxFail = 0;
  }
}

static bool sendPacketToCar(const RcarPacket &pkt, bool alsoBroadcastIfUnpaired = true) {
  if (g_carPeerKnown && g_consecTxFail >= 6) {
    // Peer stopped ACKing (e.g. board swapped or out of range); fall back to broadcast
    g_carPeerKnown = false;
  }

  esp_err_t res = ESP_FAIL;
  if (g_carPeerKnown) {
    res = esp_now_send(g_carMac, (const uint8_t *)&pkt, sizeof(pkt));
    if (res == ESP_OK) return true;
  }
  if (alsoBroadcastIfUnpaired || !g_carPeerKnown) {
    res = esp_now_send(BROADCAST_MAC, (const uint8_t *)&pkt, sizeof(pkt));
  }
  return (res == ESP_OK);
}

// ===================== ESP-NOW Callbacks (Core v2, v3.0-3.2, v3.3+) =====================
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
static void onEspNowRecv(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
  if (!info || !data || len != (int)sizeof(RcarPacket) || !g_rxQueue) return;
  RcarPacket pkt;
  memcpy(&pkt, data, sizeof(pkt));
  if (pkt.magic != RCAR_MAGIC || pkt.version != RCAR_PROTO_VER) return;

  RxQueueItem item = {};
  memcpy(item.mac, info->src_addr, 6);
  item.rssi = (info->rx_ctrl != NULL) ? (int8_t)info->rx_ctrl->rssi : 0;
  item.pkt  = pkt;
  xQueueSend(g_rxQueue, &item, 0);
}
#else
static void onEspNowRecv(const uint8_t *mac, const uint8_t *data, int len) {
  if (!mac || !data || len != (int)sizeof(RcarPacket) || !g_rxQueue) return;
  RcarPacket pkt;
  memcpy(&pkt, data, sizeof(pkt));
  if (pkt.magic != RCAR_MAGIC || pkt.version != RCAR_PROTO_VER) return;

  RxQueueItem item = {};
  memcpy(item.mac, mac, 6);
  item.rssi = 0;
  item.pkt  = pkt;
  xQueueSend(g_rxQueue, &item, 0);
}
#endif

#if defined(ESP_IDF_VERSION) && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 5, 0)
static void onEspNowSend(const wifi_tx_info_t *tx_info, esp_now_send_status_t status) {
  (void)tx_info;
  if (status == ESP_NOW_SEND_SUCCESS) {
    g_txOkCount++;
    g_consecTxFail = 0;
  } else {
    g_txFailCount++;
    g_consecTxFail++;
  }
}
#else
static void onEspNowSend(const uint8_t *mac_addr, esp_now_send_status_t status) {
  (void)mac_addr;
  if (status == ESP_NOW_SEND_SUCCESS) {
    g_txOkCount++;
    g_consecTxFail = 0;
  } else {
    g_txFailCount++;
    g_consecTxFail++;
  }
}
#endif

// ===================== USB Serial JSON Emitters =====================
static void emitGsReady() {
  uint8_t selfMac[6] = {0};
  esp_wifi_get_mac(WIFI_IF_STA, selfMac);
  char macStr[20];
  macToStr(selfMac, macStr, sizeof(macStr));
  Serial.printf("{\"event\":\"GS_READY\",\"mac\":\"%s\",\"channel\":%u,\"proto\":\"ESPNOW\"}\n",
                macStr, (unsigned int)ESPNOW_CHANNEL);
}

static void emitGsStatus() {
  unsigned long now = millis();
  bool linked = (g_lastCarRxMs > 0 && (now - g_lastCarRxMs) < 3500UL);
  unsigned long ageMs = (g_lastCarRxMs > 0) ? (now - g_lastCarRxMs) : 99999UL;
  char carMacStr[20] = "NONE";
  if (g_carPeerKnown) {
    macToStr(g_carMac, carMacStr, sizeof(carMacStr));
  }
  Serial.printf(
      "{\"event\":\"GS_STATUS\",\"car_linked\":%s,\"rssi\":%d,\"age_ms\":%lu,"
      "\"rx_count\":%lu,\"tx_ok\":%lu,\"tx_fail\":%lu,\"car_mac\":\"%s\",\"channel\":%u}\n",
      linked ? "true" : "false",
      (int)g_lastRssi,
      ageMs,
      (unsigned long)g_rxCount,
      (unsigned long)g_txOkCount,
      (unsigned long)g_txFailCount,
      carMacStr,
      (unsigned int)ESPNOW_CHANNEL);
}

static void sendGsPing() {
  RcarPacket pkt = {};
  pkt.magic   = RCAR_MAGIC;
  pkt.version = RCAR_PROTO_VER;
  pkt.msgType = MSG_GS_PING;
  pkt.seq     = ++g_cmdSeq;
  sendPacketToCar(pkt, true);
}

static void handleSerialLine(const char *line) {
  if (!line || !line[0]) return;

  if (strcmp(line, "PING") == 0 || strcmp(line, "IDENTIFY") == 0) {
    emitGsReady();
    emitGsStatus();
    return;
  }

  if (strncmp(line, "CMD:START", 9) == 0) {
    RcarPacket pkt = {};
    pkt.magic   = RCAR_MAGIC;
    pkt.version = RCAR_PROTO_VER;
    pkt.msgType = MSG_CMD_START;
    pkt.seq     = ++g_cmdSeq;
    bool ok1 = sendPacketToCar(pkt, true);
    delay(15);
    bool ok2 = sendPacketToCar(pkt, true);
    Serial.printf("{\"event\":\"GS_TX\",\"cmd\":\"CMD:START\",\"ok\":%s}\n",
                  (ok1 || ok2) ? "true" : "false");
    return;
  }

  if (strncmp(line, "CMD:STOP", 8) == 0) {
    RcarPacket pkt = {};
    pkt.magic   = RCAR_MAGIC;
    pkt.version = RCAR_PROTO_VER;
    pkt.msgType = MSG_CMD_STOP;
    pkt.seq     = ++g_cmdSeq;
    bool ok1 = sendPacketToCar(pkt, true);
    delay(15);
    bool ok2 = sendPacketToCar(pkt, true);
    Serial.printf("{\"event\":\"GS_TX\",\"cmd\":\"CMD:STOP\",\"ok\":%s}\n",
                  (ok1 || ok2) ? "true" : "false");
    return;
  }

  if (strncmp(line, "ACK:", 4) == 0) {
    uint32_t seq = (uint32_t)strtoul(line + 4, NULL, 10);
    RcarPacket pkt = {};
    pkt.magic   = RCAR_MAGIC;
    pkt.version = RCAR_PROTO_VER;
    pkt.msgType = MSG_OBSTACLE_ACK;
    pkt.seq     = seq;
    bool ok1 = sendPacketToCar(pkt, true);
    delay(15);
    bool ok2 = sendPacketToCar(pkt, true);
    Serial.printf("{\"event\":\"GS_TX\",\"cmd\":\"ACK:%lu\",\"ok\":%s}\n",
                  (unsigned long)seq, (ok1 || ok2) ? "true" : "false");
    return;
  }
}

static void pollUsbSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      g_serialBuf[g_serialLen] = '\0';
      if (g_serialLen > 0) {
        handleSerialLine(g_serialBuf);
      }
      g_serialLen = 0;
    } else if (g_serialLen < sizeof(g_serialBuf) - 1) {
      g_serialBuf[g_serialLen++] = c;
    } else {
      g_serialLen = 0;
    }
  }
}

static void processEspNowInbox() {
  RxQueueItem item;
  while (xQueueReceive(g_rxQueue, &item, 0) == pdTRUE) {
    g_rxCount++;
    g_lastCarRxMs = millis();
    g_lastRssi    = item.rssi;

    bool wasKnown = g_carPeerKnown;
    learnCarPeer(item.mac);
    if (!wasKnown && g_carPeerKnown) {
      // Immediately ping back so Car learns our MAC and switches to unicast right away!
      sendGsPing();
    }

    char carMacStr[20];
    macToStr(item.mac, carMacStr, sizeof(carMacStr));

    // Ensure state string is null-terminated and safe for JSON
    char safeState[24];
    memcpy(safeState, item.pkt.state, sizeof(safeState));
    safeState[sizeof(safeState) - 1] = '\0';
    for (size_t i = 0; safeState[i] != '\0'; i++) {
      if (safeState[i] == '"' || safeState[i] == '\\' || safeState[i] < 0x20) {
        safeState[i] = '_';
      }
    }

    if (item.pkt.msgType == MSG_TELEMETRY) {
      Serial.printf(
          "{\"event\":\"TELEMETRY\",\"state\":\"%s\",\"distance_cm\":%.1f,"
          "\"servo_deg\":%u,\"running\":%s,\"rssi\":%d,\"link\":\"ESPNOW\",\"car_mac\":\"%s\"}\n",
          safeState,
          item.pkt.distanceCm,
          (unsigned int)item.pkt.servoDeg,
          item.pkt.carRunning ? "true" : "false",
          (int)item.rssi,
          carMacStr);
    } else if (item.pkt.msgType == MSG_OBSTACLE) {
      Serial.printf(
          "{\"event\":\"OBSTACLE\",\"distance_cm\":%.1f,\"seq\":%lu,"
          "\"rssi\":%d,\"link\":\"ESPNOW\",\"car_mac\":\"%s\"}\n",
          item.pkt.distanceCm,
          (unsigned long)item.pkt.seq,
          (int)item.rssi,
          carMacStr);
    } else if (item.pkt.msgType == MSG_CAR_HELLO) {
      Serial.printf(
          "{\"event\":\"CAR_HELLO\",\"state\":\"%s\",\"distance_cm\":%.1f,"
          "\"servo_deg\":%u,\"running\":%s,\"rssi\":%d,\"car_mac\":\"%s\"}\n",
          safeState,
          item.pkt.distanceCm,
          (unsigned int)item.pkt.servoDeg,
          item.pkt.carRunning ? "true" : "false",
          (int)item.rssi,
          carMacStr);
    }
  }
}

static void updateStatusLed() {
  unsigned long now = millis();
  bool linked = (g_lastCarRxMs > 0 && (now - g_lastCarRxMs) < 3500UL);
  if (linked) {
    // Solid ON when linked, brief blink off for 40ms on recent activity
    digitalWrite(STATUS_LED_PIN, HIGH);
  } else {
    // Slow heartbeat blink while waiting for Car Controller
    digitalWrite(STATUS_LED_PIN, ((now / 600UL) % 2 == 0) ? HIGH : LOW);
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);

  pinMode(STATUS_LED_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, LOW);

  g_rxQueue = xQueueCreate(24, sizeof(RxQueueItem));

  // Pure ESP-NOW STA mode locked to Channel 1 (zero Wi-Fi AP contention!)
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(false, true);
  delay(50);

  esp_wifi_set_promiscuous(true);
  esp_wifi_set_channel(ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE);
  esp_wifi_set_promiscuous(false);
  WiFi.setSleep(false);
  WiFi.setTxPower(WIFI_POWER_17dBm);
  esp_wifi_set_ps(WIFI_PS_NONE);

  if (esp_now_init() != ESP_OK) {
    Serial.println("{\"event\":\"GS_ERROR\",\"error\":\"esp_now_init_failed\"}");
    delay(1000);
    ESP.restart();
  }

  esp_now_register_recv_cb(onEspNowRecv);
  esp_now_register_send_cb(onEspNowSend);
  addOrUpdatePeer(BROADCAST_MAC);

  emitGsReady();
  sendGsPing();
}

void loop() {
  pollUsbSerial();
  processEspNowInbox();
  updateStatusLed();

  unsigned long now = millis();
  bool linked = (g_lastCarRxMs > 0 && (now - g_lastCarRxMs) < 3500UL);

  // Send periodic discovery/keepalive ping (every 1.5s when searching, 5s when linked)
  unsigned long pingInterval = linked ? 5000UL : 1500UL;
  if (now - g_lastPingMs >= pingInterval) {
    g_lastPingMs = now;
    sendGsPing();
  }

  // Emit Ground Station status heartbeat to PC every 1.5s
  if (now - g_lastStatusMs >= 1500UL) {
    g_lastStatusMs = now;
    emitGsStatus();
  }

  delay(5);
}
