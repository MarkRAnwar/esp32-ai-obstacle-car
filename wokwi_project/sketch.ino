/*
 * Main ESP32 4WD Obstacle-Avoiding + PC AI Coordination Controller
 * ----------------------------------------------------------------
 * Board: ESP32 DevKit V1 (30-pin or 38-pin standard ESP32)
 * Zero third-party libraries required (uses built-in WiFi.h, WiFiUdp.h, and LEDC PWM).
 * Compatible with BOTH ESP32 Arduino Core v2.x and v3.x.
 *
 * Pinout:
 *   L298N ENA (Left PWM)   -> GPIO 25
 *   L298N IN1 (Left Dir1)  -> GPIO 26
 *   L298N IN2 (Left Dir2)  -> GPIO 27
 *   L298N IN3 (Right Dir1) -> GPIO 14
 *   L298N IN4 (Right Dir2) -> GPIO 13
 *   L298N ENB (Right PWM)  -> GPIO 33
 *   Servo Signal           -> GPIO 18  (carries BOTH ESP32-CAM + HC-SR04)
 *   HC-SR04 TRIG           -> GPIO 5
 *   HC-SR04 ECHO           -> GPIO 19  (MUST use 1k + 2k voltage divider: 5V -> 3.3V!)
 *
 * Behavior:
 *   1. Drives forward with servo centered (90 deg), streaming UDP telemetry.
 *   2. When obstacle <= 25 cm:
 *      - Stops all 4 motors immediately & settles 200 ms for a crisp camera image.
 *      - Broadcasts UDP {"event":"OBSTACLE","distance_cm":...,"seq":N} on port 4210.
 *      - Waits up to 2000 ms for PC reply "ACK:<seq>" (car still avoids if PC offline!).
 *   3. Avoids obstacle:
 *      - Reverses 450 ms to back away.
 *      - Smoothly pans servo Left (150 deg) and Right (30 deg) to measure free space.
 *      - Re-centers servo to 90 deg, skid-steer turns toward clearer path, drives forward.
 */

#include <WiFi.h>
#include <WiFiUdp.h>

// ===================== Wi-Fi & UDP Settings =====================
const char *WIFI_SSID = "RobotCar_AI";
const char *WIFI_PASS = "12345678";

const IPAddress LOCAL_IP(192, 168, 4, 2);
const IPAddress GATEWAY_IP(192, 168, 4, 1);
const IPAddress SUBNET_MASK(255, 255, 255, 0);
const IPAddress BROADCAST_IP(192, 168, 4, 255);
const uint16_t  UDP_PORT = 4210;

// ===================== Hardware Pin Definitions =====================
// Left Motors (Front-Left + Rear-Left wired in parallel to L298N OUT1/OUT2)
const int ENA_PIN = 25;
const int IN1_PIN = 26;
const int IN2_PIN = 27;

// Right Motors (Front-Right + Rear-Right wired in parallel to L298N OUT3/OUT4)
const int IN3_PIN = 14;
const int IN4_PIN = 13;
const int ENB_PIN = 33;

// Servo (holds ESP32-CAM + HC-SR04 together)
const int SERVO_PIN = 18;

// HC-SR04 Ultrasonic Sensor
const int TRIG_PIN = 5;
const int ECHO_PIN = 19; // Connect via 1k/2k resistor divider to drop 5V ECHO to 3.3V

// ===================== LEDC PWM Channels =====================
const int PWM_MOTOR_FREQ = 1000;
const int PWM_MOTOR_RES  = 8;     // 0..255
const int CH_LEFT_MOTOR  = 0;
const int CH_RIGHT_MOTOR = 1;

const int PWM_SERVO_FREQ = 50;    // 50 Hz standard servo signal (20 ms period)
const int PWM_SERVO_RES  = 16;    // 16-bit duty (0..65535)
const int CH_SERVO       = 2;

// ===================== Tuning Constants =====================
const float OBSTACLE_THRESHOLD_CM = 25.0f;
const float CLEAR_SIDE_MIN_CM     = 20.0f;

const int DRIVE_SPEED   = 175; // Forward cruising speed (0..255)
const int REVERSE_SPEED = 190; // Reverse speed when backing away
const int TURN_SPEED    = 230; // 4WD skid-steer needs higher PWM to pivot reliably

const int SERVO_CENTER_DEG = 90;
const int SERVO_LEFT_DEG   = 150;
const int SERVO_RIGHT_DEG  = 30;

const unsigned long SETTLE_BEFORE_PHOTO_MS = 200;
const unsigned long PC_ACK_TIMEOUT_MS      = 2000;
const unsigned long REVERSE_TIME_MS        = 450;
const unsigned long TURN_90_TIME_MS        = 520;
const unsigned long TURN_180_TIME_MS       = 980;
const unsigned long TELEMETRY_INTERVAL_MS  = 200;
const unsigned long WIFI_RETRY_INTERVAL_MS = 5000;

WiFiUDP udp;
int currentServoAngle = SERVO_CENTER_DEG;
uint32_t obstacleSeq = 0;
unsigned long lastTelemetryMs = 0;
unsigned long lastWifiAttemptMs = 0;
bool wifiStarted = false;

// ===================== Low-Level PWM Helpers =====================
void setupPwmChannels() {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttachChannel(ENA_PIN, PWM_MOTOR_FREQ, PWM_MOTOR_RES, CH_LEFT_MOTOR);
  ledcAttachChannel(ENB_PIN, PWM_MOTOR_FREQ, PWM_MOTOR_RES, CH_RIGHT_MOTOR);
  ledcAttachChannel(SERVO_PIN, PWM_SERVO_FREQ, PWM_SERVO_RES, CH_SERVO);
#else
  ledcSetup(CH_LEFT_MOTOR, PWM_MOTOR_FREQ, PWM_MOTOR_RES);
  ledcAttachPin(ENA_PIN, CH_LEFT_MOTOR);

  ledcSetup(CH_RIGHT_MOTOR, PWM_MOTOR_FREQ, PWM_MOTOR_RES);
  ledcAttachPin(ENB_PIN, CH_RIGHT_MOTOR);

  ledcSetup(CH_SERVO, PWM_SERVO_FREQ, PWM_SERVO_RES);
  ledcAttachPin(SERVO_PIN, CH_SERVO);
#endif
}

void writeMotorPwm(int pin, int channel, int speed) {
  int clamped = constrain(speed, 0, 255);
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  (void)channel;
  ledcWrite(pin, clamped);
#else
  (void)pin;
  ledcWrite(channel, clamped);
#endif
}

void writeServoMicroseconds(int us) {
  // 50 Hz period = 20,000 us; 16-bit max = 65535
  uint32_t duty = (uint32_t)((us / 20000.0f) * 65535.0f);
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(SERVO_PIN, duty);
#else
  ledcWrite(CH_SERVO, duty);
#endif
}

void setServoAngleImmediate(int angleDeg) {
  int clamped = constrain(angleDeg, 10, 170);
  int us = map(clamped, 0, 180, 544, 2400);
  writeServoMicroseconds(us);
  currentServoAngle = clamped;
}

// Smooth pan so the combined weight of ESP32-CAM + HC-SR04 does not jerk gears or spike current
void moveServoSmooth(int targetAngle) {
  int target = constrain(targetAngle, 10, 170);
  int step = (target > currentServoAngle) ? 3 : -3;

  while (abs(target - currentServoAngle) > 3) {
    setServoAngleImmediate(currentServoAngle + step);
    delay(12);
  }
  setServoAngleImmediate(target);
  delay(120); // Let mount stabilize before measuring/capturing
}

// ===================== 4WD Motor Control =====================
void stopMotors() {
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  digitalWrite(IN3_PIN, LOW);
  digitalWrite(IN4_PIN, LOW);
  writeMotorPwm(ENA_PIN, CH_LEFT_MOTOR, 0);
  writeMotorPwm(ENB_PIN, CH_RIGHT_MOTOR, 0);
}

void driveForward(int speed) {
  digitalWrite(IN1_PIN, HIGH);
  digitalWrite(IN2_PIN, LOW);
  digitalWrite(IN3_PIN, HIGH);
  digitalWrite(IN4_PIN, LOW);
  writeMotorPwm(ENA_PIN, CH_LEFT_MOTOR, speed);
  writeMotorPwm(ENB_PIN, CH_RIGHT_MOTOR, speed);
}

void driveBackward(int speed) {
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, HIGH);
  digitalWrite(IN3_PIN, LOW);
  digitalWrite(IN4_PIN, HIGH);
  writeMotorPwm(ENA_PIN, CH_LEFT_MOTOR, speed);
  writeMotorPwm(ENB_PIN, CH_RIGHT_MOTOR, speed);
}

void turnLeft(int speed) {
  // Left wheels backward, Right wheels forward (skid-steer pivot left)
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, HIGH);
  digitalWrite(IN3_PIN, HIGH);
  digitalWrite(IN4_PIN, LOW);
  writeMotorPwm(ENA_PIN, CH_LEFT_MOTOR, speed);
  writeMotorPwm(ENB_PIN, CH_RIGHT_MOTOR, speed);
}

void turnRight(int speed) {
  // Left wheels forward, Right wheels backward (skid-steer pivot right)
  digitalWrite(IN1_PIN, HIGH);
  digitalWrite(IN2_PIN, LOW);
  digitalWrite(IN3_PIN, LOW);
  digitalWrite(IN4_PIN, HIGH);
  writeMotorPwm(ENA_PIN, CH_LEFT_MOTOR, speed);
  writeMotorPwm(ENB_PIN, CH_RIGHT_MOTOR, speed);
}

// ===================== Ultrasonic Distance (Median of 3) =====================
float readSinglePingCm() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  unsigned long duration = pulseIn(ECHO_PIN, HIGH, 25000UL);
  if (duration == 0) {
    return 999.0f; // Timeout -> clear path ahead
  }
  return (duration * 0.0343f) / 2.0f;
}

float readDistanceCm() {
  float d[3];
  for (int i = 0; i < 3; i++) {
    d[i] = readSinglePingCm();
    delay(12);
  }
  // Sort 3 readings to return median and reject single-ping noise
  if (d[0] > d[1]) { float t = d[0]; d[0] = d[1]; d[1] = t; }
  if (d[1] > d[2]) { float t = d[1]; d[1] = d[2]; d[2] = t; }
  if (d[0] > d[1]) { float t = d[0]; d[0] = d[1]; d[1] = t; }
  return d[1];
}

// ===================== Non-Blocking Wi-Fi & UDP =====================
void maintainWifiConnection() {
  if (WiFi.status() == WL_CONNECTED) {
    return;
  }
  unsigned long now = millis();
  if (!wifiStarted || (now - lastWifiAttemptMs >= WIFI_RETRY_INTERVAL_MS)) {
    lastWifiAttemptMs = now;
    wifiStarted = true;
    WiFi.mode(WIFI_STA);
    WiFi.config(LOCAL_IP, GATEWAY_IP, SUBNET_MASK);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    WiFi.setSleep(false);
    udp.begin(UDP_PORT);
    Serial.println("[WiFi] Connecting to RobotCar_AI...");
  }
}

void sendUdpJson(const char *payload) {
  if (WiFi.status() != WL_CONNECTED) {
    return;
  }
  udp.beginPacket(BROADCAST_IP, UDP_PORT);
  udp.write((const uint8_t *)payload, strlen(payload));
  udp.endPacket();
}

void sendTelemetry(const char *state, float distCm) {
  char msg[160];
  snprintf(
      msg,
      sizeof(msg),
      "{\"event\":\"TELEMETRY\",\"state\":\"%s\",\"distance_cm\":%.1f,\"servo_deg\":%d}",
      state,
      distCm,
      currentServoAngle);
  sendUdpJson(msg);
}

bool waitForPcAckOrTimeout(uint32_t seq, float distCm) {
  char expected[24];
  snprintf(expected, sizeof(expected), "ACK:%lu", (unsigned long)seq);

  char msg[160];
  snprintf(
      msg,
      sizeof(msg),
      "{\"event\":\"OBSTACLE\",\"distance_cm\":%.1f,\"seq\":%lu}",
      distCm,
      (unsigned long)seq);

  // Send obstacle alert immediately (twice 60ms apart for UDP reliability)
  sendUdpJson(msg);

  unsigned long startWait = millis();
  bool resent = false;

  while (millis() - startWait < PC_ACK_TIMEOUT_MS) {
    if (WiFi.status() != WL_CONNECTED) {
      // No Wi-Fi: brief pause then avoid autonomously
      if (millis() - startWait >= 300) {
        return false;
      }
    }

    if (!resent && millis() - startWait >= 150) {
      sendUdpJson(msg);
      resent = true;
    }

    int packetSize = udp.parsePacket();
    if (packetSize > 0) {
      char buf[64];
      int len = udp.read(buf, sizeof(buf) - 1);
      if (len > 0) {
        buf[len] = '\0';
        if (strstr(buf, expected) != nullptr) {
          Serial.printf("[UDP] Received %s in %lu ms\n", expected, millis() - startWait);
          return true;
        }
      }
    }
    delay(10);
  }

  Serial.println("[UDP] PC ACK timeout -> avoiding obstacle safely anyway");
  return false;
}

// ===================== Obstacle Avoidance Maneuver =====================
void avoidObstacle(float triggerDistCm) {
  obstacleSeq++;
  Serial.printf("[CAR] Obstacle at %.1f cm! Stopping for AI ID (seq=%lu)\n",
                triggerDistCm, (unsigned long)obstacleSeq);

  // 1. Stop immediately and let camera motion settle
  stopMotors();
  sendTelemetry("STOPPED_FOR_AI", triggerDistCm);
  delay(SETTLE_BEFORE_PHOTO_MS);

  // 2. Ask PC to capture + identify, or proceed automatically after timeout
  waitForPcAckOrTimeout(obstacleSeq, triggerDistCm);

  // 3. Back away from the obstacle
  sendTelemetry("REVERSING", triggerDistCm);
  driveBackward(REVERSE_SPEED);
  delay(REVERSE_TIME_MS);
  stopMotors();
  delay(120);

  // 4. Pan servo (ESP32-CAM + HC-SR04) Left and Right to find open path
  sendTelemetry("SCANNING_LEFT", triggerDistCm);
  moveServoSmooth(SERVO_LEFT_DEG);
  float leftDist = readDistanceCm();

  sendTelemetry("SCANNING_RIGHT", triggerDistCm);
  moveServoSmooth(SERVO_RIGHT_DEG);
  float rightDist = readDistanceCm();

  // Re-center servo before driving forward
  moveServoSmooth(SERVO_CENTER_DEG);

  Serial.printf("[SCAN] Left=%.1f cm | Right=%.1f cm\n", leftDist, rightDist);

  // 5. Turn away from obstacle toward the clearer side
  if (leftDist < CLEAR_SIDE_MIN_CM && rightDist < CLEAR_SIDE_MIN_CM) {
    sendTelemetry("TURNING_180", min(leftDist, rightDist));
    turnRight(TURN_SPEED);
    delay(TURN_180_TIME_MS);
  } else if (leftDist >= rightDist) {
    sendTelemetry("TURNING_LEFT", leftDist);
    turnLeft(TURN_SPEED);
    delay(TURN_90_TIME_MS);
  } else {
    sendTelemetry("TURNING_RIGHT", rightDist);
    turnRight(TURN_SPEED);
    delay(TURN_90_TIME_MS);
  }

  stopMotors();
  delay(100);
}

void setup() {
  Serial.begin(115200);
  Serial.println();
  Serial.println("Starting ESP32 4WD AI Obstacle Avoidance Car...");

  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  pinMode(IN3_PIN, OUTPUT);
  pinMode(IN4_PIN, OUTPUT);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  setupPwmChannels();
  stopMotors();
  setServoAngleImmediate(SERVO_CENTER_DEG);
  delay(300);

  maintainWifiConnection();
}

void loop() {
  maintainWifiConnection();

  float distCm = readDistanceCm();

  if (distCm <= OBSTACLE_THRESHOLD_CM) {
    avoidObstacle(distCm);
  } else {
    driveForward(DRIVE_SPEED);
    unsigned long now = millis();
    if (now - lastTelemetryMs >= TELEMETRY_INTERVAL_MS) {
      lastTelemetryMs = now;
      sendTelemetry("DRIVING_FORWARD", distCm);
    }
  }

  delay(25);
}
