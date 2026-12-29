import * as THREE from "three";
import { getBreadboardHoleLocal } from "./hardware_extras.js";

/**
 * Complete 1:1 hardware BOM & pin calibration for the 4WD ESP32 + ESP32-CAM AI Obstacle Car.
 * Units: 1 Three.js world unit = 1 millimeter.
 *
 * Coordinate convention in both modes:
 *   +Y = Up
 *   +Z = Front (car drives toward +Z; on workbench, bottom-front of ESD mat is +Z)
 *   +X = Left of car (when facing +Z)
 */

// DOIT ESP32 DevKit V1 (30-pin) physical pin mapping (Pin01 nearest MicroUSB X=7.00, Pin15 nearest Antenna X=42.56)
const ESP32_HEADER2_NAMES = [
  "VIN", "GND_L", "D13", "D12", "D14", "D27", "D26", "D25", "D33", "D32", "D35", "D34", "VN", "VP", "EN",
];
const ESP32_HEADER1_NAMES = [
  "3V3", "GND_R", "D15", "D2", "D4", "RX2", "TX2", "D5", "D18", "D19", "D21", "RX0", "TX0", "D22", "D23",
];

function getEsp32PinLocal(pinName) {
  let idx = ESP32_HEADER2_NAMES.indexOf(pinName);
  if (idx !== -1) {
    return {
      pos: new THREE.Vector3(7.0 + idx * 2.54, 26.85, 2.4),
      normal: new THREE.Vector3(0, 0, 1),
      type: "dupont",
    };
  }
  idx = ESP32_HEADER1_NAMES.indexOf(pinName);
  if (idx !== -1) {
    return {
      pos: new THREE.Vector3(7.0 + idx * 2.54, 1.45, 2.4),
      normal: new THREE.Vector3(0, 0, 1),
      type: "dupont",
    };
  }
  throw new Error(`Unknown ESP32 pin: ${pinName}`);
}

const LOCAL_PIN_MAPS = {
  esp32: getEsp32PinLocal,

  l298n(pinName) {
    const map = {
      // Logic header pins (ENA & ENB jumper caps removed)
      ENA: { pos: new THREE.Vector3(22.0, 4.0, 13.1), normal: new THREE.Vector3(0, 0, 1), type: "dupont" },
      IN1: { pos: new THREE.Vector3(24.54, 4.0, 13.1), normal: new THREE.Vector3(0, 0, 1), type: "dupont" },
      IN2: { pos: new THREE.Vector3(27.08, 4.0, 13.1), normal: new THREE.Vector3(0, 0, 1), type: "dupont" },
      IN3: { pos: new THREE.Vector3(29.62, 4.0, 13.1), normal: new THREE.Vector3(0, 0, 1), type: "dupont" },
      IN4: { pos: new THREE.Vector3(32.16, 4.0, 13.1), normal: new THREE.Vector3(0, 0, 1), type: "dupont" },
      ENB: { pos: new THREE.Vector3(34.7, 4.0, 13.1), normal: new THREE.Vector3(0, 0, 1), type: "dupont" },
      // Power screw terminal block (front entry Y=0.6, Z=5.8)
      "12V": { pos: new THREE.Vector3(6.04, 0.6, 5.8), normal: new THREE.Vector3(0, -1, 0), type: "terminal" },
      GND: { pos: new THREE.Vector3(11.12, 0.6, 5.8), normal: new THREE.Vector3(0, -1, 0), type: "terminal" },
      "5V": { pos: new THREE.Vector3(16.2, 0.6, 5.8), normal: new THREE.Vector3(0, -1, 0), type: "terminal" },
      // Left motor terminal block (left entry X=0.5, Z=5.8)
      OUT1: { pos: new THREE.Vector3(0.5, 20.62, 5.8), normal: new THREE.Vector3(-1, 0, 0), type: "terminal" },
      OUT2: { pos: new THREE.Vector3(0.5, 15.54, 5.8), normal: new THREE.Vector3(-1, 0, 0), type: "terminal" },
      // Right motor terminal block (right entry X=42.5, Z=5.8)
      OUT3: { pos: new THREE.Vector3(42.5, 15.54, 5.8), normal: new THREE.Vector3(1, 0, 0), type: "terminal" },
      OUT4: { pos: new THREE.Vector3(42.5, 20.62, 5.8), normal: new THREE.Vector3(1, 0, 0), type: "terminal" },
    };
    if (!map[pinName]) throw new Error(`Unknown L298N pin: ${pinName}`);
    return map[pinName];
  },

  lm2596(pinName) {
    const map = {
      "IN+": { pos: new THREE.Vector3(1.8, 19.2, 1.65), normal: new THREE.Vector3(0, 0, 1), type: "terminal" },
      "IN-": { pos: new THREE.Vector3(1.8, 1.8, 1.65), normal: new THREE.Vector3(0, 0, 1), type: "terminal" },
      "OUT+": { pos: new THREE.Vector3(41.0, 18.8, 1.65), normal: new THREE.Vector3(0, 0, 1), type: "terminal" },
      "OUT-": { pos: new THREE.Vector3(41.0, 1.8, 1.65), normal: new THREE.Vector3(0, 0, 1), type: "terminal" },
    };
    if (!map[pinName]) throw new Error(`Unknown LM2596 pin: ${pinName}`);
    return map[pinName];
  },

  hc_sr04(pinName) {
    const map = {
      VCC: { pos: new THREE.Vector3(-3.81, -15.5, -3.0), normal: new THREE.Vector3(0, -1, 0), type: "dupont" },
      TRIG: { pos: new THREE.Vector3(-1.27, -15.5, -3.0), normal: new THREE.Vector3(0, -1, 0), type: "dupont" },
      ECHO: { pos: new THREE.Vector3(1.27, -15.5, -3.0), normal: new THREE.Vector3(0, -1, 0), type: "dupont" },
      GND: { pos: new THREE.Vector3(3.81, -15.5, -3.0), normal: new THREE.Vector3(0, -1, 0), type: "dupont" },
    };
    if (!map[pinName]) throw new Error(`Unknown HC-SR04 pin: ${pinName}`);
    return map[pinName];
  },

  esp32_cam(pinName) {
    // AI-Thinker ESP32-CAM rear 8-pin headers at X=±12.0, Z=-8.5
    const map = {
      "5V": { pos: new THREE.Vector3(-12.0, -5.5, -8.5), normal: new THREE.Vector3(0, 0, -1), type: "dupont" },
      GND: { pos: new THREE.Vector3(-12.0, -2.5, -8.5), normal: new THREE.Vector3(0, 0, -1), type: "dupont" },
    };
    if (!map[pinName]) throw new Error(`Unknown ESP32-CAM pin: ${pinName}`);
    return map[pinName];
  },

  sg90(pinName) {
    // 3-wire servo cable exits from the rear (+Y_local -> -Z_world) back toward deck slot
    const map = {
      GND: { pos: new THREE.Vector3(-2.5, 22.8, 4.5), normal: new THREE.Vector3(0, 1, 0), type: "terminal" },
      VCC: { pos: new THREE.Vector3(0.0, 22.8, 4.5), normal: new THREE.Vector3(0, 1, 0), type: "terminal" },
      SIG: { pos: new THREE.Vector3(2.5, 22.8, 4.5), normal: new THREE.Vector3(0, 1, 0), type: "terminal" },
    };
    if (!map[pinName]) throw new Error(`Unknown SG90 pin: ${pinName}`);
    return map[pinName];
  },

  tt_motor(pinName) {
    const map = {
      "M+": { pos: new THREE.Vector3(-5.0, -17.0, 0), normal: new THREE.Vector3(0, -1, 0), type: "terminal" },
      "M-": { pos: new THREE.Vector3(5.0, -17.0, 0), normal: new THREE.Vector3(0, -1, 0), type: "terminal" },
    };
    if (!map[pinName]) throw new Error(`Unknown TT motor pin: ${pinName}`);
    return map[pinName];
  },

  battery(pinName) {
    const map = {
      "BAT+": { pos: new THREE.Vector3(42.5, 10.0, -10.8), normal: new THREE.Vector3(1, 0, 0), type: "terminal" },
      "BAT-": { pos: new THREE.Vector3(42.5, 10.0, 10.8), normal: new THREE.Vector3(1, 0, 0), type: "terminal" },
    };
    if (!map[pinName]) throw new Error(`Unknown Battery pin: ${pinName}`);
    return map[pinName];
  },

  breadboard(pinName) {
    // Format: "row:col", e.g. "10:e" or "4:+bot" or "6:-bot"
    const [rowStr, col] = pinName.split(":");
    const pos = getBreadboardHoleLocal(Number(rowStr), col);
    return { pos, normal: new THREE.Vector3(0, 1, 0), type: "breadboard" };
  },
};

export function getPinLocal(componentType, pinName) {
  const fn = LOCAL_PIN_MAPS[componentType];
  if (!fn) throw new Error(`No pin map for ${componentType}`);
  return fn(pinName);
}

/**
 * Helper to compute world pin pose from a Three.js Object3D placed in the scene.
 */
export function getPinWorld(obj3D, componentType, pinName) {
  obj3D.updateWorldMatrix(true, false);
  const local = getPinLocal(componentType, pinName);
  const worldPos = local.pos.clone().applyMatrix4(obj3D.matrixWorld);
  const normalMat = new THREE.Matrix3().getNormalMatrix(obj3D.matrixWorld);
  const worldNormal = local.normal.clone().applyMatrix3(normalMat).normalize();
  return { pos: worldPos, normal: worldNormal, type: local.type };
}

/**
 * Layout definitions for both modes:
 *   1. "chassis": True 1:1 4WD Robot Car Assembly (deck top at Y=47.5mm)
 *   2. "workbench": Flat ESD Workbench Mat full wiring inspection view (mat top at Y=0)
 */
export const LAYOUTS = {
  chassis: {
    // Rotations use order 'YXZ' so rotation.x=-PI/2 lays a Z-up PCB flat first, then rotation.y turns it on the deck!
    battery: { pos: [0, 47.5, -94], rot: [0, 0, 0] },
    l298n: { pos: [4, 54.5, -24], rot: [-Math.PI / 2, 0, 0] },
    lm2596: { pos: [-46, 54.5, -34], rot: [-Math.PI / 2, 0, 0] },
    esp32: { pos: [16, 57.5, -2], rot: [-Math.PI / 2, -Math.PI / 2, 0] },
    breadboard: { pos: [-22, 47.5, 12], rot: [0, Math.PI / 2, 0] },
    sg90: { pos: [0, 44.5, 118.6], rot: [-Math.PI / 2, 0, 0] },
    // Turret pivot sits directly above SG90 splined shaft at (0, 74.4, 102)
    turretPivot: { pos: [0, 74.4, 102], rot: [0, 0, 0] },
    // Inside turretPivot:
    hc_sr04: { pos: [0, 21.0, 5.5], rot: [0, 0, 0] },
    esp32_cam: { pos: [0, 56.0, 3.5], rot: [0, 0, 0] },
    // 4WD TT Motors & 65mm Wheels (axle at Y=32.5, Z=±77.75; inner tire clears ±50 deck cutout)
    motor_fl: { pos: [38, 32.5, 42], rot: [Math.PI / 2, 0, 0] },
    motor_rl: { pos: [38, 32.5, -42], rot: [-Math.PI / 2, 0, 0] },
    motor_fr: { pos: [-38, 32.5, 42], rot: [Math.PI / 2, 0, 0] },
    motor_rr: { pos: [-38, 32.5, -42], rot: [-Math.PI / 2, 0, 0] },
    wheel_fl: { pos: [64, 32.5, 77.75], rot: [0, 0, Math.PI / 2] },
    wheel_rl: { pos: [64, 32.5, -77.75], rot: [0, 0, Math.PI / 2] },
    wheel_fr: { pos: [-64, 32.5, 77.75], rot: [0, 0, -Math.PI / 2] },
    wheel_rr: { pos: [-64, 32.5, -77.75], rot: [0, 0, -Math.PI / 2] },
  },

  workbench: {
    // Neat flat ESD Mat layout (mat = 420x287mm centered at 0,0)
    battery: { pos: [-145, 0, -82], rot: [0, 0, 0] },
    lm2596: { pos: [-166, 0.5, -18], rot: [-Math.PI / 2, 0, 0] },
    l298n: { pos: [-68, 1.5, -24], rot: [-Math.PI / 2, 0, 0] },
    esp32: { pos: [18, 8.5, -16], rot: [-Math.PI / 2, -Math.PI / 2, 0] },
    breadboard: { pos: [72, 0, 26], rot: [0, Math.PI / 2, 0] },
    sg90: { pos: [148, 0, -68], rot: [-Math.PI / 2, 0, 0] },
    turretPivot: { pos: [148, 30, -84.6], rot: [0, 0, 0] },
    hc_sr04: { pos: [148, 16, 40], rot: [0, 0, 0] },
    esp32_cam: { pos: [148, 22, -16], rot: [0, 0, 0] },
    motor_fl: { pos: [-155, 11.5, 58], rot: [Math.PI / 2, 0, 0] },
    motor_rl: { pos: [-105, 11.5, 58], rot: [Math.PI / 2, 0, 0] },
    motor_fr: { pos: [-55, 11.5, 58], rot: [Math.PI / 2, 0, 0] },
    motor_rr: { pos: [-5, 11.5, 58], rot: [Math.PI / 2, 0, 0] },
    wheel_fl: { pos: [-155, 13.6, 114], rot: [0, 0, 0] },
    wheel_rl: { pos: [-105, 13.6, 114], rot: [0, 0, 0] },
    wheel_fr: { pos: [-55, 13.6, 114], rot: [0, 0, 0] },
    wheel_rr: { pos: [-5, 13.6, 114], rot: [0, 0, 0] },
  },
};

/**
 * All 29 physical wires matching README.md, esp32_car_controller.ino, and wokwi_project/diagram.json.
 * Category values: "power", "motor_ctrl", "motors", "ultrasonic", "servo_cam"
 */
export const WIRES = [
  // === POWER DISTRIBUTION (7.4V-8.4V -> LM2596 -> +5V Rail & Common GND) ===
  {
    id: "pwr_bat_pos_l298n",
    category: "power",
    label: "Battery Pack (+) → L298N 12V",
    signal: "7.4–8.4V Motor Supply",
    hex: "#d92626",
    awg: 18,
    from: ["battery", "BAT+"],
    to: ["l298n", "12V"],
    note: "Raw 2×18650 Li-ion supply directly drives the L298N H-bridge motor stage.",
  },
  {
    id: "pwr_bat_pos_buck",
    category: "power",
    label: "Battery Pack (+) → LM2596 IN+",
    signal: "7.4–8.4V Buck Input",
    hex: "#d92626",
    awg: 18,
    from: ["battery", "BAT+"],
    to: ["lm2596", "IN+"],
    note: "Feeds the LM2596S step-down buck converter input.",
  },
  {
    id: "pwr_bat_neg_l298n",
    category: "power",
    label: "Battery Pack (−) → L298N GND",
    signal: "Common Ground (Return)",
    hex: "#1c2026",
    awg: 18,
    from: ["battery", "BAT-"],
    to: ["l298n", "GND"],
    note: "High-current battery return into L298N power GND terminal.",
  },
  {
    id: "pwr_bat_neg_buck",
    category: "power",
    label: "Battery Pack (−) → LM2596 IN−",
    signal: "Common Ground",
    hex: "#1c2026",
    awg: 18,
    from: ["battery", "BAT-"],
    to: ["lm2596", "IN-"],
    note: "Buck converter input ground reference.",
  },
  {
    id: "pwr_buck_out_pos",
    category: "power",
    label: "LM2596 OUT+ (5V) → Breadboard +5V Bus",
    signal: "Regulated +5.0V",
    hex: "#ef3333",
    awg: 18,
    from: ["lm2596", "OUT+"],
    to: ["breadboard", "4:+top"],
    note: "CRITICAL: Do NOT connect Buck 5V to L298N's onboard 5V terminal.",
  },
  {
    id: "pwr_buck_out_neg",
    category: "power",
    label: "LM2596 OUT− → Breadboard GND Bus",
    signal: "Common Ground",
    hex: "#20242c",
    awg: 18,
    from: ["lm2596", "OUT-"],
    to: ["breadboard", "4:-top"],
    note: "Regulated 5V ground rail on mini breadboard.",
  },
  {
    id: "pwr_l298n_gnd_bb",
    category: "power",
    label: "L298N GND → Breadboard GND Bus",
    signal: "Common Ground Bridge",
    hex: "#20242c",
    awg: 20,
    from: ["l298n", "GND"],
    to: ["breadboard", "7:-top"],
    note: "Ties motor driver logic ground to ESP32/sensor ground reference.",
  },
  {
    id: "pwr_bb_5v_esp32",
    category: "power",
    label: "Breadboard +5V → ESP32 VIN",
    signal: "+5.0V Regulated",
    hex: "#e62e2e",
    awg: 22,
    from: ["breadboard", "6:+top"],
    to: ["esp32", "VIN"],
    note: "Powers Main ESP32 DevKit V1 via its onboard 3.3V AMS1117 regulator.",
  },
  {
    id: "pwr_bb_gnd_esp32",
    category: "power",
    label: "Breadboard GND → ESP32 GND",
    signal: "Common Ground",
    hex: "#20242c",
    awg: 22,
    from: ["breadboard", "9:-top"],
    to: ["esp32", "GND_L"],
    note: "Main ESP32 ground connection.",
  },

  // === MAIN ESP32 -> L298N MOTOR CONTROL SIGNALS (6x DuPont) ===
  {
    id: "ctrl_ena",
    category: "motor_ctrl",
    label: "ESP32 GPIO 25 → L298N ENA",
    signal: "Left PWM (LEDC Ch 0, 1 kHz)",
    hex: "#9346e8",
    awg: 24,
    from: ["esp32", "D25"],
    to: ["l298n", "ENA"],
    note: "Remove ENA jumper cap on L298N before connecting GPIO 25.",
  },
  {
    id: "ctrl_in1",
    category: "motor_ctrl",
    label: "ESP32 GPIO 26 → L298N IN1",
    signal: "Left Motors Dir 1",
    hex: "#2979ff",
    awg: 24,
    from: ["esp32", "D26"],
    to: ["l298n", "IN1"],
    note: "HIGH/LOW pair with IN2 drives front-left & rear-left motors.",
  },
  {
    id: "ctrl_in2",
    category: "motor_ctrl",
    label: "ESP32 GPIO 27 → L298N IN2",
    signal: "Left Motors Dir 2",
    hex: "#00bcd4",
    awg: 24,
    from: ["esp32", "D27"],
    to: ["l298n", "IN2"],
    note: "Left direction control bit 2.",
  },
  {
    id: "ctrl_in3",
    category: "motor_ctrl",
    label: "ESP32 GPIO 14 → L298N IN3",
    signal: "Right Motors Dir 1",
    hex: "#22c55e",
    awg: 24,
    from: ["esp32", "D14"],
    to: ["l298n", "IN3"],
    note: "HIGH/LOW pair with IN4 drives front-right & rear-right motors.",
  },
  {
    id: "ctrl_in4",
    category: "motor_ctrl",
    label: "ESP32 GPIO 13 → L298N IN4",
    signal: "Right Motors Dir 2",
    hex: "#eab308",
    awg: 24,
    from: ["esp32", "D13"],
    to: ["l298n", "IN4"],
    note: "Right direction control bit 2.",
  },
  {
    id: "ctrl_enb",
    category: "motor_ctrl",
    label: "ESP32 GPIO 33 → L298N ENB",
    signal: "Right PWM (LEDC Ch 1, 1 kHz)",
    hex: "#f97316",
    awg: 24,
    from: ["esp32", "D33"],
    to: ["l298n", "ENB"],
    note: "Remove ENB jumper cap on L298N before connecting GPIO 33.",
  },

  // === L298N -> 4WD TT GEAR MOTORS (PARALLEL LEFT & RIGHT PAIRS) ===
  {
    id: "mot_fl_pos",
    category: "motors",
    label: "L298N OUT1 → Front-Left Motor (+)",
    signal: "Left Drive A+",
    hex: "#dc2626",
    awg: 20,
    from: ["l298n", "OUT1"],
    to: ["motor_fl", "M+"],
    note: "Front-left & rear-left TT motors wired in parallel to OUT1/OUT2.",
  },
  {
    id: "mot_fl_neg",
    category: "motors",
    label: "L298N OUT2 → Front-Left Motor (−)",
    signal: "Left Drive A−",
    hex: "#1f242c",
    awg: 20,
    from: ["l298n", "OUT2"],
    to: ["motor_fl", "M-"],
    note: "Left pair return to OUT2.",
  },
  {
    id: "mot_rl_pos",
    category: "motors",
    label: "L298N OUT1 → Rear-Left Motor (+)",
    signal: "Left Drive A+ (Parallel)",
    hex: "#dc2626",
    awg: 20,
    from: ["l298n", "OUT1"],
    to: ["motor_rl", "M+"],
    note: "Parallel splice with Front-Left motor on OUT1.",
  },
  {
    id: "mot_rl_neg",
    category: "motors",
    label: "L298N OUT2 → Rear-Left Motor (−)",
    signal: "Left Drive A− (Parallel)",
    hex: "#1f242c",
    awg: 20,
    from: ["l298n", "OUT2"],
    to: ["motor_rl", "M-"],
    note: "Parallel splice with Front-Left motor on OUT2.",
  },
  {
    id: "mot_fr_pos",
    category: "motors",
    label: "L298N OUT3 → Front-Right Motor (+)",
    signal: "Right Drive B+",
    hex: "#dc2626",
    awg: 20,
    from: ["l298n", "OUT3"],
    to: ["motor_fr", "M+"],
    note: "Front-right & rear-right TT motors wired in parallel to OUT3/OUT4.",
  },
  {
    id: "mot_fr_neg",
    category: "motors",
    label: "L298N OUT4 → Front-Right Motor (−)",
    signal: "Right Drive B−",
    hex: "#1f242c",
    awg: 20,
    from: ["l298n", "OUT4"],
    to: ["motor_fr", "M-"],
    note: "Right pair return to OUT4.",
  },
  {
    id: "mot_rr_pos",
    category: "motors",
    label: "L298N OUT3 → Rear-Right Motor (+)",
    signal: "Right Drive B+ (Parallel)",
    hex: "#dc2626",
    awg: 20,
    from: ["l298n", "OUT3"],
    to: ["motor_rr", "M+"],
    note: "Parallel splice with Front-Right motor on OUT3.",
  },
  {
    id: "mot_rr_neg",
    category: "motors",
    label: "L298N OUT4 → Rear-Right Motor (−)",
    signal: "Right Drive B− (Parallel)",
    hex: "#1f242c",
    awg: 20,
    from: ["l298n", "OUT4"],
    to: ["motor_rr", "M-"],
    note: "Parallel splice with Front-Right motor on OUT4.",
  },

  // === HC-SR04 ULTRASONIC SENSOR + 1kΩ/2kΩ VOLTAGE DIVIDER ===
  {
    id: "us_vcc",
    category: "ultrasonic",
    label: "Breadboard +5V → HC-SR04 VCC",
    signal: "+5.0V Ultrasonic Power",
    hex: "#e62e2e",
    awg: 24,
    from: ["breadboard", "12:+top"],
    to: ["hc_sr04", "VCC"],
    note: "HC-SR04 requires 5V on VCC for reliable acoustic pings.",
  },
  {
    id: "us_gnd",
    category: "ultrasonic",
    label: "Breadboard GND → HC-SR04 GND",
    signal: "Common Ground",
    hex: "#20242c",
    awg: 24,
    from: ["breadboard", "12:-top"],
    to: ["hc_sr04", "GND"],
    note: "Ultrasonic sensor ground return.",
  },
  {
    id: "us_trig",
    category: "ultrasonic",
    label: "ESP32 GPIO 5 → HC-SR04 TRIG",
    signal: "3.3V Trigger Pulse (10 µs)",
    hex: "#2563eb",
    awg: 24,
    from: ["esp32", "D5"],
    to: ["hc_sr04", "TRIG"],
    note: "3.3V ESP32 output reliably triggers the 5V HC-SR04 TRIG input directly.",
  },
  {
    id: "us_echo_to_r1k",
    category: "ultrasonic",
    label: "HC-SR04 ECHO → Breadboard Row 10 (1kΩ In)",
    signal: "5.0V Echo Pulse",
    hex: "#16a34a",
    awg: 24,
    from: ["hc_sr04", "ECHO"],
    to: ["breadboard", "10:d"],
    note: "5V ECHO enters 1kΩ resistor (Row 10 → Row 14) to protect ESP32 GPIO 19.",
  },
  {
    id: "us_div_to_gpio19",
    category: "ultrasonic",
    label: "Voltage Divider Mid (Row 14) → ESP32 GPIO 19",
    signal: "3.33V Safe Echo (1kΩ / 2kΩ Divider)",
    hex: "#22c55e",
    awg: 24,
    from: ["breadboard", "14:d"],
    to: ["esp32", "D19"],
    note: "V_out = 5V × 2kΩ / (1kΩ + 2kΩ) = 3.33V — safe for 3.3V ESP32 GPIO 19!",
  },
  {
    id: "us_r2k_to_gnd",
    category: "ultrasonic",
    label: "2kΩ Lower Leg (Row 16:b) → Breadboard GND Bus",
    signal: "Divider Ground Reference",
    hex: "#20242c",
    awg: 24,
    from: ["breadboard", "14:b"],
    to: ["breadboard", "14:-top"],
    note: "Wait: 2kΩ bridges Row 14:c to Row 14:-top? Physical resistor bridges Row 14:c → Row 18:c, and this jumper grounds Row 18:a → -top!",
    // Override exact hole so jumper goes from Row 18:a -> 18:-top!
    overrideFrom: ["breadboard", "18:a"],
    overrideTo: ["breadboard", "18:-top"],
  },

  // === SG90 PAN SERVO & AI-THINKER ESP32-CAM ===
  {
    id: "srv_sig",
    category: "servo_cam",
    label: "ESP32 GPIO 18 → SG90 Servo Signal",
    signal: "50 Hz PWM (544–2400 µs)",
    hex: "#f59e0b",
    awg: 24,
    from: ["esp32", "D18"],
    to: ["sg90", "SIG"],
    note: "Smoothly pans the combined ESP32-CAM + HC-SR04 turret (30°–150°).",
  },
  {
    id: "srv_vcc",
    category: "servo_cam",
    label: "Breadboard +5V → SG90 Servo VCC",
    signal: "+5.0V Servo Power",
    hex: "#e62e2e",
    awg: 24,
    from: ["breadboard", "15:+top"],
    to: ["sg90", "VCC"],
    note: "Powered from LM2596 5V buck converter so servo stalls don't brownout ESP32.",
  },
  {
    id: "srv_gnd",
    category: "servo_cam",
    label: "Breadboard GND → SG90 Servo GND",
    signal: "Common Ground",
    hex: "#6b4423",
    awg: 24,
    from: ["breadboard", "15:-top"],
    to: ["sg90", "GND"],
    note: "Brown servo ground wire to common GND rail.",
  },
  {
    id: "cam_5v",
    category: "servo_cam",
    label: "Breadboard +5V → ESP32-CAM 5V",
    signal: "+5.0V Camera & Hotspot Power",
    hex: "#ef3333",
    awg: 22,
    from: ["breadboard", "17:+top"],
    to: ["esp32_cam", "5V"],
    note: "Clean 5V feed prevents OV2640 + Wi-Fi SoftAP brownout resets.",
  },
  {
    id: "cam_gnd",
    category: "servo_cam",
    label: "Breadboard GND → ESP32-CAM GND",
    signal: "Common Ground",
    hex: "#20242c",
    awg: 22,
    from: ["breadboard", "17:-top"],
    to: ["esp32_cam", "GND"],
    note: "Common ground for ESP32-CAM.",
  },
];

// Normalize overrideFrom/overrideTo so every wire has clean `from` & `to`
for (const w of WIRES) {
  if (w.overrideFrom) w.from = w.overrideFrom;
  if (w.overrideTo) w.to = w.overrideTo;
}

export const MODULE_INFO = {
  esp32: {
    title: "DOIT ESP32 DevKit V1 (30-Pin)",
    role: "Main Robot Controller & UDP Client (192.168.4.2)",
    dims: "52.5 × 28.3 × 13.2 mm",
    pins: "GPIO 25/26/27/14/13/33 (L298N), GPIO 18 (Servo), GPIO 5/19 (HC-SR04), VIN, GND",
  },
  esp32_cam: {
    title: "AI-Thinker ESP32-CAM (OV2640)",
    role: "Offline Wi-Fi Hotspot (RobotCar_AI) & Dual HTTP Camera Server (:80/capture, :81/stream)",
    dims: "27.0 × 40.0 × 19.1 mm",
    pins: "5V, GND (Mounted on SG90 pan turret above HC-SR04)",
  },
  l298n: {
    title: "L298N Dual H-Bridge Motor Driver",
    role: "Drives 4WD Left & Right TT Motor Pairs",
    dims: "43.0 × 43.0 × 28.0 mm",
    pins: "12V, GND, ENA/ENB (jumpers removed), IN1–IN4, OUT1–OUT4",
  },
  lm2596: {
    title: "LM2596S DC-DC 5V Buck Converter",
    role: "Steps down 7.4–8.4V Li-ion pack to clean 5.0V logic/camera power",
    dims: "43.2 × 21.0 × 13.6 mm",
    pins: "IN+, IN− (from 18650 pack), OUT+, OUT− (to +5V / GND rails)",
  },
  hc_sr04: {
    title: "HC-SR04 Ultrasonic Distance Sensor",
    role: "Measures obstacle distance (<= 25 cm stop threshold) & scans Left/Right",
    dims: "45.0 × 26.0 × 16.5 mm",
    pins: "VCC (+5V), TRIG (GPIO 5), ECHO (via 1kΩ/2kΩ divider → GPIO 19), GND",
  },
  sg90: {
    title: "TowerPro SG90 Micro Servo + Horn",
    role: "Pans both ESP32-CAM and HC-SR04 smoothly (30°–150°)",
    dims: "22.5 × 11.8 × 29.9 mm",
    pins: "VCC (+5V), GND, Signal (GPIO 18, 50 Hz)",
  },
  battery: {
    title: "2× 18650 Li-ion Battery Pack (7.4–8.4V)",
    role: "Primary Dual-Rail Power Source",
    dims: "86.4 × 44.0 × 22.0 mm",
    pins: "BAT+ (to L298N 12V & LM2596 IN+), BAT− (Common GND)",
  },
  breadboard: {
    title: "400-Pt Breadboard + 1kΩ / 2kΩ Voltage Divider",
    role: "+5V / GND distribution & 5V→3.33V ECHO level shifter",
    dims: "83.5 × 54.5 × 9.5 mm",
    pins: "R1 = 1kΩ (Row 10e → 14e), R2 = 2kΩ (Row 14c → 18c → GND)",
  },
};
