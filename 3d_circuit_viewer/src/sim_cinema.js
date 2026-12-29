import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

import {
  enhanceCadModel,
  make2kResistor,
  polish1kResistor,
  build2x18650Pack,
  buildBreadboard400,
  getBreadboardHoleLocal,
  build4WDChassisAndStandoffs,
  buildTurretMountBracket,
  buildWireMesh,
  getStdMat,
} from "./hardware_extras.js";
import { LAYOUTS, WIRES, getPinWorld } from "./circuit_data.js";

const W = 1920;
const H = 1080;

const masterCanvas = document.getElementById("master-canvas");
const ctx = masterCanvas.getContext("2d", { alpha: false });
const btnPlay = document.getElementById("btn-play");
const btnDirector = document.getElementById("btn-director");
const scrubber = document.getElementById("scrubber");
const recStatus = document.getElementById("rec-status");

const params = new URLSearchParams(window.location.search);
const isRecordMode = params.get("record") === "1";
if (isRecordMode) document.body.classList.add("is-recording");

// Offscreen 1920x1080 WebGL2 Studio Renderer
const renderer = new THREE.WebGLRenderer({
  antialias: true,
  powerPreference: "high-performance",
  preserveDrawingBuffer: true,
});
renderer.setSize(W, H, false);
renderer.setPixelRatio(1);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.18;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.autoClear = false;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0e14);
scene.fog = new THREE.FogExp2(0x0b0e14, 0.00038);

const mainCam = new THREE.PerspectiveCamera(36, W / H, 2, 4500);
mainCam.position.set(190, 120, 210);

// Interactive orbit controls attached to visible masterCanvas
const controls = new OrbitControls(mainCam, masterCanvas);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.enabled = false; // Enabled when user toggles off Auto Director

// First-person virtual OV2640 Camera (mounted directly on panning ESP32-CAM lens)
const PIP_W = 352;
const PIP_H = 220;
const PIP_X = W - PIP_W - 44;
const PIP_Y = 38;
const ov2640Cam = new THREE.PerspectiveCamera(60, PIP_W / PIP_H, 4, 3000);

// Studio PMREM HDRI Lighting
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.78;

const hemi = new THREE.HemisphereLight(0xe2e8f0, 0x0f172a, 0.5);
scene.add(hemi);

const keyLight = new THREE.DirectionalLight(0xfff7ed, 2.1);
keyLight.position.set(220, 420, 260);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 60;
keyLight.shadow.camera.far = 1600;
keyLight.shadow.camera.left = -450;
keyLight.shadow.camera.right = 450;
keyLight.shadow.camera.top = 450;
keyLight.shadow.camera.bottom = -450;
keyLight.shadow.bias = -0.0004;
scene.add(keyLight);
scene.add(keyLight.target);

const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.72);
fillLight.position.set(-320, 200, -180);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xfde68a, 0.65);
rimLight.position.set(40, 170, -420);
scene.add(rimLight);

// Minimalist Architectural Studio Floor
function createStudioFloor() {
  const c = document.createElement("canvas");
  c.width = 1024;
  c.height = 1024;
  const g = c.getContext("2d");

  g.fillStyle = "#0d1118";
  g.fillRect(0, 0, 1024, 1024);

  // Micro-hairline 100mm reticle grid
  g.strokeStyle = "rgba(148, 163, 184, 0.075)";
  g.lineWidth = 1;
  const step = 1024 / 8;
  for (let i = 0; i <= 8; i++) {
    const p = i * step;
    g.beginPath();
    g.moveTo(p, 0);
    g.lineTo(p, 1024);
    g.stroke();
    g.beginPath();
    g.moveTo(0, p);
    g.lineTo(1024, p);
    g.stroke();
  }

  // Subtle crosshairs at intersections
  g.strokeStyle = "rgba(226, 232, 240, 0.14)";
  for (let ix = 0; ix <= 8; ix += 2) {
    for (let iy = 0; iy <= 8; iy += 2) {
      const px = ix * step;
      const py = iy * step;
      g.beginPath();
      g.moveTo(px - 6, py);
      g.lineTo(px + 6, py);
      g.moveTo(px, py - 6);
      g.lineTo(px, py + 6);
      g.stroke();
    }
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(5, 5);
  tex.anisotropy = 8;

  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(4000, 4000),
    new THREE.MeshStandardMaterial({
      map: tex,
      roughness: 0.46,
      metalness: 0.12,
    })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  return floor;
}
scene.add(createStudioFloor());

// Minimalist Designer 3D Obstacles (exact match to MuJoCo coordinates)
let trafficConeObj = null;
function buildStudioObstacles(obsSpec) {
  const group = new THREE.Group();
  group.name = "studio_obstacles";

  // 1. Traffic Cone at [0, 0, 820]
  const coneGrp = new THREE.Group();
  const cp = obsSpec.traffic_cone.pos_mm;
  coneGrp.position.set(cp[0], 0, cp[2]);

  const baseMat = new THREE.MeshStandardMaterial({ color: 0x181c23, roughness: 0.72, metalness: 0.06 });
  const orangeMat = new THREE.MeshStandardMaterial({ color: 0xf4511e, roughness: 0.32, metalness: 0.04 });
  const stripeMat = new THREE.MeshStandardMaterial({
    color: 0xf1f5f9,
    emissive: 0xe2e8f0,
    emissiveIntensity: 0.08,
    roughness: 0.22,
    metalness: 0.08,
  });

  const base = new THREE.Mesh(new THREE.CylinderGeometry(78, 82, 16, 8), baseMat);
  base.rotation.y = Math.PI / 8;
  base.position.y = 8;
  base.castShadow = true;
  base.receiveShadow = true;
  coneGrp.add(base);

  const body = new THREE.Mesh(new THREE.CylinderGeometry(18, 54, 188, 48), orangeMat);
  body.position.y = 16 + 94;
  body.castShadow = true;
  body.receiveShadow = true;
  coneGrp.add(body);

  // Upper & lower reflective collars matching exact cone taper
  const collar1 = new THREE.Mesh(new THREE.CylinderGeometry(25.2, 31.2, 28, 48), stripeMat);
  collar1.position.y = 156;
  collar1.castShadow = true;
  coneGrp.add(collar1);

  const collar2 = new THREE.Mesh(new THREE.CylinderGeometry(36.6, 42.2, 26, 48), stripeMat);
  collar2.position.y = 98;
  collar2.castShadow = true;
  coneGrp.add(collar2);

  // Subtle floor range ring around Traffic Cone showing 25 cm stop perimeter
  const perimRing = new THREE.Mesh(
    new THREE.RingGeometry(248 + 52, 251 + 52, 72),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.16, side: THREE.DoubleSide })
  );
  perimRing.rotation.x = -Math.PI / 2;
  perimRing.position.y = 0.6;
  coneGrp.add(perimRing);

  trafficConeObj = coneGrp;
  group.add(coneGrp);

  // 2. Left Industrial Crate at [225, 65, 530] (130x130x130 mm)
  const cratePos = obsSpec.left_crate.pos_mm;
  const crateGrp = new THREE.Group();
  crateGrp.position.set(cratePos[0], cratePos[1], cratePos[2]);

  const crateOuter = new THREE.Mesh(
    new THREE.BoxGeometry(130, 130, 130),
    new THREE.MeshStandardMaterial({ color: 0x222a36, roughness: 0.38, metalness: 0.36 })
  );
  crateOuter.castShadow = true;
  crateOuter.receiveShadow = true;
  crateGrp.add(crateOuter);

  const panelMat = new THREE.MeshStandardMaterial({ color: 0x151a22, roughness: 0.52, metalness: 0.16 });
  for (const [rx, ry, rz] of [[0, 0, 0], [0, Math.PI / 2, 0], [Math.PI / 2, 0, 0]]) {
    const p = new THREE.Mesh(new THREE.BoxGeometry(104, 104, 131.6), panelMat);
    p.rotation.set(rx, ry, rz);
    crateGrp.add(p);
  }
  group.add(crateGrp);

  // 3. Distant Architectural Cylinder Pillar at [280, 85, 1220]
  const barPos = obsSpec.far_barrel.pos_mm;
  const barGrp = new THREE.Group();
  barGrp.position.set(barPos[0], barPos[1], barPos[2]);
  const barMesh = new THREE.Mesh(
    new THREE.CylinderGeometry(58, 58, 170, 48),
    new THREE.MeshStandardMaterial({ color: 0x1b222d, roughness: 0.36, metalness: 0.28 })
  );
  barMesh.castShadow = true;
  barMesh.receiveShadow = true;
  barGrp.add(barMesh);

  const brassRing = new THREE.Mesh(
    new THREE.CylinderGeometry(58.8, 58.8, 6, 48),
    getStdMat("brass_standoff", { color: 0xd4a438, roughness: 0.24, metalness: 0.9 })
  );
  brassRing.position.y = 48;
  barGrp.add(brassRing);
  group.add(barGrp);

  scene.add(group);
}

// Moving 4WD Robot Car Rig
const carRig = new THREE.Group();
carRig.name = "car_rig";
scene.add(carRig);

const wireLayer = new THREE.Group();
wireLayer.name = "wiring_harness";
carRig.add(wireLayer);

const templates = {};
const instances = {};
const wireObjects = new Map();
const TURRET_WIRE_IDS = new Set(["us_vcc", "us_gnd", "us_trig", "us_echo_to_r1k", "cam_5v", "cam_gnd"]);

let acousticVizGroup = null;
let acousticArcs = [];
let rangeBeamMesh = null;
let rangeHitDisc = null;
let aiFrustumGroup = null;
let wifiLedMat = null;

function applyPose(obj, pose) {
  obj.rotation.order = "YXZ";
  obj.position.set(pose.pos[0], pose.pos[1], pose.pos[2]);
  obj.rotation.set(pose.rot[0], pose.rot[1], pose.rot[2]);
}

function centerHornPivot(hornRoot) {
  const wrapper = new THREE.Group();
  const inner = hornRoot.clone(true);
  inner.position.set(-28.75, 12.66, -28.17);
  const rotHolder = new THREE.Group();
  rotHolder.rotation.x = -Math.PI / 2;
  rotHolder.add(inner);
  wrapper.add(rotHolder);
  return wrapper;
}

async function loadTemplates() {
  const loader = new GLTFLoader();
  const names = [
    "esp32_devkit_v1", "esp32_cam", "l298n", "lm2596", "hc_sr04",
    "sg90", "sg90_horn", "tt_motor", "wheel_65mm", "dupont_1x1",
    "resistor_1k", "battery_holder_18650_1x",
  ];
  await Promise.all(
    names.map(async (n) => {
      const gltf = await loader.loadAsync(`./models/glb/${n}.glb`);
      enhanceCadModel(n, gltf.scene, n);
      templates[n] = gltf.scene;
    })
  );
}

function buildCarAssembly() {
  const layout = LAYOUTS.chassis;

  const deck = build4WDChassisAndStandoffs();
  carRig.add(deck);

  instances.battery = build2x18650Pack(templates.battery_holder_18650_1x);
  instances.l298n = templates.l298n.clone(true);
  instances.lm2596 = templates.lm2596.clone(true);
  instances.esp32 = templates.esp32_devkit_v1.clone(true);
  instances.breadboard = buildBreadboard400();
  instances.sg90 = templates.sg90.clone(true);

  wifiLedMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x0ea5e9,
    emissiveIntensity: 1.5,
    roughness: 0.2,
  });
  const espLed = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.9, 0.6), wifiLedMat);
  espLed.position.set(4.8, 22.0, 2.0);
  instances.esp32.add(espLed);

  const r1k = templates.resistor_1k.clone(true);
  polish1kResistor(r1k);
  r1k.rotation.x = -Math.PI / 2;
  const r1Pos = getBreadboardHoleLocal(12, "e");
  r1k.position.set(r1Pos.x, 12.8, r1Pos.z);
  instances.breadboard.add(r1k);

  const r2k = make2kResistor(templates.resistor_1k);
  r2k.rotation.x = -Math.PI / 2;
  const r2Pos = getBreadboardHoleLocal(16, "c");
  r2k.position.set(r2Pos.x, 12.8, r2Pos.z);
  instances.breadboard.add(r2k);

  for (const k of ["battery", "l298n", "lm2596", "esp32", "breadboard", "sg90"]) {
    applyPose(instances[k], layout[k]);
    carRig.add(instances[k]);
  }

  instances.turretPivot = new THREE.Group();
  applyPose(instances.turretPivot, layout.turretPivot);
  carRig.add(instances.turretPivot);

  instances.turretPivot.add(centerHornPivot(templates.sg90_horn));
  const bracket = buildTurretMountBracket();
  bracket.position.set(0, 2.8, 0);
  instances.turretPivot.add(bracket);

  instances.hc_sr04 = templates.hc_sr04.clone(true);
  applyPose(instances.hc_sr04, layout.hc_sr04);
  instances.turretPivot.add(instances.hc_sr04);

  instances.esp32_cam = templates.esp32_cam.clone(true);
  applyPose(instances.esp32_cam, layout.esp32_cam);
  instances.turretPivot.add(instances.esp32_cam);

  // Attach First-Person OV2640 Camera right inside the ESP32-CAM lens barrel (+Z_local)
  ov2640Cam.position.set(0, 11.6, 12.8);
  ov2640Cam.rotation.set(0, Math.PI, 0);
  instances.esp32_cam.add(ov2640Cam);

  // Subtle Ultrasonic Acoustic Wave Visualizer attached to HC-SR04 (+Z forward)
  acousticVizGroup = new THREE.Group();
  acousticVizGroup.position.set(0, 0, 13.5);
  instances.hc_sr04.add(acousticVizGroup);

  for (let i = 0; i < 3; i++) {
    const arcGeom = new THREE.RingGeometry(18, 21.5, 32, 1, -Math.PI * 0.14 - Math.PI / 2, Math.PI * 0.28);
    // theta = -PI/2 is (0, -1, 0); rotateX(-PI/2) maps (x, y, z) -> (x, z, -y) = (0, 0, +1) (+Z forward out of HC-SR04!)
    arcGeom.rotateX(-Math.PI / 2);
    const arcMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.0,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const arc = new THREE.Mesh(arcGeom, arcMat);
    acousticVizGroup.add(arc);
    acousticArcs.push(arc);
  }

  const beamGeom = new THREE.CylinderGeometry(0.45, 0.45, 1, 8);
  beamGeom.rotateX(Math.PI / 2);
  beamGeom.translate(0, 0, 0.5);
  rangeBeamMesh = new THREE.Mesh(
    beamGeom,
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.32, depthWrite: false })
  );
  acousticVizGroup.add(rangeBeamMesh);

  rangeHitDisc = new THREE.Mesh(
    new THREE.RingGeometry(4, 7.5, 24),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65, side: THREE.DoubleSide, depthWrite: false })
  );
  acousticVizGroup.add(rangeHitDisc);

  // Subtle ESP32-CAM AI Vision Frustum (visible during STOPPED_FOR_AI)
  aiFrustumGroup = new THREE.Group();
  aiFrustumGroup.position.set(0, 11.6, 11.5);
  const frustLen = 240;
  const conePyr = new THREE.ConeGeometry(95, frustLen, 4, 1, true);
  conePyr.rotateY(Math.PI / 4);
  conePyr.rotateX(-Math.PI / 2);
  conePyr.translate(0, 0, frustLen / 2);
  const frustFill = new THREE.Mesh(
    conePyr,
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.06,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  );
  const frustEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(conePyr),
    new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.35 })
  );
  aiFrustumGroup.add(frustFill, frustEdges);
  aiFrustumGroup.visible = false;
  instances.esp32_cam.add(aiFrustumGroup);

  for (const mKey of ["motor_fl", "motor_rl", "motor_fr", "motor_rr"]) {
    instances[mKey] = templates.tt_motor.clone(true);
    applyPose(instances[mKey], layout[mKey]);
    carRig.add(instances[mKey]);
  }
  for (const wKey of ["wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr"]) {
    instances[wKey] = templates.wheel_65mm.clone(true);
    applyPose(instances[wKey], layout[wKey]);
    carRig.add(instances[wKey]);
  }

  rebuildWiresLocal(null);
}

function getRoutingHint(wireSpec) {
  if (wireSpec.id.startsWith("ctrl_")) {
    const idx = ["ctrl_ena", "ctrl_in1", "ctrl_in2", "ctrl_in3", "ctrl_in4", "ctrl_enb"].indexOf(wireSpec.id);
    return { lift: 14 + idx * 2.5, viaOffset: new THREE.Vector3((idx - 2.5) * 1.6, 0, 0) };
  }
  if (wireSpec.id.startsWith("mot_fl") || wireSpec.id.startsWith("mot_rl")) {
    return { lift: -10, viaOffset: new THREE.Vector3(6, -12, 0) };
  }
  if (wireSpec.id.startsWith("mot_fr") || wireSpec.id.startsWith("mot_rr")) {
    return { lift: -10, viaOffset: new THREE.Vector3(-8, -12, 0) };
  }
  if (TURRET_WIRE_IDS.has(wireSpec.id)) {
    return { lift: 12, viaOffset: new THREE.Vector3(0, 6, -14) };
  }
  if (wireSpec.id === "us_r2k_to_gnd") {
    return { lift: 4, viaOffset: null };
  }
  return { lift: undefined, viaOffset: null };
}

/**
 * Rebuilds wires in carRig-local space by temporarily zeroing carRig transform so
 * wires attached to carRig never double-transform as the car drives & turns!
 */
function rebuildWiresLocal(onlyIds = null) {
  const savedPos = carRig.position.clone();
  const savedQuat = carRig.quaternion.clone();
  carRig.position.set(0, 0, 0);
  carRig.quaternion.identity();
  carRig.updateMatrixWorld(true);

  if (!onlyIds) {
    while (wireLayer.children.length > 0) {
      const c = wireLayer.children[0];
      wireLayer.remove(c);
      c.traverse((o) => o.geometry?.dispose?.());
    }
    wireObjects.clear();
  }

  for (const w of WIRES) {
    if (onlyIds && !onlyIds.has(w.id)) continue;
    if (wireObjects.has(w.id)) {
      const old = wireObjects.get(w.id);
      wireLayer.remove(old.wireGroup);
      old.wireGroup.traverse((o) => o.geometry?.dispose?.());
      wireObjects.delete(w.id);
    }

    const [fromMod, fromPinName] = w.from;
    const [toMod, toPinName] = w.to;
    const fromType = fromMod.startsWith("motor_") ? "tt_motor" : fromMod;
    const toType = toMod.startsWith("motor_") ? "tt_motor" : toMod;

    const fromPin = getPinWorld(instances[fromMod], fromType, fromPinName);
    const toPin = getPinWorld(instances[toMod], toType, toPinName);
    const hint = getRoutingHint(w);

    const built = buildWireMesh({
      wireSpec: { ...w, ...hint },
      fromPin,
      toPin,
      dupontTemplate: templates.dupont_1x1,
      parentGroup: wireLayer,
    });
    wireObjects.set(w.id, built);
  }

  carRig.position.copy(savedPos);
  carRig.quaternion.copy(savedQuat);
  carRig.updateMatrixWorld(true);
}

// Quintic smooth easing
function smootherstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * t * (t * (t * 6 - 15) + 10);
}

// 6-Act Cinema Camera Choreography
const camPosTarget = new THREE.Vector3();
const camLookTarget = new THREE.Vector3();

function computeDirectorCamera(frame) {
  const t = frame.t;
  const cx = frame.pos_mm[0];
  const cz = frame.pos_mm[2];

  // Shot rigs synchronized to exact MuJoCo physics transitions (1.90s, 3.93s, 6.28s, 10.88s):
  // Shot 1 (0..1.9s): Macro Low Reveal orbiting front-left 1:1 hardware
  const s1Pos = new THREE.Vector3(cx + 185 + t * 18, 118 + t * 10, cz + 185 - t * 24);
  const s1Look = new THREE.Vector3(cx + 4, 62, cz + 18);

  // Shot 2 (1.9..3.9s): Dynamic Low Tracking Dolly pacing rolling 65mm tires toward Traffic Cone
  const u2 = smootherstep(1.8, 4.0, t);
  const s2Pos = new THREE.Vector3(cx - 240 + u2 * 20, 132, cz - 55 + u2 * 30);
  const s2Look = new THREE.Vector3(cx * 0.5, 68, cz + 185);

  // Shot 3 (3.9..6.3s): Over-the-Turret AI Vision Lock framing ESP32-CAM frustum & Traffic Cone (820mm)
  const u3 = smootherstep(3.9, 6.3, t);
  const s3Pos = new THREE.Vector3(cx + 165 - u3 * 28, 176, cz - 160);
  const s3Look = new THREE.Vector3(0, 82, cz + 230);

  // Shot 4 (6.3..10.8s): Reverse & Tight Hero Front-3/4 Close-Up on Panning SG90 Turret (150° L / 30° R)
  const u4 = smootherstep(6.3, 10.8, t);
  const s4Pos = new THREE.Vector3(cx - 170 + u4 * 45, 146, cz + 250);
  const s4Look = new THREE.Vector3(cx + 12, 84, cz + 92);

  // Shot 5 (10.8..16.0s): 4WD Skid-Steer Pivot & Serene Architectural Wide Finale
  const u5 = smootherstep(10.8, 16.0, t);
  const s5Pos = new THREE.Vector3(170 + u5 * 95, 235 + u5 * 85, 340 + u5 * 140);
  const s5Look = new THREE.Vector3(cx * 0.65 - 20, 56, cz * 0.72 + 120);

  // Smooth cross-blends synchronized to exact MuJoCo state transitions
  const b12 = smootherstep(1.55, 2.20, t);
  const b23 = smootherstep(3.60, 4.25, t);
  const b34 = smootherstep(6.05, 6.75, t);
  const b45 = smootherstep(10.45, 11.20, t);

  camPosTarget.copy(s1Pos)
    .lerp(s2Pos, b12)
    .lerp(s3Pos, b23)
    .lerp(s4Pos, b34)
    .lerp(s5Pos, b45);

  camLookTarget.copy(s1Look)
    .lerp(s2Look, b12)
    .lerp(s3Look, b23)
    .lerp(s4Look, b34)
    .lerp(s5Look, b45);

  mainCam.position.copy(camPosTarget);
  mainCam.lookAt(camLookTarget);
}

let lastTurretRad = 0;

function applySimulationFrame(frame, directorAuto = true) {
  // 1. Apply MuJoCo 3D chassis rigid-body pose (subtracting 32.5mm resting axle offset)
  carRig.position.set(frame.pos_mm[0], frame.pos_mm[1] - 32.5, frame.pos_mm[2]);
  carRig.quaternion.set(
    frame.quat_xyzw[0],
    frame.quat_xyzw[1],
    frame.quat_xyzw[2],
    frame.quat_xyzw[3]
  );

  // 2. Spin all 4 65mm wheels by exact MuJoCo joint angles
  const wheelKeys = ["wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr"];
  wheelKeys.forEach((wk, i) => {
    const baseZ = wk.endsWith("fl") || wk.endsWith("rl") ? Math.PI / 2 : -Math.PI / 2;
    instances[wk].rotation.order = "YXZ";
    instances[wk].rotation.set(frame.wheels_rad[i], 0, baseZ);
  });

  // 3. Pan SG90 turret & dynamically flex attached 3D DuPont cables
  instances.turretPivot.rotation.y = frame.turret_rad;
  if (Math.abs(frame.turret_rad - lastTurretRad) > 0.0015) {
    lastTurretRad = frame.turret_rad;
    rebuildWiresLocal(TURRET_WIRE_IDS);
  }

  // 4. Keep shadow camera centered on moving car for razor-sharp shadows
  keyLight.position.set(frame.pos_mm[0] + 220, 420, frame.pos_mm[2] + 240);
  keyLight.target.position.set(frame.pos_mm[0], 30, frame.pos_mm[2] + 120);

  // 5. Update Ultrasonic Acoustic Wave Arcs & Range Beam
  const distMm = Math.min(frame.dist_cm * 10.0, 680.0);
  const isBlocked = frame.dist_cm <= 25.5;
  const isClearRight = frame.state === "SCANNING_RIGHT" && frame.dist_cm > 80;
  const beamColor = isBlocked ? 0xfb923c : isClearRight ? 0x34d399 : 0x38bdf8;

  const showAcoustic = frame.state !== "STUDIO_IDLE";
  acousticVizGroup.visible = showAcoustic;
  if (showAcoustic) {
    rangeBeamMesh.scale.set(1, 1, Math.max(15, distMm - 13.5));
    rangeBeamMesh.material.color.setHex(beamColor);

    rangeHitDisc.position.set(0, 0, Math.max(15, distMm - 13.5));
    rangeHitDisc.material.color.setHex(beamColor);
    rangeHitDisc.visible = frame.dist_cm < 180;

    acousticArcs.forEach((arc, idx) => {
      const phase = ((frame.t * 2.4 + idx / 3) % 1.0);
      const rMm = 20 + phase * Math.min(distMm, 440);
      const scale = rMm / 20.0;
      arc.scale.set(scale, 1, scale);
      arc.material.color.setHex(beamColor);
      arc.material.opacity = (1.0 - phase) * 0.44;
    });
  }

  // 6. Toggle AI Vision Frustum during STOPPED_FOR_AI
  aiFrustumGroup.visible = frame.state === "STOPPED_FOR_AI";

  // 7. Telemetry LED pulse
  if (wifiLedMat) {
    wifiLedMat.emissiveIntensity = frame.state === "STOPPED_FOR_AI"
      ? 2.2
      : 0.75 + 0.85 * Math.abs(Math.sin(frame.t * 8.0));
  }

  // 8. Camera Director
  if (directorAuto) {
    computeDirectorCamera(frame);
  } else {
    controls.update();
  }
}

// 2D Minimalist Editorial & Braun/Apple Telemetry HUD Compositor
function roundRectPath(c, x, y, w, h, r) {
  c.beginPath();
  c.roundRect(x, y, w, h, r);
}

const STATE_LABELS = {
  STUDIO_IDLE: ["01  SYSTEM READY", "#94a3b8"],
  DRIVING_FORWARD: ["02  AUTONOMOUS CRUISE", "#38bdf8"],
  STOPPED_FOR_AI: ["03  OBSTACLE <= 25 CM  •  AI VISION LOCK", "#fb923c"],
  REVERSING: ["04  CONTROLLED REVERSE", "#facc15"],
  SCANNING_LEFT: ["05  TURRET SCAN  •  LEFT 150°", "#fb923c"],
  SCANNING_RIGHT: ["05  TURRET SCAN  •  RIGHT 30°", "#34d399"],
  RECENTERING_TURRET: ["05  TURRET RE-CENTER  •  90°", "#38bdf8"],
  TURNING_RIGHT: ["06  4WD SKID-STEER PIVOT", "#a78bfa"],
  CRUISING_CLEAR: ["07  CLEAR CORRIDOR CRUISE", "#34d399"],
};

function projectConeToPip() {
  if (!trafficConeObj) return null;
  ov2640Cam.updateMatrixWorld(true);
  const pts = [
    new THREE.Vector3(0, 12, 820),
    new THREE.Vector3(0, 198, 820),
    new THREE.Vector3(-56, 85, 820),
    new THREE.Vector3(56, 85, 820),
  ];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of pts) {
    const camSpace = p.clone().applyMatrix4(ov2640Cam.matrixWorldInverse);
    if (camSpace.z > -15) return null; // Behind OV2640 camera
    p.project(ov2640Cam);
    const sx = PIP_X + ((p.x + 1) * 0.5) * PIP_W;
    const sy = PIP_Y + ((1 - p.y) * 0.5) * PIP_H;
    minX = Math.min(minX, sx);
    maxX = Math.max(maxX, sx);
    minY = Math.min(minY, sy);
    maxY = Math.max(maxY, sy);
  }
  // Clamp inside PiP bounds
  if (maxX < PIP_X + 20 || minX > PIP_X + PIP_W - 20) return null;
  return {
    x: Math.max(PIP_X + 10, minX - 10),
    y: Math.max(PIP_Y + 28, minY - 8),
    w: Math.min(PIP_X + PIP_W - 10, maxX + 10) - Math.max(PIP_X + 10, minX - 10),
    h: Math.min(PIP_Y + PIP_H - 10, maxY + 8) - Math.max(PIP_Y + 28, minY - 8),
  };
}

function drawMinimalistHud(frame, spiceData) {
  ctx.save();

  // --- A. Top-Left Minimalist Architectural Header ---
  const [stText, stColor] = STATE_LABELS[frame.state] || [frame.state, "#38bdf8"];

  roundRectPath(ctx, 44, 38, 460, 56, 12);
  ctx.fillStyle = "rgba(11, 15, 22, 0.76)";
  ctx.fill();
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.11)";
  ctx.stroke();

  // Active status indicator dot
  ctx.beginPath();
  ctx.arc(66, 66, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = stColor;
  ctx.fill();

  ctx.fillStyle = "#f8fafc";
  ctx.font = "600 13px 'Inter', 'Segoe UI', sans-serif";
  ctx.fillText("ESP32 + ESP32-CAM  //  1:1 AUTONOMOUS SIMULATION", 82, 60);

  ctx.fillStyle = stColor;
  ctx.font = "600 11.5px ui-monospace, 'Cascadia Mono', Consolas, monospace";
  ctx.fillText(stText, 82, 79);

  // --- B. Top-Right First-Person OV2640 Camera Feed Frame & AI Reticle ---
  // Mask subtle rounded frame over the WebGL scissor region
  ctx.save();
  ctx.lineWidth = 1.5;
  roundRectPath(ctx, PIP_X, PIP_Y, PIP_W, PIP_H, 10);
  ctx.strokeStyle = frame.state === "STOPPED_FOR_AI"
    ? "rgba(251, 146, 60, 0.78)"
    : "rgba(255, 255, 255, 0.18)";
  ctx.stroke();

  // Top micro-caption bar inside PiP
  ctx.fillStyle = "rgba(9, 13, 19, 0.72)";
  ctx.fillRect(PIP_X + 1, PIP_Y + 1, PIP_W - 2, 24);

  ctx.fillStyle = "#cbd5e1";
  ctx.font = "600 10.5px ui-monospace, Consolas, monospace";
  ctx.fillText("OV2640 LIVE  •  192.168.4.1:81/stream", PIP_X + 12, PIP_Y + 16.5);

  ctx.fillStyle = "#34d399";
  ctx.textAlign = "right";
  ctx.fillText("60 FPS", PIP_X + PIP_W - 12, PIP_Y + 16.5);
  ctx.textAlign = "left";

  // Subtle center optical reticle
  const pcx = PIP_X + PIP_W / 2;
  const pcy = PIP_Y + PIP_H / 2 + 8;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pcx - 8, pcy);
  ctx.lineTo(pcx + 8, pcy);
  ctx.moveTo(pcx, pcy - 8);
  ctx.lineTo(pcx, pcy + 8);
  ctx.stroke();

  // Projected 2D AI Detection Bounding Box when cone is visible & classified
  const box = projectConeToPip();
  if (box && box.w > 18 && box.h > 18 && (frame.ai_label || frame.state === "STOPPED_FOR_AI" || frame.dist_cm < 34)) {
    const locked = Boolean(frame.ai_label);
    const bCol = locked ? "#fb923c" : "rgba(56, 189, 248, 0.65)";
    ctx.strokeStyle = bCol;
    ctx.lineWidth = 1.8;
    const cLen = 10;
    // 4 crisp corner brackets
    ctx.beginPath();
    ctx.moveTo(box.x, box.y + cLen); ctx.lineTo(box.x, box.y); ctx.lineTo(box.x + cLen, box.y);
    ctx.moveTo(box.x + box.w - cLen, box.y); ctx.lineTo(box.x + box.w, box.y); ctx.lineTo(box.x + box.w, box.y + cLen);
    ctx.moveTo(box.x, box.y + box.h - cLen); ctx.lineTo(box.x, box.y + box.h); ctx.lineTo(box.x + cLen, box.y + box.h);
    ctx.moveTo(box.x + box.w - cLen, box.y + box.h); ctx.lineTo(box.x + box.w, box.y + box.h); ctx.lineTo(box.x + box.w, box.y + box.h - cLen);
    ctx.stroke();

    if (locked) {
      const tag = `${frame.ai_label}  ${(frame.ai_conf * 100).toFixed(1)}%`;
      ctx.font = "600 10.5px ui-monospace, Consolas, monospace";
      const tw = ctx.measureText(tag).width + 14;
      const tx = Math.min(PIP_X + PIP_W - tw - 6, Math.max(PIP_X + 6, box.x));
      const ty = Math.max(PIP_Y + 28, box.y - 20);
      roundRectPath(ctx, tx, ty, tw, 17, 4);
      ctx.fillStyle = "rgba(251, 146, 60, 0.92)";
      ctx.fill();
      ctx.fillStyle = "#090d14";
      ctx.fillText(tag, tx + 7, ty + 12);
    }
  }
  ctx.restore();

  // --- C. Bottom Minimalist Braun / Apple Telemetry & Real LTspice Bar ---
  const barX = 44;
  const barY = H - 96;
  const barW = W - 88;
  const barH = 60;

  roundRectPath(ctx, barX, barY, barW, barH, 14);
  ctx.fillStyle = "rgba(11, 15, 22, 0.80)";
  ctx.fill();
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.11)";
  ctx.stroke();

  const drawMetric = (x, label, value, accent = "#f8fafc") => {
    ctx.fillStyle = "#64748b";
    ctx.font = "600 10px 'Inter', sans-serif";
    ctx.fillText(label, x, barY + 22);
    ctx.fillStyle = accent;
    ctx.font = "600 15px ui-monospace, Consolas, monospace";
    ctx.fillText(value, x, barY + 44);
  };

  const rangeAccent = frame.dist_cm <= 25.5 ? "#fb923c" : "#f8fafc";
  drawMetric(barX + 24, "HC-SR04 RANGE", `${frame.dist_cm.toFixed(1)} cm`, rangeAccent);

  const scanSummary =
    frame.left_scan_cm !== null && frame.right_scan_cm !== null
      ? `L ${frame.left_scan_cm.toFixed(0)}  /  R ${frame.right_scan_cm > 180 ? "OPEN" : frame.right_scan_cm.toFixed(0) + "cm"}`
      : frame.left_scan_cm !== null
      ? `L ${frame.left_scan_cm.toFixed(0)} cm  /  R …`
      : "STANDBY";
  drawMetric(barX + 185, "SECTOR MEMORY", scanSummary, frame.right_scan_cm ? "#34d399" : "#cbd5e1");

  drawMetric(barX + 390, "SG90 TURRET", `${frame.servo_deg.toFixed(1)}°`, "#f8fafc");
  drawMetric(barX + 535, "CHASSIS SPEED", `${frame.speed_mps.toFixed(2)} m/s`, "#f8fafc");

  const [rpmL, rpmR] = frame.wheel_rpm_lr;
  drawMetric(
    barX + 695,
    "4WD WHEELS (L / R)",
    `${rpmL >= 0 ? "+" : ""}${rpmL.toFixed(0)} / ${rpmR >= 0 ? "+" : ""}${rpmR.toFixed(0)} RPM`,
    frame.state === "TURNING_RIGHT" ? "#c4b5fd" : "#f8fafc"
  );

  // Divider line before LTspice Real Solver Scope
  const scopeX = barX + 950;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.1)";
  ctx.beginPath();
  ctx.moveTo(scopeX - 24, barY + 12);
  ctx.lineTo(scopeX - 24, barY + barH - 12);
  ctx.stroke();

  // Real Native LTspice 24.1 Live Waveform Strip
  if (spiceData?.series?.length) {
    const series = spiceData.series;
    const nPts = series.length;
    // Map current 16s simulation progress smoothly across the LTspice electrical window
    const cursorIdx = Math.min(nPts - 1, Math.floor((frame.f / 959) * (nPts - 1)));
    const curSample = series[cursorIdx];

    drawMetric(scopeX, "LTSPICE 5V BUCK", `${curSample.v5v.toFixed(3)} V`, "#f8fafc");
    drawMetric(scopeX + 155, "1k/2k GPIO19 ECHO", `${(frame.dist_cm < 180 ? 3.333 : 0.0).toFixed(2)} V`, "#38bdf8");
    drawMetric(scopeX + 330, "L298N I_MOT", `${Math.max(0, curSample.imot).toFixed(2)} A`, "#fb923c");

    // Sparkline oscilloscope box on right end of bar
    const plotX = scopeX + 465;
    const plotY = barY + 11;
    const plotW = barX + barW - plotX - 20;
    const plotH = barH - 22;

    roundRectPath(ctx, plotX, plotY, plotW, plotH, 6);
    ctx.fillStyle = "rgba(6, 9, 14, 0.75)";
    ctx.fill();

    // Plot window of 120 LTspice points around cursorIdx
    const win = 120;
    const start = Math.max(0, Math.min(nPts - win, cursorIdx - Math.floor(win * 0.65)));

    const drawTrace = (getter, minV, maxV, color, width = 1.4) => {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      for (let k = 0; k < win && start + k < nPts; k++) {
        const s = series[start + k];
        const px = plotX + (k / (win - 1)) * plotW;
        const norm = (getter(s) - minV) / (maxV - minV);
        const py = plotY + plotH - 4 - Math.max(0, Math.min(1, norm)) * (plotH - 8);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    };

    drawTrace((s) => s.v5v, 4.7, 5.2, "rgba(248, 250, 252, 0.75)", 1.3);
    drawTrace((s) => s.vgpio19, -0.2, 3.8, "#38bdf8", 1.5);
    drawTrace((s) => Math.max(0, s.imot), -0.1, 2.3, "#fb923c", 1.3);
  }

  // Subtle progress hairline along very bottom of bar
  const progW = (frame.f / 959) * (barW - 24);
  ctx.fillStyle = stColor;
  ctx.fillRect(barX + 12, barY + barH - 2, progW, 1.5);

  ctx.restore();
}

function renderCompositeFrame(frame, spiceData, directorAuto = true) {
  applySimulationFrame(frame, directorAuto);

  // Pass 1: Full 1920x1080 Cinema Camera Render
  renderer.setScissorTest(true);
  renderer.setViewport(0, 0, W, H);
  renderer.setScissor(0, 0, W, H);
  renderer.clear(true, true, true);
  renderer.render(scene, mainCam);

  // Pass 2: First-Person OV2640 Lens PiP Render (WebGL Y is bottom-up!)
  const webglPipY = H - PIP_Y - PIP_H;
  instances.esp32_cam.visible = false;
  aiFrustumGroup.visible = false;
  renderer.setViewport(PIP_X, webglPipY, PIP_W, PIP_H);
  renderer.setScissor(PIP_X, webglPipY, PIP_W, PIP_H);
  renderer.clearDepth();
  renderer.render(scene, ov2640Cam);
  instances.esp32_cam.visible = true;
  aiFrustumGroup.visible = frame.state === "STOPPED_FOR_AI";
  renderer.setScissorTest(false);

  // Composite WebGL output + crisp 2D Minimalist HUD onto masterCanvas
  ctx.drawImage(renderer.domElement, 0, 0, W, H);
  drawMinimalistHud(frame, spiceData);
}

function canvasToJpegBlob(canvas, quality = 0.94) {
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
}

async function boot() {
  recStatus.textContent = "Loading 1:1 CAD + MuJoCo + LTspice…";
  const [trajRes, spiceRes] = await Promise.all([
    fetch("/simulation_demo/data/mujoco_trajectory.json"),
    fetch("/simulation_demo/data/ltspice_telemetry.json"),
    loadTemplates(),
  ]);
  const traj = await trajRes.json();
  const spice = await spiceRes.json();

  buildStudioObstacles(traj.obstacles_three_mm);
  buildCarAssembly();

  const frames = traj.frames;
  scrubber.max = String(frames.length - 1);

  if (isRecordMode) {
    const startIdx = Math.max(0, Number(params.get("start") || 0));
    if (startIdx === 0) {
      recStatus.textContent = "Clearing frame buffer…";
      await fetch("/api/sim-clear-frames", { method: "POST" });
    }

    for (let i = startIdx; i < frames.length; i++) {
      renderCompositeFrame(frames[i], spice, true);
      scrubber.value = String(i);
      const blob = await canvasToJpegBlob(masterCanvas, 0.94);
      await fetch(`/api/sim-frame?i=${String(i).padStart(4, "0")}`, {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: blob,
      });
      if (i % 15 === 0 || i === frames.length - 1) {
        recStatus.textContent = `Recording 1080p60: ${i + 1} / ${frames.length}`;
      }
    }
    recStatus.textContent = `RECORD_COMPLETE ${frames.length} frames`;
    window.__SIM_RECORD_DONE__ = true;
    return;
  }

  // Interactive 60 FPS live playback mode
  let playing = true;
  let directorAuto = true;
  let cursor = 0;
  let lastNow = performance.now();
  let accum = 0;

  recStatus.textContent = `${traj.solver.split("(")[0].trim()}  •  LTspice 24.1`;

  btnPlay.addEventListener("click", () => {
    playing = !playing;
    btnPlay.textContent = playing ? "Pause" : "Play";
    btnPlay.setAttribute("aria-pressed", String(playing));
  });

  btnDirector.addEventListener("click", () => {
    directorAuto = !directorAuto;
    controls.enabled = !directorAuto;
    if (!directorAuto) {
      controls.target.copy(camLookTarget);
      controls.update();
    }
    btnDirector.setAttribute("aria-pressed", String(directorAuto));
  });

  scrubber.addEventListener("input", () => {
    cursor = Number(scrubber.value);
    renderCompositeFrame(frames[cursor], spice, directorAuto);
  });

  function tick(now) {
    requestAnimationFrame(tick);
    const dt = Math.min(0.05, (now - lastNow) / 1000);
    lastNow = now;
    if (playing) {
      accum += dt * traj.fps;
      if (accum >= 1) {
        const step = Math.floor(accum);
        accum -= step;
        cursor = (cursor + step) % frames.length;
        scrubber.value = String(cursor);
      }
    }
    renderCompositeFrame(frames[cursor], spice, directorAuto);
  }

  window.__SIM_READY__ = true;
  requestAnimationFrame(tick);
}

boot().catch((err) => {
  console.error(err);
  recStatus.textContent = `Error: ${err.message}`;
});
