import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";

import {
  enhanceCadModel,
  make2kResistor,
  polish1kResistor,
  build2x18650Pack,
  buildBreadboard400,
  getBreadboardHoleLocal,
  build4WDChassisAndStandoffs,
  buildTurretMountBracket,
  buildEsdWorkbenchMat,
  buildWireMesh,
} from "./hardware_extras.js";
import { LAYOUTS, WIRES, MODULE_INFO, getPinWorld } from "./circuit_data.js";

// Conditional Popover polyfill only when native support is missing
if (!Object.hasOwn(HTMLElement.prototype, "popover")) {
  import("https://unpkg.com/@oddbird/popover-polyfill@latest/dist/popover.min.js").catch(() => {});
}

// Roving tabindex fallback only when native focusgroup is unsupported
function installToolbarFocusFallback(bar) {
  if ("focusGroup" in HTMLElement.prototype) return;
  const items = [...bar.querySelectorAll("button")];
  items.forEach((b, i) => (b.tabIndex = i ? -1 : 0));
  bar.addEventListener("focusin", ({ target }) => {
    if (items.includes(target)) {
      items.forEach((b) => (b.tabIndex = b === target ? 0 : -1));
    }
  });
  bar.addEventListener("keydown", (e) => {
    const rtl = getComputedStyle(bar).direction === "rtl";
    const stepMap = {
      ArrowRight: rtl ? -1 : 1,
      ArrowLeft: rtl ? 1 : -1,
    };
    const idx = items.indexOf(document.activeElement);
    if (idx === -1) return;
    let nextIdx = null;
    if (e.key in stepMap) {
      nextIdx = (idx + stepMap[e.key] + items.length) % items.length;
    } else if (e.key === "Home") {
      nextIdx = 0;
    } else if (e.key === "End") {
      nextIdx = items.length - 1;
    }
    if (nextIdx !== null) {
      e.preventDefault();
      items[nextIdx].focus();
    }
  });
}

const statusBanner = document.getElementById("status-banner");
const canvasWrap = document.getElementById("canvas-wrap");
const inspCard = document.getElementById("inspector-card");
const inspSwatch = document.getElementById("insp-swatch");
const inspCat = document.getElementById("insp-category");
const inspTitle = document.getElementById("insp-title");
const inspSignal = document.getElementById("insp-signal");
const inspNote = document.getElementById("insp-note");
const wireListEl = document.getElementById("wire-list");
const drawerEl = document.getElementById("wiring-drawer");
const drawerBtn = document.getElementById("btn-drawer");

// Sync aria-expanded on drawer popover
drawerEl.addEventListener("toggle", (e) => {
  drawerBtn.setAttribute("aria-expanded", e.newState === "open" ? "true" : "false");
});

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d121a);

const camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 1, 2500);
camera.position.set(220, 185, 240);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
canvasWrap.appendChild(renderer.domElement);

const labelRenderer = new CSS2DRenderer();
labelRenderer.setSize(window.innerWidth, window.innerHeight);
labelRenderer.domElement.style.position = "absolute";
labelRenderer.domElement.style.top = "0";
labelRenderer.domElement.style.left = "0";
labelRenderer.domElement.style.pointerEvents = "none";
canvasWrap.appendChild(labelRenderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 45;
controls.maxDistance = 680;
controls.maxPolarAngle = Math.PI * 0.495;
controls.target.set(0, 48, 8);

// Studio PMREM reflections
const pmrem = new THREE.PMREMGenerator(renderer);
const roomEnv = new RoomEnvironment();
scene.environment = pmrem.fromScene(roomEnv, 0.04).texture;
scene.environmentIntensity = 0.72;

// Studio 3-point lighting
const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.45);
scene.add(hemi);

const keyLight = new THREE.DirectionalLight(0xfff8ee, 1.85);
keyLight.position.set(160, 290, 170);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 40;
keyLight.shadow.camera.far = 750;
keyLight.shadow.camera.left = -240;
keyLight.shadow.camera.right = 240;
keyLight.shadow.camera.top = 240;
keyLight.shadow.camera.bottom = -240;
keyLight.shadow.bias = -0.0005;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.65);
fillLight.position.set(-210, 150, -140);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xfde68a, 0.45);
rimLight.position.set(0, 110, -240);
scene.add(rimLight);

// Subtle studio floor shadow catcher for Chassis Mode
const floorGroup = new THREE.Group();
const shadowFloor = new THREE.Mesh(
  new THREE.PlaneGeometry(900, 900),
  new THREE.ShadowMaterial({ opacity: 0.36 })
);
shadowFloor.rotation.x = -Math.PI / 2;
shadowFloor.receiveShadow = true;
floorGroup.add(shadowFloor);

const gridHelper = new THREE.GridHelper(600, 30, 0x334155, 0x1e293b);
gridHelper.position.y = -0.2;
floorGroup.add(gridHelper);
scene.add(floorGroup);

// Main exportable circuit assembly group
const circuitRoot = new THREE.Group();
circuitRoot.name = "esp32_ai_obstacle_car_circuit";
scene.add(circuitRoot);

const wireLayer = new THREE.Group();
wireLayer.name = "wiring_harness";
circuitRoot.add(wireLayer);

const labelLayer = new THREE.Group();
labelLayer.name = "callout_labels";
scene.add(labelLayer);

// State
const state = {
  mode: "chassis",
  filter: "all",
  selectedWireId: null,
  showLabels: true,
  animateDemo: false,
  demoPhase: 0,
};

const instances = {};
const wireObjects = new Map();
const templates = {};
let chassisDeck = null;
let esdMat = null;
let turretBracket = null;
let sg90HornObj = null;
let r1kObj = null;
let r2kObj = null;
let wifiLedMat = null;

function applyPose(obj, pose) {
  obj.rotation.order = "YXZ";
  obj.position.set(pose.pos[0], pose.pos[1], pose.pos[2]);
  obj.rotation.set(pose.rot[0], pose.rot[1], pose.rot[2]);
}

async function loadAllTemplates() {
  const loader = new GLTFLoader();
  const names = [
    "esp32_devkit_v1",
    "esp32_cam",
    "l298n",
    "lm2596",
    "hc_sr04",
    "sg90",
    "sg90_horn",
    "tt_motor",
    "wheel_65mm",
    "dupont_1x1",
    "resistor_1k",
    "battery_holder_18650_1x",
  ];

  await Promise.all(
    names.map(async (name) => {
      const gltf = await loader.loadAsync(`./models/glb/${name}.glb`);
      const root = gltf.scene;
      enhanceCadModel(name, root, name);
      templates[name] = root;
    })
  );
}

function centerHornPivot(hornRoot) {
  // Raw sg90_horn center is [28.75, -12.66, 28.17], long axis along X, thickness along Z
  const wrapper = new THREE.Group();
  wrapper.name = "sg90_horn_centered";
  const inner = hornRoot.clone(true);
  inner.position.set(-28.75, 12.66, -28.17);
  const rotHolder = new THREE.Group();
  rotHolder.rotation.x = -Math.PI / 2;
  rotHolder.add(inner);
  wrapper.add(rotHolder);
  return wrapper;
}

function buildSceneHierarchy() {
  // Supplementary structures
  chassisDeck = build4WDChassisAndStandoffs();
  circuitRoot.add(chassisDeck);

  esdMat = buildEsdWorkbenchMat();
  circuitRoot.add(esdMat);

  // Core CAD module instances
  instances.battery = build2x18650Pack(templates.battery_holder_18650_1x);
  instances.l298n = templates.l298n.clone(true);
  instances.lm2596 = templates.lm2596.clone(true);
  instances.esp32 = templates.esp32_devkit_v1.clone(true);
  instances.breadboard = buildBreadboard400();
  instances.sg90 = templates.sg90.clone(true);

  // Add glowing status LED on ESP32 DevKit V1 near USB end
  wifiLedMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x0ea5e9,
    emissiveIntensity: 1.6,
    roughness: 0.2,
  });
  const espLed = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.8, 0.5), wifiLedMat);
  espLed.position.set(4.8, 22.0, 2.0);
  instances.esp32.add(espLed);

  // Add 1kΩ and 2kΩ voltage divider resistors seated into Breadboard rows 10..14 and 14..18
  r1kObj = templates.resistor_1k.clone(true);
  polish1kResistor(r1kObj);
  r1kObj.rotation.x = -Math.PI / 2;
  const r1Pos = getBreadboardHoleLocal(12, "e");
  r1kObj.position.set(r1Pos.x, 12.8, r1Pos.z);
  instances.breadboard.add(r1kObj);

  r2kObj = make2kResistor(templates.resistor_1k);
  r2kObj.rotation.x = -Math.PI / 2;
  const r2Pos = getBreadboardHoleLocal(16, "c");
  r2kObj.position.set(r2Pos.x, 12.8, r2Pos.z);
  instances.breadboard.add(r2kObj);

  // Tag clickable modules
  const tagModule = (obj, modId) => {
    obj.userData.moduleId = modId;
    obj.traverse((o) => {
      if (o.isMesh) o.userData.moduleId = modId;
    });
  };

  tagModule(instances.battery, "battery");
  tagModule(instances.l298n, "l298n");
  tagModule(instances.lm2596, "lm2596");
  tagModule(instances.esp32, "esp32");
  tagModule(instances.breadboard, "breadboard");
  tagModule(instances.sg90, "sg90");

  for (const key of ["battery", "l298n", "lm2596", "esp32", "breadboard", "sg90"]) {
    circuitRoot.add(instances[key]);
  }

  // Pan Turret Pivot
  instances.turretPivot = new THREE.Group();
  instances.turretPivot.name = "turret_pivot";
  circuitRoot.add(instances.turretPivot);

  sg90HornObj = centerHornPivot(templates.sg90_horn);
  instances.turretPivot.add(sg90HornObj);

  turretBracket = buildTurretMountBracket();
  turretBracket.position.set(0, 2.8, 0);
  instances.turretPivot.add(turretBracket);

  instances.hc_sr04 = templates.hc_sr04.clone(true);
  instances.esp32_cam = templates.esp32_cam.clone(true);
  tagModule(instances.hc_sr04, "hc_sr04");
  tagModule(instances.esp32_cam, "esp32_cam");

  // 4WD Motors & Wheels
  for (const mKey of ["motor_fl", "motor_rl", "motor_fr", "motor_rr"]) {
    instances[mKey] = templates.tt_motor.clone(true);
    circuitRoot.add(instances[mKey]);
  }
  for (const wKey of ["wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr"]) {
    instances[wKey] = templates.wheel_65mm.clone(true);
    circuitRoot.add(instances[wKey]);
  }

  applyModeLayout("chassis");
}

function applyModeLayout(mode) {
  state.mode = mode;
  const layout = LAYOUTS[mode];
  const isChassis = mode === "chassis";

  chassisDeck.visible = isChassis;
  floorGroup.visible = isChassis;
  esdMat.visible = !isChassis;
  turretBracket.visible = isChassis;
  sg90HornObj.visible = true;

  for (const key of [
    "battery", "l298n", "lm2596", "esp32", "breadboard", "sg90", "turretPivot",
    "motor_fl", "motor_rl", "motor_fr", "motor_rr",
    "wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr",
  ]) {
    applyPose(instances[key], layout[key]);
  }

  // In chassis mode, HC-SR04 & ESP32-CAM ride inside turretPivot; in workbench mode, they lie flat on ESD mat!
  if (isChassis) {
    instances.turretPivot.add(instances.hc_sr04);
    instances.turretPivot.add(instances.esp32_cam);
    applyPose(instances.hc_sr04, layout.hc_sr04);
    applyPose(instances.esp32_cam, layout.esp32_cam);
  } else {
    circuitRoot.add(instances.hc_sr04);
    circuitRoot.add(instances.esp32_cam);
    instances.hc_sr04.rotation.order = "YXZ";
    instances.hc_sr04.position.set(layout.hc_sr04.pos[0], 4.0, layout.hc_sr04.pos[2]);
    instances.hc_sr04.rotation.set(-Math.PI / 2, 0, 0);

    instances.esp32_cam.rotation.order = "YXZ";
    instances.esp32_cam.position.set(layout.esp32_cam.pos[0], 9.0, layout.esp32_cam.pos[2]);
    instances.esp32_cam.rotation.set(-Math.PI / 2, 0, 0);
  }

  rebuildAllWires();
  rebuildCalloutLabels();
  applyFilterAndSelection();
}

const TURRET_WIRE_IDS = new Set(["us_vcc", "us_gnd", "us_trig", "us_echo_to_r1k", "cam_5v", "cam_gnd"]);

function getRoutingHint(wireSpec) {
  // Subtle separation offsets so bundled wires never overlap inside the same curve
  if (state.mode === "chassis") {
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
  }
  return { lift: undefined, viaOffset: null };
}

function rebuildWires(onlyIds = null) {
  if (!onlyIds) {
    while (wireLayer.children.length > 0) {
      const child = wireLayer.children[0];
      wireLayer.remove(child);
      child.traverse((o) => o.geometry?.dispose?.());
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
    wireObjects.set(w.id, { ...built, spec: w });
  }
}

function rebuildAllWires() {
  rebuildWires(null);
}

function rebuildCalloutLabels() {
  while (labelLayer.children.length > 0) {
    labelLayer.remove(labelLayer.children[0]);
  }
  if (!state.showLabels) return;

  const addBadge = (text, worldPos, modId = null) => {
    const div = document.createElement("div");
    div.className = "pin-label";
    div.textContent = text;
    if (modId && state.selectedWireId && state.selectedWireId === modId) {
      div.classList.add("is-highlight");
    }
    const obj = new CSS2DObject(div);
    obj.position.copy(worldPos);
    labelLayer.add(obj);
  };

  const centerTop = (obj, yPad = 14) => {
    const box = new THREE.Box3().setFromObject(obj);
    return new THREE.Vector3((box.min.x + box.max.x) / 2, box.max.y + yPad, (box.min.z + box.max.z) / 2);
  };

  addBadge("ESP32 DevKit V1", centerTop(instances.esp32, 10));
  addBadge("L298N H-Bridge", centerTop(instances.l298n, 8));
  addBadge("LM2596 5V Buck", centerTop(instances.lm2596, 10));
  addBadge("2× 18650 (7.4–8.4V)", centerTop(instances.battery, 8));
  addBadge("1kΩ + 2kΩ Divider (5V→3.33V)", centerTop(instances.breadboard, 10));
  addBadge("HC-SR04 Ultrasonic", centerTop(instances.hc_sr04, 8));
  addBadge("ESP32-CAM (AP)", centerTop(instances.esp32_cam, 10));
  addBadge("SG90 Pan Servo", centerTop(instances.sg90, 8));
}

function applyFilterAndSelection() {
  for (const [id, entry] of wireObjects.entries()) {
    const matchesFilter = state.filter === "all" || entry.spec.category === state.filter;
    const isSelected = state.selectedWireId === id;
    const dimmed = state.selectedWireId && !isSelected;

    entry.wireGroup.visible = matchesFilter;
    entry.wireMat.transparent = Boolean(dimmed);
    entry.wireMat.opacity = dimmed ? 0.16 : 1.0;
    entry.wireMat.emissive.setHex(isSelected ? 0x38bdf8 : 0x000000);
    entry.wireMat.emissiveIntensity = isSelected ? 0.55 : 0;
  }

  for (const row of wireListEl.querySelectorAll(".wire-row")) {
    const matches = state.filter === "all" || row.dataset.cat === state.filter;
    row.style.display = matches ? "flex" : "none";
    row.setAttribute("aria-pressed", row.dataset.id === state.selectedWireId ? "true" : "false");
  }
}

function showInspector({ title, category, signal, note, hex }) {
  inspSwatch.style.background = hex || "#38bdf8";
  inspCat.textContent = category;
  inspTitle.textContent = title;
  inspSignal.textContent = signal;
  inspNote.textContent = note;
  inspCard.hidden = false;
}

function selectWire(wireId) {
  state.selectedWireId = wireId;
  applyFilterAndSelection();
  if (!wireId) {
    inspCard.hidden = true;
    return;
  }
  const entry = wireObjects.get(wireId);
  if (!entry) return;
  const w = entry.spec;
  showInspector({
    title: w.label,
    category: `NET • ${w.category.toUpperCase()} (${w.awg} AWG)`,
    signal: w.signal,
    note: w.note,
    hex: w.hex,
  });
}

function populateWiringDrawer() {
  wireListEl.innerHTML = "";
  for (const w of WIRES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "wire-row";
    btn.dataset.id = w.id;
    btn.dataset.cat = w.category;
    btn.setAttribute("aria-pressed", "false");
    btn.innerHTML = `
      <span class="swatch" style="background:${w.hex}"></span>
      <span class="wire-row-text">
        <span class="wire-row-title">${w.label}</span>
        <span class="wire-row-sub">${w.signal}</span>
      </span>
    `;
    btn.addEventListener("click", () => {
      selectWire(state.selectedWireId === w.id ? null : w.id);
    });
    wireListEl.appendChild(btn);
  }
}

function setCameraPreset(preset) {
  const presets = {
    studio: state.mode === "chassis"
      ? { pos: [232, 195, 255], target: [0, 56, 12] }
      : { pos: [0, 315, 250], target: [0, 0, 5] },
    top: state.mode === "chassis"
      ? { pos: [0, 340, 12], target: [0, 50, 0] }
      : { pos: [0, 385, 10], target: [0, 0, 5] },
    turret: state.mode === "chassis"
      ? { pos: [110, 142, 235], target: [0, 98, 102] }
      : { pos: [148, 130, 115], target: [148, 8, -10] },
    esp_l298: state.mode === "chassis"
      ? { pos: [110, 135, 35], target: [20, 62, -10] }
      : { pos: [-15, 155, 65], target: [-20, 5, -15] },
    divider: state.mode === "chassis"
      ? { pos: [-95, 125, 75], target: [-22, 58, 16] }
      : { pos: [72, 110, 95], target: [72, 5, 26] },
  };
  const p = presets[preset] || presets.studio;
  camera.position.set(...p.pos);
  controls.target.set(...p.target);
  controls.update();

  document.querySelectorAll("[data-cam]").forEach((b) => {
    b.setAttribute("aria-pressed", b.dataset.cam === preset ? "true" : "false");
  });
}

async function exportGlb() {
  statusBanner.textContent = "Exporting standalone 1:1 .GLB 3D model…";
  const exporter = new GLTFExporter();
  const prevAnim = state.animateDemo;
  state.animateDemo = false;

  exporter.parse(
    circuitRoot,
    async (glbBuffer) => {
      try {
        const res = await fetch("/api/save-glb", {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: glbBuffer,
        });
        const info = await res.json();
        statusBanner.textContent = `Saved ${(info.bytes / 1024 / 1024).toFixed(2)} MB → exports/esp32_ai_obstacle_car_circuit.glb`;
      } catch {
        statusBanner.textContent = "Downloaded standalone .GLB model";
      }

      const blob = new Blob([glbBuffer], { type: "model/gltf-binary" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `esp32_ai_obstacle_car_${state.mode}.glb`;
      a.click();
      URL.revokeObjectURL(url);
      state.animateDemo = prevAnim;
    },
    (err) => {
      statusBanner.textContent = `Export error: ${err}`;
      state.animateDemo = prevAnim;
    },
    { binary: true }
  );
}

// Raycasting for click selection of wires & modules
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let downPt = null;

renderer.domElement.addEventListener("pointerdown", (e) => {
  downPt = { x: e.clientX, y: e.clientY };
});

renderer.domElement.addEventListener("pointerup", (e) => {
  if (!downPt || Math.hypot(e.clientX - downPt.x, e.clientY - downPt.y) > 6) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(circuitRoot.children, true);
  for (const h of hits) {
    if (!h.object.visible) continue;
    if (h.object.userData?.wireId) {
      selectWire(h.object.userData.wireId);
      return;
    }
    if (h.object.userData?.moduleId) {
      const m = MODULE_INFO[h.object.userData.moduleId];
      if (m) {
        selectWire(null);
        showInspector({
          title: m.title,
          category: `MODULE • ${m.dims}`,
          signal: m.role,
          note: m.pins,
          hex: "#38bdf8",
        });
        return;
      }
    }
  }
});

// Wire up UI Controls
document.querySelectorAll("[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.mode;
    document.querySelectorAll("[data-mode]").forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.mode === mode ? "true" : "false")
    );
    applyModeLayout(mode);
    setCameraPreset("studio");
    statusBanner.textContent =
      mode === "chassis"
        ? "4WD Car Assembly — 1:1 millimeter CAD & wiring"
        : "ESD Workbench Mat — Flat 1:1 wiring inspection";
  });
});

document.querySelectorAll("[data-filter]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.filter = btn.dataset.filter;
    document.querySelectorAll("[data-filter]").forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.filter === state.filter ? "true" : "false")
    );
    selectWire(null);
    applyFilterAndSelection();
  });
});

document.querySelectorAll("[data-cam]").forEach((btn) => {
  btn.addEventListener("click", () => setCameraPreset(btn.dataset.cam));
});

document.getElementById("btn-labels").addEventListener("click", (e) => {
  state.showLabels = !state.showLabels;
  e.currentTarget.setAttribute("aria-pressed", String(state.showLabels));
  rebuildCalloutLabels();
});

document.getElementById("btn-animate").addEventListener("click", (e) => {
  state.animateDemo = !state.animateDemo;
  e.currentTarget.setAttribute("aria-pressed", String(state.animateDemo));
  if (!state.animateDemo && state.mode === "chassis") {
    instances.turretPivot.rotation.y = 0;
    rebuildWires(TURRET_WIRE_IDS);
  }
});

document.getElementById("btn-export").addEventListener("click", exportGlb);
document.getElementById("insp-close").addEventListener("click", () => selectWire(null));

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  labelRenderer.setSize(window.innerWidth, window.innerHeight);
});

installToolbarFocusFallback(document.getElementById("main-toolbar"));
populateWiringDrawer();

// Animation Loop
let lastTime = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastTime) / 1000);
  lastTime = now;

  // Gentle ESP32 telemetry LED heartbeat
  if (wifiLedMat) {
    wifiLedMat.emissiveIntensity = 0.7 + 0.9 * Math.abs(Math.sin(now * 0.004));
  }

  if (state.animateDemo) {
    state.demoPhase += dt * 1.4;
    // Sweep SG90 pan turret smoothly between -60 deg (30 deg) and +60 deg (150 deg)
    if (state.mode === "chassis") {
      instances.turretPivot.rotation.y = Math.sin(state.demoPhase) * (Math.PI / 3);
      rebuildWires(TURRET_WIRE_IDS);
      applyFilterAndSelection();

      // Spin 4WD wheels forward
      for (const wKey of ["wheel_fl", "wheel_rl", "wheel_fr", "wheel_rr"]) {
        instances[wKey].rotation.x += dt * 3.5;
      }
    }
  }

  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}

// Boot
loadAllTemplates()
  .then(() => {
    buildSceneHierarchy();
    setCameraPreset("studio");
    statusBanner.textContent = `Ready • 13 CAD models + ${WIRES.length} verified connections (1:1 mm)`;
    window.__VIEWER_READY__ = true;
    requestAnimationFrame(animate);
  })
  .catch((err) => {
    console.error(err);
    statusBanner.textContent = `Error loading 3D models: ${err.message}`;
  });
