import * as THREE from "three";

// Shared PBR material factory cache
const MAT_CACHE = new Map();

export function getStdMat(key, params) {
  if (MAT_CACHE.has(key)) return MAT_CACHE.get(key);
  const m = new THREE.MeshStandardMaterial(params);
  MAT_CACHE.set(key, m);
  return m;
}

/**
 * Enhances raw STEP->GLB CAD models that lacked per-part materials in the source STEP file
 * (e.g. L298N, LM2596, HC-SR04, SG90, ESP32 DevKit V1, TT Motor) with photorealistic PBR materials.
 */
export function enhanceCadModel(id, rootGroup, baseName) {
  rootGroup.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.castShadow = true;
    obj.receiveShadow = true;
  });

  if (baseName === "esp32_devkit_v1") {
    rootGroup.traverse((obj) => {
      if (!obj.isMesh) return;
      const n = (obj.name || obj.parent?.name || "").toLowerCase();
      if (n.includes("pcb") || n.includes("fillet")) {
        obj.material = getStdMat("esp32_pcb", { color: 0x161c22, roughness: 0.42, metalness: 0.08 });
      } else if (n.includes("wroom32_pcb")) {
        obj.material = getStdMat("wroom_pcb", { color: 0x0f171e, roughness: 0.48, metalness: 0.1 });
      } else if (n.includes("shield")) {
        obj.material = getStdMat("nickel_shield", { color: 0xd0d5dc, roughness: 0.25, metalness: 0.88 });
      } else if (n.includes("microusb")) {
        obj.material = getStdMat("chrome_usb", { color: 0xe3e7ec, roughness: 0.18, metalness: 0.94 });
      } else if (n.includes("housing")) {
        obj.material = getStdMat("black_plastic", { color: 0x1a1c20, roughness: 0.65, metalness: 0.04 });
      } else if (n.includes("pin")) {
        obj.material = getStdMat("gold_pin", { color: 0xe0b24a, roughness: 0.24, metalness: 0.9 });
      } else if (n.includes("button")) {
        obj.material = getStdMat("tact_btn", { color: 0xc8ccd2, roughness: 0.3, metalness: 0.82 });
      } else if (n.includes("ic") || n.includes("regulator")) {
        obj.material = getStdMat("ic_epoxy", { color: 0x1e2024, roughness: 0.55, metalness: 0.05 });
      }
    });
  } else if (baseName === "l298n") {
    rootGroup.traverse((obj) => {
      if (!obj.isMesh) return;
      const n = (obj.name || obj.parent?.name || "").toLowerCase();
      // Remove ENA & ENB jumper caps as required by PWM control wiring!
      if (n.includes("jumper_ena") || n.includes("jumper_enb")) {
        obj.visible = false;
        return;
      }
      if (n === "pcb") {
        obj.material = getStdMat("l298_red_pcb", { color: 0xb61b21, roughness: 0.34, metalness: 0.08 });
      } else if (n.includes("heatsink_screw") || n.includes("tab")) {
        obj.material = getStdMat("steel_bright", { color: 0xd5dae0, roughness: 0.24, metalness: 0.9 });
      } else if (n.includes("heatsink")) {
        obj.material = getStdMat("anodized_alu", { color: 0xbec5cd, roughness: 0.32, metalness: 0.86 });
      } else if (n.includes("tb_")) {
        obj.material = getStdMat("blue_terminal", { color: 0x1659a8, roughness: 0.45, metalness: 0.05 });
      } else if (n.includes("part_21") || n.includes("part_22") || n.includes("part_23") ||
                 n.includes("part_25") || n.includes("part_26") || n.includes("part_28") || n.includes("part_29")) {
        obj.material = getStdMat("screw_zinc", { color: 0xd6dbe0, roughness: 0.22, metalness: 0.92 });
      } else if (n.includes("_base")) {
        obj.material = getStdMat("black_plastic", { color: 0x1a1c20, roughness: 0.65, metalness: 0.04 });
      } else if (n.includes("part_31") || n.includes("part_32") || n.includes("part_33") ||
                 n.includes("part_34") || n.includes("part_35") || n.includes("part_36") ||
                 n.includes("pins") || n.includes("part_44") || n.includes("part_45") || n.includes("lead")) {
        obj.material = getStdMat("gold_pin", { color: 0xdfb14c, roughness: 0.26, metalness: 0.88 });
      } else if (n.includes("jumper")) {
        obj.material = getStdMat("black_plastic", { color: 0x1b1d22, roughness: 0.6, metalness: 0.05 });
      } else if (n.includes("c_220uf_1_top") || n.includes("c_220uf_2_top")) {
        obj.material = getStdMat("cap_alu_top", { color: 0xd4d9df, roughness: 0.22, metalness: 0.9 });
      } else if (n.includes("c_220uf")) {
        obj.material = getStdMat("cap_sleeve", { color: 0x171a20, roughness: 0.4, metalness: 0.08 });
      } else if (n.includes("led_power")) {
        obj.material = getStdMat("led_red_glow", {
          color: 0xff2222,
          emissive: 0xff1e1e,
          emissiveIntensity: 1.4,
          roughness: 0.2,
          metalness: 0.05,
        });
      } else if (n.includes("band")) {
        obj.material = getStdMat("diode_band", { color: 0xb8bec6, roughness: 0.35, metalness: 0.4 });
      } else if (n.includes("l298n") || n.includes("u_78m05") || n.startsWith("d_")) {
        obj.material = getStdMat("ic_epoxy", { color: 0x1d1f23, roughness: 0.54, metalness: 0.06 });
      } else {
        obj.material = getStdMat("silver_solder", { color: 0xc2c8ce, roughness: 0.3, metalness: 0.84 });
      }
    });
  } else if (baseName === "lm2596") {
    rootGroup.traverse((obj) => {
      if (!obj.isMesh) return;
      const n = (obj.name || obj.parent?.name || "").toLowerCase();
      if (n === "part_0") {
        obj.material = getStdMat("buck_blue_pcb", { color: 0x0b4c8c, roughness: 0.35, metalness: 0.08 });
      } else if (["part_1", "part_2", "part_3", "part_4", "part_5", "part_6"].includes(n)) {
        obj.material = getStdMat("gold_pad", { color: 0xe3b84d, roughness: 0.25, metalness: 0.9 });
      } else if (n === "part_17") {
        obj.material = getStdMat("bourns_blue", { color: 0x1465b8, roughness: 0.45, metalness: 0.05 });
      } else if (n === "part_15" || n === "part_16") {
        obj.material = getStdMat("cap_alu_can", { color: 0xcfd5dc, roughness: 0.24, metalness: 0.88 });
      } else if (n === "part_14") {
        obj.material = getStdMat("inductor_ferrite", { color: 0x262930, roughness: 0.55, metalness: 0.12 });
      } else if (n === "part_7" || n === "part_18") {
        obj.material = getStdMat("ic_epoxy", { color: 0x1c1e22, roughness: 0.55, metalness: 0.06 });
      } else {
        obj.material = getStdMat("silver_solder", { color: 0xd0d5dc, roughness: 0.25, metalness: 0.88 });
      }
    });
  } else if (baseName === "hc_sr04") {
    // Vertex-color single-mesh HC-SR04: blue PCB vs silver ultrasonic barrels/crystal vs gold/silver pins
    rootGroup.traverse((obj) => {
      if (!obj.isMesh) return;
      const geom = obj.geometry;
      const pos = geom.getAttribute("position");
      const colors = new Float32Array(pos.count * 3);
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const y = pos.getY(i);
        const z = pos.getZ(i);
        let r = 0.06, g = 0.36, b = 0.74; // Classic HC-SR04 blue PCB
        if (z > 2.05) {
          // Front side: two silver transducer barrels (protruding past PCB Z=0..2.0) + crystal
          r = 0.78; g = 0.81; b = 0.85;
          // Dark acoustic grille recess inside front tip of transducers
          if (z > 12.0 && (Math.hypot(x - 13, y) < 6.8 || Math.hypot(x + 13, y) < 6.8)) {
            r = 0.14; g = 0.16; b = 0.19;
          }
        } else if (y < -10.1) {
          // 4-pin right-angle header at bottom
          if (y < -11.5) {
            r = 0.85; g = 0.72; b = 0.30; // Gold/silver pins
          } else {
            r = 0.12; g = 0.13; b = 0.15; // Black header shroud
          }
        } else if (z < -1.7) {
          // Rear ICs (MAX232 / LM324 / microcontroller)
          r = 0.13; g = 0.14; b = 0.17;
        }
        colors[i * 3] = r;
        colors[i * 3 + 1] = g;
        colors[i * 3 + 2] = b;
      }
      geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      obj.material = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.34,
        metalness: 0.22,
      });
    });
  } else if (baseName === "sg90") {
    // Translucent TowerPro blue body + white splined gear shaft + black mounting ears tint
    rootGroup.traverse((obj) => {
      if (!obj.isMesh) return;
      const geom = obj.geometry;
      const pos = geom.getAttribute("position");
      const colors = new Float32Array(pos.count * 3);
      for (let i = 0; i < pos.count; i++) {
        const z = pos.getZ(i);
        let r = 0.10, g = 0.43, b = 0.86; // TowerPro SG90 Blue
        if (z > 25.8) {
          r = 0.94; g = 0.95; b = 0.97; // White nylon output spline
        }
        colors[i * 3] = r;
        colors[i * 3 + 1] = g;
        colors[i * 3 + 2] = b;
      }
      geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      obj.material = new THREE.MeshPhysicalMaterial({
        vertexColors: true,
        roughness: 0.24,
        metalness: 0.04,
        transmission: 0.18,
        thickness: 4,
        transparent: true,
        opacity: 0.92,
      });
    });
  } else if (baseName === "sg90_horn") {
    rootGroup.traverse((obj) => {
      if (!obj.isMesh) return;
      obj.material = getStdMat("nylon_white", { color: 0xf2f3f5, roughness: 0.42, metalness: 0.02 });
    });
  } else if (baseName === "tt_motor") {
    rootGroup.traverse((obj) => {
      if (!obj.isMesh) return;
      const n = (obj.name || obj.parent?.name || "").toLowerCase();
      if (n.includes("yellow")) {
        obj.material = getStdMat("tt_yellow", { color: 0xf5c418, roughness: 0.38, metalness: 0.04 });
      } else if (n.includes("white")) {
        obj.material = getStdMat("nylon_white", { color: 0xf4f5f6, roughness: 0.42, metalness: 0.02 });
      } else if (n.includes("metal") || n.includes("axis")) {
        obj.material = getStdMat("brushed_steel", { color: 0xcbd0d6, roughness: 0.28, metalness: 0.88 });
      } else if (n.includes("plastic")) {
        obj.material = getStdMat("black_plastic", { color: 0x1c1e22, roughness: 0.62, metalness: 0.05 });
      } else if (n.includes("transparent")) {
        obj.material = getStdMat("tt_strap", { color: 0xc2c8d0, roughness: 0.35, metalness: 0.6 });
      }
    });
  } else if (baseName === "esp32_cam") {
    rootGroup.traverse((obj) => {
      if (!obj.isMesh) return;
      // Brighten dark matte areas slightly and keep gold SD cage & camera lens glossy
      const mat = obj.material;
      if (mat && mat.color) {
        const c = mat.color;
        if (c.r > 0.7 && c.g > 0.9 && c.b < 0.2) {
          // Onboard Flash LED lens
          obj.material = getStdMat("cam_flash_led", {
            color: 0xffe670,
            emissive: 0xffd240,
            emissiveIntensity: 0.15,
            roughness: 0.18,
            metalness: 0.05,
          });
        }
      }
    });
  }
}

/**
 * Recolors a cloned 1kΩ resistor GLB's 1st band from Brown -> Red to create an authentic 2kΩ resistor (Red-Black-Red-Gold).
 */
export function make2kResistor(resistorTemplate) {
  const clone = resistorTemplate.clone(true);
  clone.traverse((obj) => {
    if (!obj.isMesh) return;
    const n = (obj.name || obj.parent?.name || "").toLowerCase();
    if (n.includes("ring-1")) {
      obj.material = getStdMat("res_band_red", { color: 0xd61919, roughness: 0.35, metalness: 0.04 });
    } else if (n.includes("ring-4")) {
      obj.material = getStdMat("res_band_gold", { color: 0xd8a838, roughness: 0.26, metalness: 0.82 });
    } else if (n.includes("pins")) {
      obj.material = getStdMat("tinned_lead", { color: 0xd0d5dc, roughness: 0.22, metalness: 0.9 });
    }
  });
  return clone;
}

export function polish1kResistor(resistorMesh) {
  resistorMesh.traverse((obj) => {
    if (!obj.isMesh) return;
    const n = (obj.name || obj.parent?.name || "").toLowerCase();
    if (n.includes("ring-4")) {
      obj.material = getStdMat("res_band_gold", { color: 0xd8a838, roughness: 0.26, metalness: 0.82 });
    } else if (n.includes("pins")) {
      obj.material = getStdMat("tinned_lead", { color: 0xd0d5dc, roughness: 0.22, metalness: 0.9 });
    }
  });
}

/**
 * Creates a realistic 18650 Li-ion cylindrical cell (Ø18.3 mm x 65 mm) with CanvasTexture wrap.
 */
export function create18650Cell(index = 0) {
  const group = new THREE.Group();
  group.name = `li_ion_18650_${index}`;

  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext("2d");

  // Samsung INR18650-25R emerald green / deep blue wrap gradient
  const grad = ctx.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0, index === 0 ? "#128c62" : "#12855d");
  grad.addColorStop(0.5, "#19a876");
  grad.addColorStop(1, "#0f7551");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 256);

  // Spec markings
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.font = "bold 26px monospace";
  ctx.fillText("INR18650-25R  3.7V  2500mAh", 46, 108);
  ctx.font = "bold 18px sans-serif";
  ctx.fillStyle = "rgba(230,255,244,0.82)";
  ctx.fillText("HIGH-DRAIN LI-ION RECHARGEABLE CELL  (9.25Wh)", 46, 142);

  // Polarity symbols
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 36px monospace";
  ctx.fillText("+", 462, 136);
  ctx.fillText("−", 18, 136);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;

  // Body cylinder along X axis (length 64.5 mm, radius 9.15 mm)
  const bodyGeom = new THREE.CylinderGeometry(9.15, 9.15, 62.5, 36);
  bodyGeom.rotateZ(Math.PI / 2);
  const bodyMat = new THREE.MeshStandardMaterial({
    map: tex,
    roughness: 0.28,
    metalness: 0.14,
  });
  const body = new THREE.Mesh(bodyGeom, bodyMat);
  body.castShadow = true;
  body.receiveShadow = true;
  group.add(body);

  // White insulating ring at + end
  const ringGeom = new THREE.CylinderGeometry(8.9, 8.9, 1.4, 32);
  ringGeom.rotateZ(Math.PI / 2);
  const ring = new THREE.Mesh(ringGeom, getStdMat("pvc_white", { color: 0xf4f5f7, roughness: 0.4, metalness: 0.02 }));
  ring.position.x = 31.2;
  group.add(ring);

  // Nickel button-top (+) cap
  const capGeom = new THREE.CylinderGeometry(4.2, 4.5, 2.2, 24);
  capGeom.rotateZ(Math.PI / 2);
  const cap = new THREE.Mesh(capGeom, getStdMat("nickel_cap", { color: 0xdce0e5, roughness: 0.18, metalness: 0.94 }));
  cap.position.x = 32.3;
  group.add(cap);

  // Nickel negative (-) base plate
  const negGeom = new THREE.CylinderGeometry(8.6, 8.6, 1.2, 28);
  negGeom.rotateZ(Math.PI / 2);
  const neg = new THREE.Mesh(negGeom, getStdMat("nickel_cap", { color: 0xdce0e5, roughness: 0.22, metalness: 0.92 }));
  neg.position.x = -31.7;
  group.add(neg);

  return group;
}

/**
 * Creates a complete 2x 18650 Battery Pack using two real downloaded KiCad 18650 holders + 2x realistic cells + series busbar.
 * Local coordinates: center at (0,0,0), bottom at Y=0, length along X (~86mm), width along Z (~43mm), height ~22mm.
 * Terminals: BAT+ at (+43, 9, +10.5), BAT- at (-43, 9, +10.5) or end leads.
 */
export function build2x18650Pack(holder1xTemplate) {
  const pack = new THREE.Group();
  pack.name = "battery_pack_2x18650";

  // Sleek matte-black carrier base connecting the two 18650 holders side-by-side
  const baseGeom = new THREE.BoxGeometry(84, 2.4, 44);
  const baseMat = getStdMat("abs_black_matte", { color: 0x16181c, roughness: 0.62, metalness: 0.05 });
  const base = new THREE.Mesh(baseGeom, baseMat);
  base.position.y = 1.2;
  base.castShadow = true;
  base.receiveShadow = true;
  pack.add(base);

  const offsetsZ = [-10.8, 10.8];
  offsetsZ.forEach((zOff, idx) => {
    const holder = holder1xTemplate.clone(true);
    // KiCad holder has length along X (-43.2..43.2), width Y (-10.3..10.3), height Z (-3.5..16.3)
    holder.rotation.x = -Math.PI / 2;
    if (idx === 1) holder.rotation.z = Math.PI; // Series orientation (+ and - opposite ends)
    holder.position.set(0, 2.4, zOff);
    holder.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = true;
      o.receiveShadow = true;
      if (o.material?.color && o.material.color.r < 0.08) {
        o.material = getStdMat("holder_black", { color: 0x1c1e24, roughness: 0.58, metalness: 0.04 });
      } else {
        o.material = getStdMat("brass_contact", { color: 0xd4a848, roughness: 0.26, metalness: 0.9 });
      }
    });
    pack.add(holder);

    const cell = create18650Cell(idx);
    if (idx === 1) cell.rotation.y = Math.PI;
    cell.position.set(0, 12.2, zOff);
    pack.add(cell);
  });

  // Series copper-nickel strap at -X end bridging cell 0 (-) to cell 1 (+)
  const strapGeom = new THREE.BoxGeometry(2.2, 6, 24);
  const strap = new THREE.Mesh(strapGeom, getStdMat("nickel_cap", { color: 0xdce0e5, roughness: 0.22, metalness: 0.92 }));
  strap.position.set(-41.5, 11.5, 0);
  pack.add(strap);

  // Red (+) & Black (-) exit strain-relief grommets at +X end
  const grommetRed = new THREE.Mesh(
    new THREE.CylinderGeometry(1.8, 1.8, 4, 16),
    getStdMat("wire_red_grommet", { color: 0xd92525, roughness: 0.45 })
  );
  grommetRed.rotation.z = Math.PI / 2;
  grommetRed.position.set(42.5, 10, -10.8);
  pack.add(grommetRed);

  const grommetBlk = new THREE.Mesh(
    new THREE.CylinderGeometry(1.8, 1.8, 4, 16),
    getStdMat("wire_blk_grommet", { color: 0x181a1f, roughness: 0.45 })
  );
  grommetBlk.rotation.z = Math.PI / 2;
  grommetBlk.position.set(42.5, 10, 10.8);
  pack.add(grommetBlk);

  return pack;
}

/**
 * Creates a true 1:1 400-point Half-Size Solderless Breadboard (83.5 x 9.5 x 54.5 mm).
 * Origin at center XZ, bottom at Y = 0, top surface at Y = 9.5 mm.
 * Rows 1..30 along X (-36.83 to +36.83 mm, 2.54mm pitch).
 */
export function buildBreadboard400() {
  const group = new THREE.Group();
  group.name = "breadboard_400";
  const W = 83.5;
  const H = 9.5;
  const D = 54.5;

  // High-res top surface CanvasTexture (400 tie-point sockets, power rail stripes, labels)
  const canvas = document.createElement("canvas");
  canvas.width = 1024;
  canvas.height = 668;
  const ctx = canvas.getContext("2d");

  // Ivory ABS plastic
  ctx.fillStyle = "#f1efe8";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Subtle plastic grain & center DIP channel shadow
  ctx.fillStyle = "#e3e0d6";
  ctx.fillRect(0, canvas.height * 0.47, canvas.width, canvas.height * 0.06);
  ctx.strokeStyle = "rgba(0,0,0,0.08)";
  ctx.lineWidth = 2;
  ctx.strokeRect(4, 4, canvas.width - 8, canvas.height - 8);

  const mmToPxX = (xMm) => ((xMm + W / 2) / W) * canvas.width;
  const mmToPxZ = (zMm) => ((zMm + D / 2) / D) * canvas.height;

  // Top power rails (-Z: +5V red stripe, GND blue stripe) & Bottom power rails (+Z)
  const drawStripe = (zMm, color, label) => {
    const py = mmToPxZ(zMm);
    ctx.fillStyle = color;
    ctx.fillRect(mmToPxX(-38.5), py - 2.5, mmToPxX(38.5) - mmToPxX(-38.5), 5);
    ctx.font = "bold 20px monospace";
    ctx.fillText(label, mmToPxX(-40.6), py + 6);
    ctx.fillText(label, mmToPxX(39.1), py + 6);
  };
  drawStripe(-24.8, "#d92b2b", "+");
  drawStripe(-18.2, "#1f6fd9", "−");
  drawStripe(18.2, "#d92b2b", "+");
  drawStripe(24.8, "#1f6fd9", "−");

  // Draw recessed dark tie-point holes (with tiny metallic spring clip hint)
  const drawHole = (xMm, zMm) => {
    const px = mmToPxX(xMm);
    const pz = mmToPxZ(zMm);
    ctx.fillStyle = "#c8c4b8";
    ctx.fillRect(px - 6.5, pz - 6.5, 13, 13);
    ctx.fillStyle = "#17181b";
    ctx.fillRect(px - 4.5, pz - 4.5, 9, 9);
    ctx.fillStyle = "#6c727d";
    ctx.fillRect(px - 2, pz - 1, 4, 2);
  };

  // Power rail holes: 5 groups of 5 holes = 25 holes per rail (2.54mm pitch with 5.08mm gap every 5)
  const railXs = [];
  for (let g = 0; g < 5; g++) {
    for (let k = 0; k < 5; k++) {
      const idx = g * 6 + k; // 29 steps total -> -35.56 to +35.56
      railXs.push((idx - 14) * 2.54);
    }
  }
  for (const rx of railXs) {
    drawHole(rx, -22.86);
    drawHole(rx, -20.32);
    drawHole(rx, 20.32);
    drawHole(rx, 22.86);
  }

  // Main terminal strips: 30 rows x 10 columns (a-e, f-j)
  const colZsTop = [-13.97, -11.43, -8.89, -6.35, -3.81]; // j, i, h, g, f
  const colZsBot = [3.81, 6.35, 8.89, 11.43, 13.97];     // e, d, c, b, a
  for (let r = 0; r < 30; r++) {
    const rx = (r - 14.5) * 2.54;
    for (const cz of colZsTop) drawHole(rx, cz);
    for (const cz of colZsBot) drawHole(rx, cz);
  }

  // Row numbers (1, 5, 10, 15, 20, 25, 30) & column letters
  ctx.fillStyle = "#4d4b44";
  ctx.font = "bold 13px monospace";
  ctx.textAlign = "center";
  for (const rNum of [1, 5, 10, 15, 20, 25, 30]) {
    const rx = (rNum - 1 - 14.5) * 2.54;
    ctx.fillText(String(rNum), mmToPxX(rx), mmToPxZ(-16.1));
    ctx.fillText(String(rNum), mmToPxX(rx), mmToPxZ(16.8));
  }
  const letters = ["j", "i", "h", "g", "f", "e", "d", "c", "b", "a"];
  const letterZs = [...colZsTop, ...colZsBot];
  ctx.font = "bold 12px monospace";
  letters.forEach((ch, idx) => {
    ctx.fillText(ch, mmToPxX(-39.6), mmToPxZ(letterZs[idx]) + 4);
    ctx.fillText(ch, mmToPxX(39.6), mmToPxZ(letterZs[idx]) + 4);
  });

  const topTex = new THREE.CanvasTexture(canvas);
  topTex.colorSpace = THREE.SRGBColorSpace;
  topTex.anisotropy = 8;

  const sideMat = getStdMat("bb_ivory_side", { color: 0xe6e3da, roughness: 0.48, metalness: 0.02 });
  const topMat = new THREE.MeshStandardMaterial({ map: topTex, roughness: 0.44, metalness: 0.02 });
  const botMat = getStdMat("bb_foam_pad", { color: 0xdad6ca, roughness: 0.78 });

  const body = new THREE.Mesh(
    new THREE.BoxGeometry(W, H, D),
    [sideMat, sideMat, topMat, botMat, sideMat, sideMat]
  );
  body.position.y = H / 2;
  body.castShadow = true;
  body.receiveShadow = true;
  group.add(body);

  // Subtle interlocking side tabs on +/- Z edges
  for (const xTab of [-22, 22]) {
    const tab = new THREE.Mesh(new THREE.BoxGeometry(5.5, 6.5, 2.0), sideMat);
    tab.position.set(xTab, 3.6, D / 2 + 0.9);
    group.add(tab);
  }

  return group;
}

/**
 * Exact local (x, y, z) on the 400-pt breadboard top surface (Y = 9.5 mm).
 * col: 'a'..'j', or '+top', '-top', '+bot', '-bot'; row: 1..30 (or 1..25 for rails)
 */
export function getBreadboardHoleLocal(row, col) {
  const zMap = {
    j: -13.97, i: -11.43, h: -8.89, g: -6.35, f: -3.81,
    e: 3.81, d: 6.35, c: 8.89, b: 11.43, a: 13.97,
    "+top": -22.86, "-top": -20.32,
    "+bot": 20.32, "-bot": 22.86,
  };
  if (col.includes("top") || col.includes("bot")) {
    const g = Math.floor((row - 1) / 5);
    const k = (row - 1) % 5;
    const idx = g * 6 + k;
    return new THREE.Vector3((idx - 14) * 2.54, 9.5, zMap[col]);
  }
  return new THREE.Vector3((row - 1 - 14.5) * 2.54, 9.5, zMap[col]);
}

/**
 * Creates a realistic laser-cut smoked acrylic 4WD robot chassis deck + M3 brass standoffs + motor T-brackets.
 * Car drives toward +Z (front nose at +122 mm, rear at -122 mm).
 * Ground is Y = 0; 65mm wheel axle is Y = 32.5 mm; TT motor top is Y = 43.75 mm.
 * Deck bottom sits at Y = 44.5 mm and top surface at Y = 47.5 mm.
 */
export function build4WDChassisAndStandoffs() {
  const group = new THREE.Group();
  group.name = "chassis_4wd_acrylic";

  // 2D laser-cut chassis silhouette in XZ plane (extruded 3 mm thick)
  const shape = new THREE.Shape();
  // Perimeter (half-width 74mm, half-length 120mm, with wheel-arch cutouts at front & rear)
  shape.moveTo(-54, -120);
  shape.lineTo(54, -120);
  shape.lineTo(66, -110);
  shape.lineTo(66, -98);
  shape.lineTo(50, -98);   // Rear-right wheel cutout
  shape.lineTo(50, -44);
  shape.lineTo(74, -44);
  shape.lineTo(74, 44);
  shape.lineTo(50, 44);    // Front-right wheel cutout
  shape.lineTo(50, 98);
  shape.lineTo(66, 98);
  shape.lineTo(66, 110);
  shape.lineTo(48, 122);   // Tapered front nose for SG90 turret
  shape.lineTo(-48, 122);
  shape.lineTo(-66, 110);
  shape.lineTo(-66, 98);
  shape.lineTo(-50, 98);   // Front-left wheel cutout
  shape.lineTo(-50, 44);
  shape.lineTo(-74, 44);
  shape.lineTo(-74, -44);
  shape.lineTo(-50, -44);
  shape.lineTo(-50, -98);  // Rear-left wheel cutout
  shape.lineTo(-66, -98);
  shape.lineTo(-66, -110);
  shape.closePath();

  // Cable routing slots cut through the acrylic deck
  const addSlot = (cx, cy, w, h) => {
    const hole = new THREE.Path();
    hole.moveTo(cx - w / 2, cy - h / 2);
    hole.lineTo(cx + w / 2, cy - h / 2);
    hole.lineTo(cx + w / 2, cy + h / 2);
    hole.lineTo(cx - w / 2, cy + h / 2);
    hole.closePath();
    shape.holes.push(hole);
  };
  addSlot(-36, -65, 14, 7);
  addSlot(36, -65, 14, 7);
  addSlot(-36, 65, 14, 7);
  addSlot(36, 65, 14, 7);
  addSlot(0, 88, 22, 8); // Front servo/sensor wire pass-through

  const extrudeGeom = new THREE.ExtrudeGeometry(shape, {
    depth: 3.0,
    bevelEnabled: true,
    bevelThickness: 0.35,
    bevelSize: 0.35,
    bevelSegments: 2,
  });
  extrudeGeom.rotateX(Math.PI / 2);
  const acrylicMat = new THREE.MeshPhysicalMaterial({
    color: 0x1e2834,
    roughness: 0.14,
    metalness: 0.06,
    transmission: 0.56,
    thickness: 3.2,
    ior: 1.49,
    transparent: true,
    opacity: 0.88,
  });
  const deck = new THREE.Mesh(extrudeGeom, acrylicMat);
  deck.position.y = 47.5;
  deck.castShadow = true;
  deck.receiveShadow = true;
  group.add(deck);

  // Brass M3 hex standoffs + stainless M3 screws under key boards
  const brassMat = getStdMat("brass_standoff", { color: 0xd4a438, roughness: 0.25, metalness: 0.9 });
  const steelMat = getStdMat("steel_screw", { color: 0xd8dde4, roughness: 0.2, metalness: 0.92 });
  const addStandoff = (x, z, height = 8, yBase = 47.5) => {
    const hex = new THREE.Mesh(new THREE.CylinderGeometry(2.4, 2.4, height, 6), brassMat);
    hex.position.set(x, yBase + height / 2, z);
    hex.castShadow = true;
    group.add(hex);

    const screw = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 2.2, 1.8, 16), steelMat);
    screw.position.set(x, yBase + height + 2.2, z);
    group.add(screw);
  };

  // Standoffs under L298N (PCB corners centered around X=+25.5, Z=-45.5)
  for (const [dx, dz] of [[-18.5, -18.5], [18.5, -18.5], [-18.5, 18.5], [18.5, 18.5]]) {
    addStandoff(25.5 + dx, -45.5 + dz, 7);
  }
  // Standoffs under LM2596 (centered around X=-24.4, Z=-44.5)
  for (const [dx, dz] of [[-18.5, -7.5], [18.5, 7.5]]) {
    addStandoff(-24.4 + dx, -44.5 + dz, 7);
  }
  // Standoffs under ESP32 (centered around X=+30.15, Z=+23.75, 10mm tall so bottom pins clear deck)
  for (const [dx, dz] of [[-11.5, -21], [11.5, -21], [-11.5, 21], [11.5, 21]]) {
    addStandoff(30.15 + dx, 23.75 + dz, 10);
  }

  // 4x Aluminum TT Motor mounting T-brackets bolted under the deck down to TT motor axle Y=32.5
  const bracketMat = getStdMat("alu_bracket", { color: 0xc2c8d0, roughness: 0.3, metalness: 0.85 });
  const motorMountPositions = [
    [-25, 68], [25, 68], [-25, -68], [25, -68],
  ];
  for (const [mx, mz] of motorMountPositions) {
    const b = new THREE.Mesh(new THREE.BoxGeometry(4, 22, 16), bracketMat);
    b.position.set(mx, 33.5, mz);
    b.castShadow = true;
    group.add(b);
    const bolt = new THREE.Mesh(new THREE.CylinderGeometry(2.0, 2.0, 2.2, 14), steelMat);
    bolt.position.set(mx, 48.5, mz);
    group.add(bolt);
  }

  return group;
}

/**
 * Builds the custom matte-black 3D-printed pan turret mount attached to the SG90 horn.
 * Carries BOTH the HC-SR04 (lower) AND the AI-Thinker ESP32-CAM (upper) facing +Z!
 * Local origin (0,0,0) = top of SG90 horn.
 */
export function buildTurretMountBracket() {
  const g = new THREE.Group();
  g.name = "turret_pan_bracket";
  const plaMat = getStdMat("pla_matte_black", { color: 0x22252b, roughness: 0.52, metalness: 0.08 });

  // Horizontal base plate bolted to SG90 double-arm horn
  const base = new THREE.Mesh(new THREE.BoxGeometry(48, 3.2, 22), plaMat);
  base.position.set(0, 1.6, 0);
  base.castShadow = true;
  base.receiveShadow = true;
  g.add(base);

  // Back upright cradle spine supporting HC-SR04 (below) + ESP32-CAM (above)
  const spineL = new THREE.Mesh(new THREE.BoxGeometry(5, 68, 5), plaMat);
  spineL.position.set(-18, 35, -8);
  spineL.castShadow = true;
  g.add(spineL);

  const spineR = new THREE.Mesh(new THREE.BoxGeometry(5, 68, 5), plaMat);
  spineR.position.set(18, 35, -8);
  spineR.castShadow = true;
  g.add(spineR);

  // Crossbar behind HC-SR04 (Y=18)
  const barLow = new THREE.Mesh(new THREE.BoxGeometry(42, 6, 4), plaMat);
  barLow.position.set(0, 18, -7);
  g.add(barLow);

  // Upper shelf / cradle holding ESP32-CAM (Y=36..68)
  const barHigh = new THREE.Mesh(new THREE.BoxGeometry(36, 4, 14), plaMat);
  barHigh.position.set(0, 34, -2);
  g.add(barHigh);

  // Two side clips for ESP32-CAM (27mm wide)
  for (const sx of [-15, 15]) {
    const clip = new THREE.Mesh(new THREE.BoxGeometry(3, 28, 7), plaMat);
    clip.position.set(sx, 50, -5);
    g.add(clip);
  }

  // M2 horn screw at center
  const screw = new THREE.Mesh(
    new THREE.CylinderGeometry(1.6, 1.6, 2.2, 12),
    getStdMat("steel_screw", { color: 0xd8dde4, roughness: 0.2, metalness: 0.92 })
  );
  screw.position.set(0, 3.4, 0);
  g.add(screw);

  return g;
}

/**
 * Creates a crisp 10mm-grid ESD anti-static workbench mat for Workbench Wiring Mode.
 */
export function buildEsdWorkbenchMat() {
  const canvas = document.createElement("canvas");
  canvas.width = 2048;
  canvas.height = 1400;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#162129";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Subtle 10mm grid (mat = 420mm x 287mm)
  const pxPerMm = canvas.width / 420;
  ctx.strokeStyle = "rgba(120, 195, 210, 0.09)";
  ctx.lineWidth = 1;
  for (let x = 0; x <= 420; x += 10) {
    ctx.beginPath();
    ctx.moveTo(x * pxPerMm, 0);
    ctx.lineTo(x * pxPerMm, canvas.height);
    ctx.stroke();
  }
  for (let y = 0; y <= 287; y += 10) {
    ctx.beginPath();
    ctx.moveTo(0, y * pxPerMm);
    ctx.lineTo(canvas.width, y * pxPerMm);
    ctx.stroke();
  }

  // Major 50mm lines
  ctx.strokeStyle = "rgba(120, 210, 225, 0.19)";
  ctx.lineWidth = 2;
  for (let x = 0; x <= 420; x += 50) {
    ctx.beginPath();
    ctx.moveTo(x * pxPerMm, 0);
    ctx.lineTo(x * pxPerMm, canvas.height);
    ctx.stroke();
  }
  for (let y = 0; y <= 287; y += 50) {
    ctx.beginPath();
    ctx.moveTo(0, y * pxPerMm);
    ctx.lineTo(canvas.width, y * pxPerMm);
    ctx.stroke();
  }

  // Border + ESD corner text
  ctx.strokeStyle = "rgba(80, 200, 215, 0.35)";
  ctx.lineWidth = 6;
  ctx.strokeRect(18, 18, canvas.width - 36, canvas.height - 36);

  ctx.fillStyle = "rgba(145, 220, 235, 0.42)";
  ctx.font = "bold 24px monospace";
  ctx.fillText("ESP32 + ESP32-CAM 4WD AI CAR  //  1:1 MILLIMETER HARDWARE BENCH", 40, 56);
  ctx.font = "18px monospace";
  ctx.fillText("GRID: 10mm MINOR / 50mm MAJOR  |  VOLTAGE DIVIDER: 1kΩ + 2kΩ (5V ECHO → 3.33V)", 40, canvas.height - 34);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;

  const matGeom = new THREE.BoxGeometry(420, 2.2, 287);
  const topMaterial = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.72, metalness: 0.05 });
  const edgeMaterial = getStdMat("esd_edge", { color: 0x10181f, roughness: 0.78 });
  const mesh = new THREE.Mesh(matGeom, [edgeMaterial, edgeMaterial, topMaterial, edgeMaterial, edgeMaterial, edgeMaterial]);
  mesh.position.y = -1.1;
  mesh.receiveShadow = true;
  mesh.name = "esd_workbench_mat";
  return mesh;
}

/**
 * Builds a single 3D curved wire with real CAD DuPont housings (for header pins) or metallic ferrule tips (for terminals/breadboard).
 */
export function buildWireMesh({
  wireSpec,
  fromPin,
  toPin,
  dupontTemplate,
  parentGroup,
}) {
  const radius = wireSpec.awg === 18 ? 0.95 : 0.62;
  const pA = fromPin.pos.clone();
  const nA = fromPin.normal.clone().normalize();
  const pB = toPin.pos.clone();
  const nB = toPin.normal.clone().normalize();

  // Offset curve start/end slightly past the DuPont housing or ferrule
  const endOffsetA = fromPin.type === "dupont" ? 11.5 : 4.0;
  const endOffsetB = toPin.type === "dupont" ? 11.5 : 4.0;

  const sA = pA.clone().addScaledVector(nA, endOffsetA);
  const sB = pB.clone().addScaledVector(nB, endOffsetB);

  const dist = sA.distanceTo(sB);
  const archLift = wireSpec.lift ?? Math.min(28, Math.max(8, dist * 0.18));

  const ctrlA = sA.clone().addScaledVector(nA, Math.min(18, Math.max(7, dist * 0.16)));
  const ctrlB = sB.clone().addScaledVector(nB, Math.min(18, Math.max(7, dist * 0.16)));

  const mid = sA.clone().lerp(sB, 0.5);
  mid.y += archLift;
  if (wireSpec.viaOffset) {
    mid.add(wireSpec.viaOffset);
  }

  const pts = [sA, ctrlA];
  if (wireSpec.waypoints && wireSpec.waypoints.length > 0) {
    pts.push(...wireSpec.waypoints);
  } else {
    pts.push(mid);
  }
  pts.push(ctrlB, sB);

  const curve = new THREE.CatmullRomCurve3(pts, false, "catmullrom", 0.45);
  const tubularSegs = Math.max(24, Math.min(72, Math.round(dist * 0.6)));
  const tubeGeom = new THREE.TubeGeometry(curve, tubularSegs, radius, 10, false);

  const wireMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(wireSpec.hex),
    roughness: 0.36,
    metalness: 0.08,
  });

  const wireGroup = new THREE.Group();
  wireGroup.name = `wire_${wireSpec.id}`;

  const tube = new THREE.Mesh(tubeGeom, wireMat);
  tube.castShadow = true;
  tube.receiveShadow = true;
  tube.userData = { wireId: wireSpec.id, wireSpec };
  wireGroup.add(tube);

  // Add endpoint connectors (real downloaded DuPont 1x1 CAD housings or tinned crimp pins)
  const addEndpoint = (pos, normal, type) => {
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), normal);
    if (type === "dupont" && dupontTemplate) {
      const dup = dupontTemplate.clone(true);
      // dupont_1x1.glb spans Z=0..12 along +Z; seat Z=0 on pin tip and orient along normal
      dup.quaternion.copy(q);
      dup.position.copy(pos).addScaledVector(normal, -1.5);
      dup.traverse((o) => {
        if (o.isMesh) {
          o.castShadow = true;
          o.userData = { wireId: wireSpec.id, wireSpec };
        }
      });
      wireGroup.add(dup);
    } else if (type === "breadboard") {
      // Black DuPont boot + shiny nickel male pin going into breadboard socket
      const boot = new THREE.Mesh(
        new THREE.BoxGeometry(2.1, 2.1, 7.5),
        getStdMat("dupont_black_boot", { color: 0x181a1e, roughness: 0.6, metalness: 0.05 })
      );
      boot.quaternion.copy(q);
      boot.position.copy(pos).addScaledVector(normal, 3.6);
      boot.userData = { wireId: wireSpec.id, wireSpec };
      wireGroup.add(boot);

      const pin = new THREE.Mesh(
        new THREE.CylinderGeometry(0.32, 0.32, 3.2, 8),
        getStdMat("steel_screw", { color: 0xd8dde4, roughness: 0.2, metalness: 0.92 })
      );
      pin.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normal);
      pin.position.copy(pos).addScaledVector(normal, -0.8);
      wireGroup.add(pin);
    } else {
      // Screw terminal / solder pad tinned ferrule collar
      const ferrule = new THREE.Mesh(
        new THREE.CylinderGeometry(radius * 1.15, radius * 1.15, 4.5, 12),
        getStdMat("steel_screw", { color: 0xd8dde4, roughness: 0.22, metalness: 0.92 })
      );
      ferrule.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normal);
      ferrule.position.copy(pos).addScaledVector(normal, 2.0);
      ferrule.userData = { wireId: wireSpec.id, wireSpec };
      wireGroup.add(ferrule);
    }
  };

  addEndpoint(pA, nA, fromPin.type);
  addEndpoint(pB, nB, toPin.type);

  parentGroup.add(wireGroup);
  return { wireGroup, tube, wireMat };
}
