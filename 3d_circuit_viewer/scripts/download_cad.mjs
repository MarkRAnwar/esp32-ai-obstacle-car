import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STEP_DIR = path.resolve(__dirname, "../models/step");

const MODELS = [
  {
    name: "esp32_devkit_v1.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Computing/SingleBoardComputers/ESP32/ESP32_DOIT_DevKit_v1/ESP32_DOIT_DevKit_V1.step",
  },
  {
    name: "esp32_cam.step",
    url: "https://raw.githubusercontent.com/UTBMUnitec/RC_Tank/main/3D-files/Assets/esp32-cam-5.snapshot.2/ESP32-S.STEP",
  },
  {
    name: "l298n.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Electrical%20Parts/Motor%20Drivers/L298N/L298N.step",
  },
  {
    name: "lm2596.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Electrical%20Parts/DCDC/LM2596S_Buck_Module_43x21/LM2596S_Buck_Module_43x21.step",
  },
  {
    name: "hc_sr04.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Sensors/Ultrasonic%20Sensors/HC-SR04.step",
  },
  {
    name: "sg90.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Electrical%20Parts/Servos/SG-90/Servo-sg90.step",
  },
  {
    name: "sg90_horn.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Electrical%20Parts/Servos/SG-90/SG90-2-arms-horn.step",
  },
  {
    name: "tt_motor.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Electrical%20Parts/Motors/DC%20motor/Yellow_gearmotor/straight/Yellow_gearmotor_straight.step",
  },
  {
    name: "wheel_65mm.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Electrical%20Parts/Motors/DC%20motor/Yellow_wheel_65mm/Yellow_wheel_65mm.step",
  },
  {
    name: "dupont_1x1.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Electronics%20Parts/Connectors/dupont-connectors/dupont-2_54mm-female-conn-1x1.step",
  },
  {
    name: "resistor_1k.step",
    url: "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Electronics%20Parts/Resistors/res-1_4w-1K.step",
  },
  {
    name: "battery_holder_18650_pc2.step",
    url: "https://gitlab.com/kicad/libraries/kicad-packages3D/-/raw/master/Battery.3dshapes/BatteryHolder_MPD_BH-18650-PC2.step",
  },
  {
    name: "battery_holder_18650_1x.step",
    url: "https://gitlab.com/kicad/libraries/kicad-packages3D/-/raw/master/Battery.3dshapes/BatteryHolder_Keystone_1042_1x18650.step",
  },
];

async function downloadAll() {
  await fs.mkdir(STEP_DIR, { recursive: true });
  let failed = 0;

  for (const m of MODELS) {
    const outPath = path.join(STEP_DIR, m.name);
    try {
      const existing = await fs.stat(outPath).catch(() => null);
      if (existing && existing.size > 1000) {
        const head = await fs.readFile(outPath, { encoding: "utf8", flag: "r" });
        if (head.slice(0, 32).includes("ISO-10303-21")) {
          console.log(`[SKIP] ${m.name} (${existing.size} B)`);
          continue;
        }
      }

      console.log(`[DOWN] ${m.name} ...`);
      const res = await fetch(m.url, {
        headers: { "User-Agent": "esp32-ai-obstacle-car-3d-cad-downloader" },
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} ${res.statusText}`);
      }
      const buf = Buffer.from(await res.arrayBuffer());
      const header = buf.subarray(0, 64).toString("utf8");
      if (!header.includes("ISO-10303-21")) {
        throw new Error(`Invalid STEP header: ${header.slice(0, 40)}`);
      }
      await fs.writeFile(outPath, buf);
      console.log(`[ OK ] ${m.name} (${buf.length} B)`);
    } catch (err) {
      failed++;
      console.error(`[FAIL] ${m.name}: ${err.message}`);
    }
  }

  if (failed > 0) {
    process.exitCode = 1;
    console.error(`Finished with ${failed} failure(s).`);
  } else {
    console.log(`All ${MODELS.length} CAD STEP files downloaded & verified.`);
  }
}

downloadAll();
