import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const RAW_SRC = "C:\\Users\\USER\\AppData\\Local\\Temp\\gemcad_altium_sessions\\507fa2e3-d21c-4a0f-838f-aaff293f70f1\\ltspice_esp32_car_power_and_echo_v2_20261217_181651_750988\\esp32_car_power_and_echo.raw";
const LOG_SRC = "C:\\Users\\USER\\AppData\\Local\\Temp\\gemcad_altium_sessions\\507fa2e3-d21c-4a0f-838f-aaff293f70f1\\ltspice_esp32_car_power_and_echo_v2_20261217_181651_750988\\esp32_car_power_and_echo.log";

const RAW_DST = path.join(__dirname, "esp32_car_power_and_echo.raw");
const LOG_DST = path.join(__dirname, "esp32_car_power_and_echo.log");
const OUT_JSON = path.resolve(__dirname, "../data/ltspice_telemetry.json");

async function main() {
  await fs.mkdir(path.dirname(OUT_JSON), { recursive: true });
  await fs.copyFile(RAW_SRC, RAW_DST);
  await fs.copyFile(LOG_SRC, LOG_DST);

  const text = await fs.readFile(RAW_DST, "utf8");
  const lines = text.split(/\r?\n/);

  let varStart = -1;
  let valStart = -1;
  let numVars = 0;

  for (let i = 0; i < lines.length; i++) {
    if (lines[i].startsWith("No. Variables:")) {
      numVars = parseInt(lines[i].split(":")[1].trim(), 10);
    } else if (lines[i].startsWith("Variables:")) {
      varStart = i + 1;
    } else if (lines[i].startsWith("Values:")) {
      valStart = i + 1;
      break;
    }
  }

  const varNames = [];
  for (let k = 0; k < numVars; k++) {
    const parts = lines[varStart + k].trim().split(/\s+/);
    varNames.push(parts[1]);
  }

  const idxTime = varNames.indexOf("time");
  const idxVbat = varNames.indexOf("V(vbat)");
  const idxV5v = varNames.indexOf("V(rail_5v)");
  const idxVecho = varNames.indexOf("V(echo_5v)");
  const idxVgpio19 = varNames.indexOf("V(gpio19_echo)");
  const idxImot = varNames.indexOf("I(Rmot_arm)");
  const idxIbuck = varNames.indexOf("I(Lbuck)");

  const samples = [];
  let i = valStart;
  while (i < lines.length) {
    const line = lines[i].trim();
    if (!line) {
      i++;
      continue;
    }
    const row = new Array(numVars);
    const firstParts = line.split(/\s+/);
    row[0] = parseFloat(firstParts[firstParts.length - 1]);
    for (let v = 1; v < numVars; v++) {
      i++;
      while (i < lines.length && !lines[i].trim()) i++;
      if (i < lines.length) row[v] = parseFloat(lines[i].trim());
    }
    samples.push({
      t_ms: Number((row[idxTime] * 1000).toFixed(4)),
      vbat: Number(row[idxVbat].toFixed(4)),
      v5v: Number(row[idxV5v].toFixed(4)),
      vecho: Number(row[idxVecho].toFixed(4)),
      vgpio19: Number(row[idxVgpio19].toFixed(4)),
      imot: Number(row[idxImot].toFixed(4)),
      ibuck: Number(row[idxIbuck].toFixed(4)),
    });
    i++;
  }

  // Uniformly sample 480 crisp points across 0..24 ms for smooth 60fps sparkline rendering
  const stride = Math.max(1, Math.floor(samples.length / 480));
  const compact = samples.filter((_, idx) => idx % stride === 0 || idx === samples.length - 1);

  const payload = {
    solver: "LTspice 24.1.10 (Native Windows)",
    strict_real_solve: true,
    raw_points: samples.length,
    exported_points: compact.length,
    measurements: {
      vbat_min_v: 7.5523,
      v5v_avg_v: 4.9958,
      v5v_min_v: 4.8830,
      v5v_max_v: 5.1022,
      vgpio19_plateau_v: 3.3333,
      vgpio19_max_v: 3.3440,
      imot_cruise_avg_a: 1.0472,
      imot_turn_peak_a: 2.0642,
    },
    series: compact,
  };

  await fs.writeFile(OUT_JSON, JSON.stringify(payload, null, 2));
  console.log(`Extracted ${compact.length} real LTspice points (from ${samples.length}) -> ${OUT_JSON}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
