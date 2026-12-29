import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { Document, NodeIO } from "@gltf-transform/core";

const require = createRequire(import.meta.url);
const occtimportjs = require("occt-import-js");

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STEP_DIR = path.resolve(__dirname, "../models/step");
const GLB_DIR = path.resolve(__dirname, "../models/glb");
const META_PATH = path.resolve(__dirname, "../models/metadata.json");

// Tune triangulation per STEP file complexity so curved parts stay smooth yet lightweight
const DEFLECTION_OVERRIDES = {
  wheel_65mm: { linearDeflection: 0.004, angularDeflection: 0.45 },
  esp32_cam: { linearDeflection: 0.0035, angularDeflection: 0.4 },
  hc_sr04: { linearDeflection: 0.003, angularDeflection: 0.4 },
  sg90: { linearDeflection: 0.003, angularDeflection: 0.4 },
  default: { linearDeflection: 0.002, angularDeflection: 0.35 },
};

function colorKey(rgb) {
  if (!rgb || rgb.length < 3) return "0.720,0.720,0.720";
  return rgb.slice(0, 3).map((v) => Number(v).toFixed(3)).join(",");
}

function classifyPbr(rgb, meshName = "", fileBase = "") {
  const [r, g, b] = rgb;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const sat = max > 0 ? (max - min) / max : 0;
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const name = `${fileBase} ${meshName}`.toLowerCase();

  // Gold / brass / copper
  if (sat > 0.35 && r > 0.65 && g > 0.45 && b < 0.35) {
    return { metallicFactor: 0.9, roughnessFactor: 0.24, alphaMode: "OPAQUE", alpha: 1.0 };
  }
  // Translucent blue SG90 case
  if (fileBase === "sg90" && b > 0.5 && r < 0.35 && sat > 0.45) {
    return { metallicFactor: 0.05, roughnessFactor: 0.22, alphaMode: "BLEND", alpha: 0.84 };
  }
  // Rubber tire on wheel
  if (fileBase === "wheel_65mm" && lum < 0.22 && sat < 0.2) {
    return { metallicFactor: 0.02, roughnessFactor: 0.88, alphaMode: "OPAQUE", alpha: 1.0 };
  }
  // Bright silver / aluminum / steel / tin / chrome
  if (sat < 0.14 && lum >= 0.56) {
    return { metallicFactor: 0.86, roughnessFactor: 0.26, alphaMode: "OPAQUE", alpha: 1.0 };
  }
  // Medium grey metallic (RF shields, heatsink, potentiometers, barrel)
  if (sat < 0.14 && lum >= 0.32 && lum < 0.56) {
    return { metallicFactor: 0.68, roughnessFactor: 0.38, alphaMode: "OPAQUE", alpha: 1.0 };
  }
  // PCB solder mask (green, dark blue, red, black PCB)
  if (name.includes("pcb") || name.includes("board") || (g > r * 1.25 && g > b * 1.25 && sat > 0.25)) {
    return { metallicFactor: 0.06, roughnessFactor: 0.38, alphaMode: "OPAQUE", alpha: 1.0 };
  }
  // Dark plastics / DuPont housing / headers
  if (lum < 0.18) {
    return { metallicFactor: 0.02, roughnessFactor: 0.68, alphaMode: "OPAQUE", alpha: 1.0 };
  }
  // Yellow TT gearbox / wheel hub / colored plastic
  return { metallicFactor: 0.05, roughnessFactor: 0.48, alphaMode: "OPAQUE", alpha: 1.0 };
}

function buildCompactPrimitive(doc, buffer, material, posArr, normArr, triIndices) {
  const vertMap = new Map();
  const compactPos = [];
  const compactNorm = normArr ? [] : null;
  const compactIdx = [];

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let i = 0; i < triIndices.length; i++) {
    const srcIdx = triIndices[i];
    let dstIdx = vertMap.get(srcIdx);
    if (dstIdx === undefined) {
      dstIdx = compactPos.length / 3;
      vertMap.set(srcIdx, dstIdx);

      const x = posArr[srcIdx * 3];
      const y = posArr[srcIdx * 3 + 1];
      const z = posArr[srcIdx * 3 + 2];
      compactPos.push(x, y, z);

      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;

      if (compactNorm) {
        let nx = normArr[srcIdx * 3];
        let ny = normArr[srcIdx * 3 + 1];
        let nz = normArr[srcIdx * 3 + 2];
        const len = Math.hypot(nx, ny, nz);
        if (len > 1e-6) {
          nx /= len;
          ny /= len;
          nz /= len;
        } else {
          nx = 0;
          ny = 1;
          nz = 0;
        }
        compactNorm.push(nx, ny, nz);
      }
    }
    compactIdx.push(dstIdx);
  }

  const posAccessor = doc
    .createAccessor()
    .setType("VEC3")
    .setArray(new Float32Array(compactPos))
    .setBuffer(buffer);

  const idxAccessor = doc
    .createAccessor()
    .setType("SCALAR")
    .setArray(
      compactPos.length / 3 > 65535
        ? new Uint32Array(compactIdx)
        : new Uint16Array(compactIdx)
    )
    .setBuffer(buffer);

  const prim = doc
    .createPrimitive()
    .setAttribute("POSITION", posAccessor)
    .setIndices(idxAccessor)
    .setMaterial(material);

  if (compactNorm) {
    const normAccessor = doc
      .createAccessor()
      .setType("VEC3")
      .setArray(new Float32Array(compactNorm))
      .setBuffer(buffer);
    prim.setAttribute("NORMAL", normAccessor);
  }

  return {
    prim,
    triCount: compactIdx.length / 3,
    bbox: {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
    },
  };
}

function splitTrianglesByColor(mesh) {
  const idxArr = mesh.index.array;
  const totalTris = idxArr.length / 3;
  const defaultColor = mesh.color || [0.72, 0.72, 0.72];
  const groups = new Map();

  const addTriRange = (rgb, triStart, triEnd) => {
    const key = colorKey(rgb);
    let entry = groups.get(key);
    if (!entry) {
      entry = { rgb: rgb.slice(0, 3), indices: [] };
      groups.set(key, entry);
    }
    for (let t = triStart; t <= triEnd; t++) {
      entry.indices.push(idxArr[t * 3], idxArr[t * 3 + 1], idxArr[t * 3 + 2]);
    }
  };

  if (Array.isArray(mesh.brep_faces) && mesh.brep_faces.length > 0) {
    let cursor = 0;
    const sorted = [...mesh.brep_faces].sort((a, b) => a.first - b.first);
    for (const face of sorted) {
      if (face.first > cursor) {
        addTriRange(defaultColor, cursor, face.first - 1);
      }
      addTriRange(face.color || defaultColor, face.first, face.last);
      cursor = Math.max(cursor, face.last + 1);
    }
    if (cursor < totalTris) {
      addTriRange(defaultColor, cursor, totalTris - 1);
    }
  } else {
    addTriRange(defaultColor, 0, totalTris - 1);
  }

  return [...groups.values()];
}

async function convertAll() {
  await fs.mkdir(GLB_DIR, { recursive: true });
  const occt = await occtimportjs();
  const io = new NodeIO();

  const stepFiles = (await fs.readdir(STEP_DIR))
    .filter((f) => /\.(step|stp)$/i.test(f))
    .sort();

  const metadata = {};

  for (const fileName of stepFiles) {
    const base = fileName.replace(/\.(step|stp)$/i, "");
    const stepPath = path.join(STEP_DIR, fileName);
    const glbPath = path.join(GLB_DIR, `${base}.glb`);

    const stepBuf = await fs.readFile(stepPath);
    const defl = DEFLECTION_OVERRIDES[base] || DEFLECTION_OVERRIDES.default;

    console.log(`[CONV] ${fileName} ...`);
    const result = occt.ReadStepFile(new Uint8Array(stepBuf), {
      linearUnit: "millimeter",
      linearDeflectionType: "bounding_box_ratio",
      linearDeflection: defl.linearDeflection,
      angularDeflection: defl.angularDeflection,
    });

    if (!result || !result.success || !result.meshes || result.meshes.length === 0) {
      throw new Error(`OCCT failed to import ${fileName}`);
    }

    const doc = new Document();
    const buffer = doc.createBuffer();
    const scene = doc.createScene(base);
    const rootNode = doc.createNode(base);
    scene.addChild(rootNode);

    const materialCache = new Map();
    const getMaterial = (rgb, meshName) => {
      const pbr = classifyPbr(rgb, meshName, base);
      const key = `${colorKey(rgb)}|${pbr.metallicFactor}|${pbr.roughnessFactor}|${pbr.alphaMode}`;
      let mat = materialCache.get(key);
      if (!mat) {
        mat = doc
          .createMaterial(`mat_${materialCache.size}`)
          .setBaseColorFactor([rgb[0], rgb[1], rgb[2], pbr.alpha])
          .setMetallicFactor(pbr.metallicFactor)
          .setRoughnessFactor(pbr.roughnessFactor)
          .setAlphaMode(pbr.alphaMode)
          .setDoubleSided(true);
        materialCache.set(key, mat);
      }
      return mat;
    };

    let globalMin = [Infinity, Infinity, Infinity];
    let globalMax = [-Infinity, -Infinity, -Infinity];
    let totalTriangles = 0;
    const submeshSummaries = [];

    result.meshes.forEach((mesh, mIdx) => {
      if (!mesh.attributes?.position?.array || !mesh.index?.array?.length) return;
      const posArr = mesh.attributes.position.array;
      const normArr = mesh.attributes.normal?.array || null;

      const meshName = mesh.name || `part_${mIdx}`;
      const gltfMesh = doc.createMesh(meshName);
      const colorGroups = splitTrianglesByColor(mesh);

      let meshMin = [Infinity, Infinity, Infinity];
      let meshMax = [-Infinity, -Infinity, -Infinity];

      for (const grp of colorGroups) {
        if (grp.indices.length === 0) continue;
        const mat = getMaterial(grp.rgb, meshName);
        const { prim, triCount, bbox } = buildCompactPrimitive(
          doc,
          buffer,
          mat,
          posArr,
          normArr,
          grp.indices
        );
        gltfMesh.addPrimitive(prim);
        totalTriangles += triCount;

        for (let k = 0; k < 3; k++) {
          meshMin[k] = Math.min(meshMin[k], bbox.min[k]);
          meshMax[k] = Math.max(meshMax[k], bbox.max[k]);
          globalMin[k] = Math.min(globalMin[k], bbox.min[k]);
          globalMax[k] = Math.max(globalMax[k], bbox.max[k]);
        }

        submeshSummaries.push({
          mesh: meshName,
          color: grp.rgb.map((v) => Number(v.toFixed(3))),
          triangles: triCount,
          min: bbox.min.map((v) => Number(v.toFixed(2))),
          max: bbox.max.map((v) => Number(v.toFixed(2))),
        });
      }

      const node = doc.createNode(meshName).setMesh(gltfMesh);
      rootNode.addChild(node);
    });

    const glbBytes = await io.writeBinary(doc);
    await fs.writeFile(glbPath, glbBytes);

    const size = [
      Number((globalMax[0] - globalMin[0]).toFixed(2)),
      Number((globalMax[1] - globalMin[1]).toFixed(2)),
      Number((globalMax[2] - globalMin[2]).toFixed(2)),
    ];
    const center = [
      Number(((globalMin[0] + globalMax[0]) / 2).toFixed(2)),
      Number(((globalMin[1] + globalMax[1]) / 2).toFixed(2)),
      Number(((globalMin[2] + globalMax[2]) / 2).toFixed(2)),
    ];

    metadata[base] = {
      glb: `${base}.glb`,
      glbBytes: glbBytes.byteLength,
      meshCount: result.meshes.length,
      triangleCount: totalTriangles,
      materialCount: materialCache.size,
      min: globalMin.map((v) => Number(v.toFixed(2))),
      max: globalMax.map((v) => Number(v.toFixed(2))),
      size,
      center,
      submeshes: submeshSummaries.slice(0, 80),
    };

    console.log(
      `[ OK ] ${base}.glb | ${(glbBytes.byteLength / 1024).toFixed(1)} KB | ${totalTriangles} tris | size(mm)=[${size.join(", ")}]`
    );
  }

  await fs.writeFile(META_PATH, JSON.stringify(metadata, null, 2));
  console.log(`Saved metadata to ${META_PATH}`);
}

convertAll().catch((err) => {
  console.error(err);
  process.exit(1);
});
