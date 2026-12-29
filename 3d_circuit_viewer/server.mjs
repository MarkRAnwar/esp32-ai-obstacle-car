import http from "node:http";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = __dirname;
const PROJECT_ROOT = path.resolve(ROOT, "..");
const SIM_DIR = path.join(PROJECT_ROOT, "simulation_demo");
const FRAMES_DIR = path.join(SIM_DIR, "frames");
const EXPORTS_DIR = path.join(ROOT, "exports");
const PORT = Number(process.env.PORT || 8765);

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".glb": "model/gltf-binary",
  ".gltf": "model/gltf+json",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".mp4": "video/mp4",
  ".wav": "audio/wav",
  ".wasm": "application/wasm",
};

function resolveSafePath(urlPath) {
  const clean = decodeURIComponent(urlPath.split("?")[0]);
  if (clean === "/") return path.join(ROOT, "index.html");
  if (clean.startsWith("/three/")) {
    const rel = clean.slice("/three/".length);
    const resolved = path.resolve(ROOT, "node_modules", "three", rel);
    if (!resolved.startsWith(path.resolve(ROOT, "node_modules", "three"))) return null;
    return resolved;
  }
  if (clean.startsWith("/simulation_demo/")) {
    const rel = clean.slice("/simulation_demo/".length);
    const resolved = path.resolve(SIM_DIR, rel);
    if (!resolved.startsWith(SIM_DIR)) return null;
    return resolved;
  }
  const resolved = path.resolve(ROOT, "." + clean);
  if (!resolved.startsWith(ROOT)) return null;
  return resolved;
}

const server = http.createServer(async (req, res) => {
  try {
    const parsedUrl = new URL(req.url || "/", `http://127.0.0.1:${PORT}`);

    if (req.method === "POST" && parsedUrl.pathname === "/api/save-glb") {
      await fs.mkdir(EXPORTS_DIR, { recursive: true });
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      const data = Buffer.concat(chunks);
      const outFile = path.join(EXPORTS_DIR, "esp32_ai_obstacle_car_circuit.glb");
      await fs.writeFile(outFile, data);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, bytes: data.byteLength, path: outFile }));
      return;
    }

    if (req.method === "POST" && parsedUrl.pathname === "/api/sim-clear-frames") {
      await fs.rm(FRAMES_DIR, { recursive: true, force: true }).catch(() => {});
      await fs.mkdir(FRAMES_DIR, { recursive: true });
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, dir: FRAMES_DIR }));
      return;
    }

    if (req.method === "POST" && parsedUrl.pathname === "/api/sim-frame") {
      await fs.mkdir(FRAMES_DIR, { recursive: true });
      const idx = String(parsedUrl.searchParams.get("i") || "0").padStart(4, "0");
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      const data = Buffer.concat(chunks);
      const outFile = path.join(FRAMES_DIR, `frame_${idx}.jpg`);
      await fs.writeFile(outFile, data);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, frame: idx, bytes: data.byteLength }));
      return;
    }

    const filePath = resolveSafePath(req.url || "/");
    if (!filePath) {
      res.writeHead(403);
      res.end("Forbidden");
      return;
    }

    const stat = await fs.stat(filePath).catch(() => null);
    if (!stat || !stat.isFile()) {
      res.writeHead(404);
      res.end("Not found");
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    const mime = MIME_TYPES[ext] || "application/octet-stream";
    const body = await fs.readFile(filePath);
    res.writeHead(200, {
      "Content-Type": mime,
      "Cache-Control": "no-cache",
    });
    res.end(body);
  } catch (err) {
    res.writeHead(500);
    res.end(String(err));
  }
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`3D Circuit & Simulation Studio running at http://127.0.0.1:${PORT}/`);
});
