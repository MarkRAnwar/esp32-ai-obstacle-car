"""
Offline PC AI Obstacle Recognition Studio for ESP32 + ESP32-CAM Car (YOLO26n)
-------------------------------------------------------------------------------
Features:
  1. Live MJPEG stream viewer from ESP32-CAM (http://192.168.4.1:81/stream)
     and Local PC Webcam feed (auto-detects ESP32-CAM availability on launch).
  2. 1-Click 30-frame Dataset Capture with centered target reticle and instant
     2-stage YOLO sidecar auto-labeling (.txt), plus built-in Box Reviewer/Editor.
  3. Offline CPU training of Ultralytics YOLO26n (`yolo26n.pt`) with cut-and-paste
     background compositing, saved to `models/custom_obstacle_yolo.pt` and
     auto-exported to FP32 Intel OpenVINO (`models/custom_obstacle_yolo_openvino_model/`).
  4. Non-blocking live OpenVINO bounding-box overlay + real-time UDP telemetry (:4210):
       - On {"event":"OBSTACLE", "distance_cm":..., "seq":N}:
           * Grabs crisp JPEG from http://192.168.4.1/capture (or current frame)
           * Runs YOLO26n object detection (~10-20 ms on OpenVINO CPU)
           * Immediately replies "ACK:<seq>" to 192.168.4.2:4210
           * Saves bounding-box + HUD-annotated snapshot + CSV log entry
           * Announces detected object offline via pyttsx3 voice
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import csv
import ctypes
import http.client
import json
import queue
import socket
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, ImageTk
import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox, ttk

try:
    import pyttsx3
except Exception:
    pyttsx3 = None

from yolo_engine import (
    BACKGROUND_SLUGS,
    BASE_DIR,
    DATASET_DIR,
    IMAGE_EXTS,
    MODELS_DIR,
    YOLO_CUSTOM_PATH,
    Detection,
    OfflineYoloObstacleAI,
    auto_label_image,
    discover_dataset_classes,
    format_class_slug,
    get_sidecar_label_path,
    load_yolo_boxes,
    save_yolo_boxes,
)


SNAPSHOTS_DIR = BASE_DIR / "snapshots"
FONTS_DIR = BASE_DIR / "fonts"
LOG_CSV_PATH = SNAPSHOTS_DIR / "detections_log.csv"

CAM_STREAM_URL = "http://192.168.4.1:81/stream"
CAM_CAPTURE_URL = "http://192.168.4.1/capture"
CAM_CONTROL_URL = "http://192.168.4.1/control"
CAM_STATUS_URL = "http://192.168.4.1/status"
CAR_IP = "192.168.4.2"
UDP_PORT = 4210

ZOOM_LEVELS: List[float] = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
ESP32_SENSOR_PRESETS: List[Tuple[str, str]] = [
    ("svga", "4:3 SVGA (Full)"),
    ("vga", "4:3 VGA (Fast)"),
    ("hvga", "3:2 HVGA (Low Lat)"),
    ("qvga", "4:3 QVGA (Fastest)"),
    ("hd", "16:9 HD"),
    ("xga", "4:3 XGA"),
]

CAPTURE_FRAMES_PER_CLICK = 30
CAPTURE_INTERVAL_SEC = 0.09
CAPTURE_ROI_NORM: Tuple[float, float, float, float] = (0.20, 0.16, 0.80, 0.84)

CAM_MODE_ESP32 = "ESP32-CAM Wi-Fi (192.168.4.1)"
CAM_MODE_WEBCAM = "Local PC Webcam"
CAMERA_MODES: List[str] = [CAM_MODE_ESP32, CAM_MODE_WEBCAM]

EPOCH_PRESETS: List[Tuple[int, str]] = [
    (10, "10 Fast"),
    (15, "15 Balanced"),
    (25, "25 High Acc"),
]

CLASS_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "mini_car": (16, 185, 129),
    "traffic_cone": (245, 158, 11),
    "box_crate": (56, 189, 248),
    "cylinder_barrel": (167, 139, 250),
    "mini_house": (251, 113, 133),
}

EXTRA_CLASS_COLORS: List[Tuple[int, int, int]] = [
    (56, 189, 248),
    (52, 211, 153),
    (251, 191, 36),
    (192, 132, 252),
    (244, 114, 182),
]

# Studio Dark Color System
PALETTE = {
    "bg": "#0b0f17",
    "card": "#131a27",
    "card_alt": "#172031",
    "elevated": "#1b2538",
    "inset": "#0e1420",
    "viewport": "#070a10",
    "border": "#233047",
    "border_bright": "#334766",
    "text": "#f8fafc",
    "text_sec": "#cbd5e1",
    "text_muted": "#94a3b8",
    "cyan": "#38bdf8",
    "cyan_btn": "#0284c7",
    "cyan_hover": "#0369a1",
    "emerald": "#10b981",
    "emerald_btn": "#059669",
    "emerald_hover": "#047857",
    "amber": "#f59e0b",
    "rose": "#fb7185",
    "rose_bg": "#4c1d28",
    "rose_hover": "#6b2333",
    "pill_bg": "#1a2436",
    "pill_hover": "#25334d",
}

CAR_STATE_LABELS: Dict[str, Tuple[str, str]] = {
    "DRIVING_FORWARD": ("Driving Forward", PALETTE["emerald"]),
    "STOPPED_FOR_AI": ("Stopped for AI", PALETTE["amber"]),
    "REVERSING": ("Reversing", PALETTE["cyan"]),
    "SCANNING_LEFT": ("Scanning Left", PALETTE["cyan"]),
    "SCANNING_RIGHT": ("Scanning Right", PALETTE["cyan"]),
    "TURNING_LEFT": ("Turning Left", PALETTE["cyan"]),
    "TURNING_RIGHT": ("Turning Right", PALETTE["cyan"]),
    "TURNING_180": ("Turning 180 deg", PALETTE["rose"]),
}


def get_class_color_rgb(slug: str) -> Tuple[int, int, int]:
    """Return consistent Studio Dark RGB accent color for a class slug."""
    if slug in CLASS_COLORS_RGB:
        return CLASS_COLORS_RGB[slug]
    idx = sum(ord(ch) for ch in slug) % len(EXTRA_CLASS_COLORS)
    return EXTRA_CLASS_COLORS[idx]


def detect_initial_camera_mode(timeout_sec: float = 0.35) -> str:
    """Prefer ESP32-CAM if reachable on 192.168.4.1:81, otherwise start in PC Webcam mode."""
    try:
        with socket.create_connection(("192.168.4.1", 81), timeout=timeout_sec):
            return CAM_MODE_ESP32
    except OSError:
        return CAM_MODE_WEBCAM


def enable_high_dpi_awareness() -> None:
    """Enable crisp Per-Monitor DPI scaling on Windows before creating Tk windows."""
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def apply_dark_titlebar(root: tk.Misc) -> None:
    """Apply Windows 10/11 immersive dark titlebar styling when supported."""
    if os.name != "nt":
        return
    try:
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        val = ctypes.c_int(1)
        for attr in (20, 19):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)
            )
    except Exception:
        pass


def register_bundled_fonts() -> None:
    """Load bundled TTF fonts into the Windows process font table privately."""
    if not FONTS_DIR.exists() or os.name != "nt":
        return
    FR_PRIVATE = 0x10
    for font_path in sorted(FONTS_DIR.glob("*.ttf")):
        try:
            ctypes.windll.gdi32.AddFontResourceExW(str(font_path.resolve()), FR_PRIVATE, 0)
        except Exception:
            pass


def resolve_ui_fonts(root: tk.Tk) -> Tuple[str, str]:
    """Select the cosmetic UI font and monospaced font available in Tkinter."""
    try:
        families = set(tkfont.families(root))
    except Exception:
        families = set()

    ui_font = "Segoe UI"
    for candidate in ("Outfit", "Century Gothic", "Bahnschrift", "Trebuchet MS"):
        if candidate in families:
            ui_font = candidate
            break

    mono_font = "Consolas"
    for candidate in ("Cascadia Code", "Cascadia Mono", "Consolas", "Courier New"):
        if candidate in families:
            mono_font = candidate
            break

    return ui_font, mono_font


def _load_pil_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load crisp anti-aliased Outfit (or Century Gothic fallback) TrueType font for PIL overlays."""
    outfit_var = FONTS_DIR / "Outfit-Variable.ttf"
    if outfit_var.exists():
        try:
            font = ImageFont.truetype(str(outfit_var), size=size)
            try:
                font.set_variation_by_axes([700 if bold else 500])
            except Exception:
                pass
            return font
        except Exception:
            pass

    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    fallbacks = (
        ["GOTHICB.TTF", "bahnschrift.ttf", "arialbd.ttf"]
        if bold
        else ["GOTHIC.TTF", "bahnschrift.ttf", "arial.ttf"]
    )
    for name in fallbacks:
        p = win_fonts / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def compute_view_crop_and_resize(
    frame_bgr: np.ndarray,
    box_w: int,
    box_h: int,
    zoom: float = 1.0,
    aspect_mode: str = "Fit",
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop for zoom/aspect and scale cleanly (upscales small CIF/QVGA feeds too)."""
    fh, fw = frame_bgr.shape[:2]
    box_w = max(160, int(box_w))
    box_h = max(120, int(box_h))
    zoom = max(1.0, float(zoom))

    # Start with centered digital zoom window
    cw = fw / zoom
    ch = fh / zoom

    if aspect_mode == "Fill":
        # Center-crop to match viewport aspect ratio (no black bars, no stretch)
        target_ratio = box_w / float(box_h)
        cur_ratio = cw / max(1.0, ch)
        if cur_ratio > target_ratio:
            cw = ch * target_ratio
        elif cur_ratio < target_ratio:
            ch = cw / target_ratio
        out_w, out_h = box_w, box_h
    else:
        # Fit: keep true aspect ratio and scale UP or DOWN to touch viewport edge
        scale = min(box_w / max(1.0, cw), box_h / max(1.0, ch))
        out_w = max(1, int(round(cw * scale)))
        out_h = max(1, int(round(ch * scale)))

    x0 = max(0, min(fw - 2, int(round((fw - cw) * 0.5))))
    y0 = max(0, min(fh - 2, int(round((fh - ch) * 0.5))))
    crop_w = max(2, min(fw - x0, int(round(cw))))
    crop_h = max(2, min(fh - y0, int(round(ch))))

    cropped = frame_bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    interp = cv2.INTER_LINEAR if (out_w >= crop_w and out_h >= crop_h) else cv2.INTER_AREA
    resized = cv2.resize(cropped, (out_w, out_h), interpolation=interp)
    return resized, (x0, y0, crop_w, crop_h)


def draw_pil_detections(
    pil_img: Image.Image,
    detections: List[Detection],
    orig_size: Tuple[int, int],
    crop_rect: Optional[Tuple[int, int, int, int]] = None,
) -> Image.Image:
    """Draw anti-aliased bounding boxes and confidence pills onto a PIL image."""
    if not detections:
        return pil_img

    orig_w, orig_h = max(1, orig_size[0]), max(1, orig_size[1])
    if crop_rect is not None:
        cx0, cy0, cw, ch = crop_rect
        cw = max(1, cw)
        ch = max(1, ch)
    else:
        cx0, cy0, cw, ch = 0, 0, orig_w, orig_h
    disp_w, disp_h = pil_img.size
    sx = disp_w / float(cw)
    sy = disp_h / float(ch)

    base = pil_img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(12, min(17, int(disp_w * 0.021)))
    font = _load_pil_font(font_size, bold=True)

    for det in detections:
        # Skip boxes completely outside the current zoom/aspect crop
        if det.x2 <= cx0 or det.x1 >= cx0 + cw or det.y2 <= cy0 or det.y1 >= cy0 + ch:
            continue
        col = get_class_color_rgb(det.slug)
        x1 = max(2, min(disp_w - 3, int(round((det.x1 - cx0) * sx))))
        y1 = max(2, min(disp_h - 3, int(round((det.y1 - cy0) * sy))))
        x2 = max(x1 + 8, min(disp_w - 2, int(round((det.x2 - cx0) * sx))))
        y2 = max(y1 + 8, min(disp_h - 2, int(round((det.y2 - cy0) * sy))))

        draw.rounded_rectangle(
            [(x1, y1), (x2, y2)],
            radius=8,
            fill=(*col, 24),
            outline=(*col, 240),
            width=3,
        )

        tag = f"{det.display}  {det.conf_pct:.0f}%"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        pad_x, pad_y = 8, 4
        pill_w = tw + pad_x * 2
        pill_h = th + pad_y * 2

        px0 = min(x1, max(2, disp_w - pill_w - 2))
        py0 = y1 - pill_h - 4 if y1 - pill_h - 4 >= 2 else min(disp_h - pill_h - 2, y1 + 4)
        px1 = px0 + pill_w
        py1 = py0 + pill_h

        draw.rounded_rectangle(
            [(px0, py0), (px1, py1)],
            radius=6,
            fill=(11, 15, 23, 225),
            outline=(*col, 245),
            width=2,
        )
        draw.text(
            (px0 + pad_x, py0 + pad_y - tb[1]),
            tag,
            font=font,
            fill=(248, 250, 252, 255),
        )

    return Image.alpha_composite(base, overlay).convert("RGB")


def draw_pil_capture_guide(
    pil_img: Image.Image,
    roi_norm: Tuple[float, float, float, float] = CAPTURE_ROI_NORM,
) -> Image.Image:
    """Draw a centered dashed cyan target reticle during object dataset capture."""
    base = pil_img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    w, h = base.size
    x0 = int(roi_norm[0] * w)
    y0 = int(roi_norm[1] * h)
    x1 = int(roi_norm[2] * w)
    y1 = int(roi_norm[3] * h)

    cyan = (56, 189, 248)
    draw.rectangle([(x0, y0), (x1, y1)], fill=(*cyan, 16))

    dash = 12
    gap = 8
    for x in range(x0, x1, dash + gap):
        xe = min(x + dash, x1)
        draw.line([(x, y0), (xe, y0)], fill=(*cyan, 220), width=2)
        draw.line([(x, y1), (xe, y1)], fill=(*cyan, 220), width=2)
    for y in range(y0, y1, dash + gap):
        ye = min(y + dash, y1)
        draw.line([(x0, y), (x0, ye)], fill=(*cyan, 220), width=2)
        draw.line([(x1, y), (x1, ye)], fill=(*cyan, 220), width=2)

    corner = 20
    for cx, cy, dx, dy in [
        (x0, y0, 1, 1),
        (x1, y0, -1, 1),
        (x0, y1, 1, -1),
        (x1, y1, -1, -1),
    ]:
        draw.line([(cx, cy), (cx + dx * corner, cy)], fill=(*cyan, 255), width=4)
        draw.line([(cx, cy), (cx, cy + dy * corner)], fill=(*cyan, 255), width=4)

    font = _load_pil_font(max(12, min(16, int(w * 0.02))), bold=True)
    hint = "Center object inside target box"
    tb = draw.textbbox((0, 0), hint, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    hx = max(4, (x0 + x1 - tw) // 2)
    hy = max(6, min(h - th - 10, y1 - th - 12))
    draw.rounded_rectangle(
        [(hx - 10, hy - 5), (hx + tw + 10, hy + th + 6)],
        radius=7,
        fill=(11, 15, 23, 200),
        outline=(*cyan, 190),
        width=1,
    )
    draw.text((hx, hy - tb[1]), hint, font=font, fill=(248, 250, 252, 255))

    return Image.alpha_composite(base, overlay).convert("RGB")


def draw_pil_hud_banner(
    pil_img: Image.Image,
    text: str,
    dot_color: Tuple[int, int, int] = (56, 189, 248),
    text_color: Tuple[int, int, int] = (248, 250, 252),
    progress: Optional[float] = None,
    full_width_bar: bool = False,
) -> Image.Image:
    """Draw a sharp anti-aliased HUD pill or full-width banner onto an RGB PIL image."""
    base = pil_img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    w, h = base.size
    font_size = max(14, min(22, int(w * 0.026)))
    font = _load_pil_font(font_size, bold=True)

    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    if full_width_bar:
        bar_h = max(42, th + 20)
        draw.rectangle([(0, 0), (w, bar_h)], fill=(11, 15, 23, 224))
        draw.line([(0, bar_h - 1), (w, bar_h - 1)], fill=(*dot_color, 210), width=2)
        dot_r = 6
        dx = 16
        dy = bar_h // 2
        draw.ellipse([(dx - dot_r, dy - dot_r), (dx + dot_r, dy + dot_r)], fill=(*dot_color, 255))
        tx = dx + dot_r + 12
        ty = (bar_h - th) // 2 - bbox[1]
        draw.text((tx, ty), text, font=font, fill=(*text_color, 255))
    else:
        pad_x = 14
        pad_y = 8
        dot_r = 5
        pill_w = min(w - 24, pad_x * 2 + dot_r * 2 + 10 + tw)
        pill_h = th + pad_y * 2 + (8 if progress is not None else 0)
        x0 = 12
        y0 = max(10, h - pill_h - 12)
        x1, y1 = x0 + pill_w, y0 + pill_h

        draw.rounded_rectangle(
            [(x0, y0), (x1, y1)],
            radius=12,
            fill=(13, 18, 30, 215),
            outline=(*dot_color, 185),
            width=2,
        )
        cx = x0 + pad_x + dot_r
        cy = y0 + pad_y + th // 2
        draw.ellipse([(cx - dot_r, cy - dot_r), (cx + dot_r, cy + dot_r)], fill=(*dot_color, 255))
        tx = cx + dot_r + 10
        ty = y0 + pad_y - bbox[1]
        draw.text((tx, ty), text, font=font, fill=(*text_color, 255))

        if progress is not None:
            frac = max(0.0, min(1.0, float(progress)))
            bx0 = x0 + pad_x
            bx1 = x1 - pad_x
            by0 = y1 - 10
            by1 = y1 - 5
            draw.rounded_rectangle([(bx0, by0), (bx1, by1)], radius=3, fill=(35, 48, 71, 255))
            fill_x = bx0 + int((bx1 - bx0) * frac)
            if fill_x > bx0 + 2:
                draw.rounded_rectangle([(bx0, by0), (fill_x, by1)], radius=3, fill=(*dot_color, 255))

    return Image.alpha_composite(base, overlay).convert("RGB")


class OfflineSpeechWorker:
    """Dedicated offline TTS worker thread using pyttsx3."""

    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def speak(self, text: str) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(text)

    def _run(self) -> None:
        engine = None
        if pyttsx3 is not None:
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", 170)
            except Exception as exc:
                print(f"[TTS] pyttsx3 init failed: {exc}")
                engine = None

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if engine is not None:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as exc:
                    print(f"[TTS] Speech error: {exc}")

    def stop(self) -> None:
        self._stop_event.set()


class CameraStreamReader:
    """Background ESP32-CAM MJPEG or Local PC Webcam frame reader with live FPS."""

    def __init__(self, initial_mode: Optional[str] = None) -> None:
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq = 0
        self._connected = False
        self._mode = initial_mode or detect_initial_camera_mode()
        self._fps = 0.0
        self._last_frame_ts = 0.0
        self._stop_event = threading.Event()
        self._restart_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self._mode = mode
            self._latest_frame = None
            self._frame_seq += 1
            self._connected = False
            self._fps = 0.0
            self._last_frame_ts = 0.0
        self._restart_event.set()

    def reconnect(self) -> None:
        with self._lock:
            self._latest_frame = None
            self._frame_seq += 1
            self._connected = False
            self._fps = 0.0
            self._last_frame_ts = 0.0
        self._restart_event.set()

    def get_mode(self) -> str:
        with self._lock:
            return self._mode

    def get_fps(self) -> float:
        with self._lock:
            return self._fps if self._connected else 0.0

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], bool]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            return frame, self._connected

    def get_latest_frame_if_new(self, last_seq: int) -> Tuple[Optional[np.ndarray], bool, int]:
        """Return (frame, connected, seq) with zero copy when no new frame has arrived."""
        with self._lock:
            if not self._connected or self._latest_frame is None:
                return None, False, self._frame_seq
            if self._frame_seq == last_seq:
                return None, True, self._frame_seq
            return self._latest_frame, True, self._frame_seq

    def _record_frame(self, frame: np.ndarray) -> None:
        now = time.perf_counter()
        with self._lock:
            if self._last_frame_ts > 0.0:
                dt = now - self._last_frame_ts
                if dt > 0.001:
                    inst = min(120.0, 1.0 / dt)
                    self._fps = inst if self._fps <= 0.1 else (0.82 * self._fps + 0.18 * inst)
            self._last_frame_ts = now
            self._latest_frame = frame
            self._frame_seq += 1
            self._connected = True

    def _read_esp_mjpeg(self) -> None:
        conn = None
        try:
            conn = http.client.HTTPConnection("192.168.4.1", 81, timeout=2.5)
            conn.connect()
            if conn.sock is not None:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.sock.settimeout(3.0)
            conn.putrequest("GET", "/stream")
            conn.putheader("Connection", "close")
            conn.endheaders()
            resp = conn.getresponse()
            if resp.status != 200:
                raise OSError(f"HTTP {resp.status}")

            buf = bytearray()
            while not self._stop_event.is_set() and not self._restart_event.is_set():
                # read1() returns as soon as ANY bytes arrive (no buffer-fill stall)
                chunk = resp.read1(16384)
                if not chunk:
                    break
                buf.extend(chunk)

                # Drain all complete JPEGs in the buffer and decode ONLY the newest one
                latest_jpg: Optional[bytes] = None
                while True:
                    start = buf.find(b"\xff\xd8")
                    if start == -1:
                        if len(buf) > 16384:
                            del buf[:-2]
                        break
                    end = buf.find(b"\xff\xd9", start + 2)
                    if end == -1:
                        if start > 0:
                            del buf[:start]
                        break
                    latest_jpg = bytes(buf[start : end + 2])
                    del buf[: end + 2]

                if latest_jpg is not None:
                    arr = np.frombuffer(latest_jpg, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        self._record_frame(frame)

                if len(buf) > 512 * 1024:
                    del buf[: len(buf) - 65536]
        except Exception:
            with self._lock:
                self._connected = False
                self._fps = 0.0
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _read_webcam(self) -> None:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            with self._lock:
                self._connected = False
                self._fps = 0.0
            time.sleep(0.5)
            return
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        try:
            while not self._stop_event.is_set() and not self._restart_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    with self._lock:
                        self._connected = False
                        self._fps = 0.0
                    break
                self._record_frame(frame)
        finally:
            cap.release()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._restart_event.clear()
            with self._lock:
                mode = self._mode
            if mode == CAM_MODE_WEBCAM:
                self._read_webcam()
            else:
                self._read_esp_mjpeg()
            time.sleep(0.2)

    def stop(self) -> None:
        self._stop_event.set()
        self._restart_event.set()


class ThresholdSlider(tk.Canvas):
    """Custom smooth pill slider on Canvas for confidence threshold (15%..95%)."""

    def __init__(
        self,
        master: tk.Widget,
        variable: tk.DoubleVar,
        font_family: str,
        min_val: float = 15.0,
        max_val: float = 95.0,
        on_change=None,
    ) -> None:
        super().__init__(
            master,
            height=28,
            bg=PALETTE["card"],
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.variable = variable
        self.font_family = font_family
        self.min_val = min_val
        self.max_val = max_val
        self.on_change = on_change

        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._on_pointer)
        self.bind("<B1-Motion>", self._on_pointer)

    def _on_pointer(self, event: tk.Event) -> None:
        w = max(80, self.winfo_width())
        pad = 14
        usable = max(1, w - 2 * pad)
        frac = max(0.0, min(1.0, (event.x - pad) / usable))
        val = round(self.min_val + frac * (self.max_val - self.min_val))
        self.variable.set(float(val))
        self.redraw()
        if self.on_change:
            self.on_change(val)

    def redraw(self) -> None:
        self.delete("all")
        w = max(120, self.winfo_width())
        h = max(30, self.winfo_height())
        pad = 14
        cy = h // 2
        track_h = 8
        val = max(self.min_val, min(self.max_val, float(self.variable.get())))
        frac = (val - self.min_val) / (self.max_val - self.min_val)
        knob_x = pad + int((w - 2 * pad) * frac)

        self._round_rect(
            pad, cy - track_h // 2, w - pad, cy + track_h // 2, 4,
            fill=PALETTE["inset"], outline=PALETTE["border"]
        )
        if knob_x > pad + 4:
            self._round_rect(
                pad, cy - track_h // 2, knob_x, cy + track_h // 2, 4,
                fill=PALETTE["cyan"], outline=""
            )

        r = 9
        self.create_oval(
            knob_x - r - 2, cy - r - 2, knob_x + r + 2, cy + r + 2,
            fill=PALETTE["bg"], outline=""
        )
        self.create_oval(
            knob_x - r, cy - r, knob_x + r, cy + r,
            fill=PALETTE["text"], outline=PALETTE["cyan"], width=2
        )

    def _round_rect(self, x1: int, y1: int, x2: int, y2: int, r: int, **kwargs) -> int:
        pts = [
            x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
            x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
            x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
        ]
        return self.create_polygon(pts, smooth=True, **kwargs)


class ConfidenceBarsCanvas(tk.Canvas):
    """Live per-class peak YOLO confidence bars drawn smoothly on a Canvas."""

    def __init__(self, master: tk.Widget, font_family: str, mono_family: str) -> None:
        super().__init__(
            master,
            height=82,
            bg=PALETTE["inset"],
            highlightthickness=1,
            highlightbackground=PALETTE["border"],
            bd=0,
        )
        self.font_family = font_family
        self.mono_family = mono_family
        self._probs: List[Tuple[str, str, float]] = []
        self._threshold: float = 40.0
        self._trained: bool = False
        self.bind("<Configure>", lambda _e: self.redraw())

    def update_data(
        self, probs: List[Tuple[str, str, float]], threshold: float, trained: bool
    ) -> None:
        self._probs = probs
        self._threshold = threshold
        self._trained = trained
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        w = max(240, self.winfo_width())
        h = max(64, self.winfo_height())

        if not self._trained or not self._probs:
            self.create_text(
                w // 2,
                h // 2,
                text="Train or load a YOLO26n model to view live class scores",
                fill=PALETTE["text_muted"],
                font=(self.font_family, 10),
            )
            return

        items = self._probs[:4]
        row_h = max(18, min(26, (h - 10) // max(1, len(items))))
        top_pad = max(4, (h - row_h * len(items)) // 2)
        label_w = 138
        pct_w = 56
        bar_x0 = label_w + 10
        bar_x1 = max(bar_x0 + 60, w - pct_w - 12)
        bar_w = bar_x1 - bar_x0

        thresh_frac = max(0.0, min(1.0, self._threshold / 100.0))
        tx = bar_x0 + int(bar_w * thresh_frac)
        self.create_line(tx, 6, tx, h - 6, fill=PALETTE["amber"], dash=(3, 3), width=1)

        for idx, (slug, display, pct) in enumerate(items):
            cy = top_pad + idx * row_h + row_h // 2
            is_top = idx == 0
            above = pct >= self._threshold
            if is_top and above:
                bar_col = PALETTE["emerald"]
                txt_col = PALETTE["text"]
            elif is_top:
                bar_col = PALETTE["cyan"]
                txt_col = PALETTE["text"]
            else:
                bar_col = "#3b4f6e"
                txt_col = PALETTE["text_sec"]

            short_name = display if len(display) <= 16 else display[:15] + "…"
            self.create_text(
                12,
                cy,
                text=short_name,
                anchor=tk.W,
                fill=txt_col,
                font=(self.font_family, 10, "bold" if is_top else "normal"),
            )

            bh = 10
            self.create_rectangle(
                bar_x0, cy - bh // 2, bar_x1, cy + bh // 2,
                fill=PALETTE["card"], outline=""
            )
            fill_x = bar_x0 + int(bar_w * max(0.0, min(1.0, pct / 100.0)))
            if fill_x > bar_x0 + 2:
                self.create_rectangle(
                    bar_x0, cy - bh // 2, fill_x, cy + bh // 2,
                    fill=bar_col, outline=""
                )

            self.create_text(
                w - 10,
                cy,
                text=f"{pct:4.1f}%",
                anchor=tk.E,
                fill=PALETTE["emerald"] if (is_top and above) else PALETTE["text_sec"],
                font=(self.mono_family, 10, "bold" if is_top else "normal"),
            )


class BoxReviewDialog(tk.Toplevel):
    """Modal bounding box reviewer & interactive editor for dataset/<slug>/ images."""

    CANVAS_W = 700
    CANVAS_H = 480

    def __init__(self, parent: "ObstacleDashboardApp") -> None:
        super().__init__(parent.root)
        self.app = parent
        self.title("Review & Edit YOLO Bounding Boxes")
        self.configure(bg=PALETTE["bg"])
        self.geometry("760x640")
        self.minsize(680, 560)
        self.transient(parent.root)
        self.grab_set()
        apply_dark_titlebar(self)

        self.class_choices: List[Tuple[str, str]] = []
        for slug, disp in discover_dataset_classes():
            if slug in BACKGROUND_SLUGS:
                continue
            cdir = DATASET_DIR / slug
            if cdir.exists() and any(
                p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in cdir.iterdir()
            ):
                self.class_choices.append((slug, disp))

        self.current_slug: str = self.class_choices[0][0] if self.class_choices else ""
        self.images: List[Path] = []
        self.idx: int = 0
        self.current_box: Optional[Tuple[float, float, float, float]] = None
        self.has_saved_label: bool = False

        self._disp_rect: Tuple[int, int, int, int] = (0, 0, self.CANVAS_W, self.CANVAS_H)
        self._tk_photo: Optional[ImageTk.PhotoImage] = None
        self._drag_start: Optional[Tuple[int, int]] = None
        self._drag_rect_id: Optional[int] = None

        self.status_var = tk.StringVar(value="")
        self.counter_var = tk.StringVar(value="0 / 0")

        self._build_dialog()
        self._load_class_images()

        self.bind("<Left>", lambda _e: self._step(-1))
        self.bind("<Right>", lambda _e: self._step(1))
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _build_dialog(self) -> None:
        top = tk.Frame(self, bg=PALETTE["card"], padx=14, pady=10,
                       highlightbackground=PALETTE["border"], highlightthickness=1)
        top.pack(fill=tk.X, padx=14, pady=(12, 8))

        tk.Label(
            top, text="Class:", bg=PALETTE["card"], fg=PALETTE["text_sec"],
            font=self.app._f(11, bold=True)
        ).pack(side=tk.LEFT, padx=(0, 8))

        display_vals = [f"{disp} ({slug})" for slug, disp in self.class_choices]
        self.class_var = tk.StringVar(value=display_vals[0] if display_vals else "No object classes")
        self.class_combo = ttk.Combobox(
            top, textvariable=self.class_var, values=display_vals, state="readonly", width=26
        )
        self.class_combo.pack(side=tk.LEFT)
        self.class_combo.bind("<<ComboboxSelected>>", self._on_class_selected)

        tk.Label(
            top, textvariable=self.counter_var, bg=PALETTE["card"], fg=PALETTE["cyan"],
            font=self.app._f(11, bold=True, mono=True)
        ).pack(side=tk.RIGHT)

        # Canvas viewport
        canvas_wrap = tk.Frame(
            self, bg=PALETTE["viewport"],
            highlightbackground=PALETTE["border"], highlightthickness=1
        )
        canvas_wrap.pack(fill=tk.BOTH, expand=True, padx=14, pady=4)

        self.canvas = tk.Canvas(
            canvas_wrap,
            width=self.CANVAS_W,
            height=self.CANVAS_H,
            bg=PALETTE["viewport"],
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._render_current())
        self.canvas.bind("<Button-1>", self._on_drag_start)
        self.canvas.bind("<B1-Motion>", self._on_drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_drag_end)

        # Status line
        tk.Label(
            self, textvariable=self.status_var, bg=PALETTE["bg"], fg=PALETTE["text_sec"],
            font=self.app._f(10), anchor=tk.W
        ).pack(fill=tk.X, padx=16, pady=(4, 2))

        # Bottom controls
        bar = tk.Frame(self, bg=PALETTE["bg"], padx=14, pady=10)
        bar.pack(fill=tk.X)

        def mk_btn(text, cmd, bg, hover, fg="#ffffff"):
            b = tk.Button(
                bar, text=text, command=cmd, bg=bg, fg=fg,
                activebackground=hover, activeforeground=fg,
                relief=tk.FLAT, bd=0, padx=12, pady=6, cursor="hand2",
                font=self.app._f(10, bold=True),
            )
            self.app._bind_hover(b, bg, hover)
            return b

        mk_btn("◀ Prev", lambda: self._step(-1), PALETTE["pill_bg"], PALETTE["pill_hover"], PALETTE["text_sec"]).pack(side=tk.LEFT, padx=(0, 6))
        mk_btn("Next ▶", lambda: self._step(1), PALETTE["pill_bg"], PALETTE["pill_hover"], PALETTE["text_sec"]).pack(side=tk.LEFT, padx=(0, 14))

        mk_btn("Save Box", self._save_current_box, PALETTE["emerald_btn"], PALETTE["emerald_hover"]).pack(side=tk.LEFT, padx=(0, 6))
        mk_btn("Auto-Label", self._autolabel_current, PALETTE["cyan_btn"], PALETTE["cyan_hover"]).pack(side=tk.LEFT, padx=(0, 6))
        mk_btn("Delete Image", self._delete_current, PALETTE["rose_bg"], PALETTE["rose_hover"], "#fecdd3").pack(side=tk.LEFT)

        mk_btn("Close", self._close, PALETTE["pill_bg"], PALETTE["pill_hover"], PALETTE["text_sec"]).pack(side=tk.RIGHT)

    def _on_class_selected(self, _event=None) -> None:
        idx = self.class_combo.current()
        if 0 <= idx < len(self.class_choices):
            self.current_slug = self.class_choices[idx][0]
            self._load_class_images()

    def _load_class_images(self) -> None:
        self.images = []
        if self.current_slug:
            cdir = DATASET_DIR / self.current_slug
            if cdir.exists():
                self.images = sorted(
                    p for p in cdir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                )
        self.idx = 0
        self._load_current_meta()
        self._render_current()

    def _load_current_meta(self) -> None:
        if not self.images:
            self.current_box = None
            self.has_saved_label = False
            self.counter_var.set("0 / 0")
            self.status_var.set("No images in this class.")
            return
        self.idx = max(0, min(len(self.images) - 1, self.idx))
        img_path = self.images[self.idx]
        lbl_path = get_sidecar_label_path(img_path)
        boxes = load_yolo_boxes(lbl_path)
        if boxes:
            self.current_box = boxes[0]
            self.has_saved_label = True
            self.status_var.set(f"{img_path.name} — Drag on image to redraw box, or click Auto-Label.")
        else:
            self.current_box = (0.5, 0.5, 0.72, 0.72)
            self.has_saved_label = False
            self.status_var.set(f"{img_path.name} — No saved .txt label yet (showing default preview).")
        self.counter_var.set(f"{self.idx + 1} / {len(self.images)}  ·  {img_path.name}")

    def _render_current(self) -> None:
        self.canvas.delete("all")
        cw = max(200, self.canvas.winfo_width())
        ch = max(200, self.canvas.winfo_height())

        if not self.images:
            self.canvas.create_text(
                cw // 2, ch // 2, text="No images found for this class",
                fill=PALETTE["text_muted"], font=self.app._f(12)
            )
            return

        img_path = self.images[self.idx]
        try:
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                iw, ih = rgb.size
                scale = min((cw - 24) / float(iw), (ch - 24) / float(ih))
                nw = max(20, int(round(iw * scale)))
                nh = max(20, int(round(ih * scale)))
                ox = (cw - nw) // 2
                oy = (ch - nh) // 2
                self._disp_rect = (ox, oy, nw, nh)
                disp = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
                self._tk_photo = ImageTk.PhotoImage(disp)
                self.canvas.create_image(ox, oy, anchor=tk.NW, image=self._tk_photo)
        except Exception as exc:
            self.canvas.create_text(cw // 2, ch // 2, text=f"Error loading image: {exc}", fill=PALETTE["rose"])
            return

        if self.current_box is not None:
            xc, yc, bw, bh = self.current_box
            ox, oy, nw, nh = self._disp_rect
            x0 = ox + (xc - bw * 0.5) * nw
            y0 = oy + (yc - bh * 0.5) * nh
            x1 = ox + (xc + bw * 0.5) * nw
            y1 = oy + (yc + bh * 0.5) * nh
            outline_col = PALETTE["emerald"] if self.has_saved_label else PALETTE["amber"]
            dash = () if self.has_saved_label else (5, 4)
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=outline_col, width=3, dash=dash)

    def _step(self, delta: int) -> None:
        if not self.images:
            return
        self.idx = (self.idx + delta) % len(self.images)
        self._load_current_meta()
        self._render_current()

    def _on_drag_start(self, event: tk.Event) -> None:
        if not self.images:
            return
        self._drag_start = (event.x, event.y)
        if self._drag_rect_id is not None:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None

    def _on_drag_move(self, event: tk.Event) -> None:
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        if self._drag_rect_id is not None:
            self.canvas.delete(self._drag_rect_id)
        self._drag_rect_id = self.canvas.create_rectangle(
            x0, y0, event.x, event.y, outline=PALETTE["cyan"], width=2, dash=(4, 3)
        )

    def _on_drag_end(self, event: tk.Event) -> None:
        if self._drag_start is None or not self.images:
            return
        sx, sy = self._drag_start
        self._drag_start = None
        if self._drag_rect_id is not None:
            self.canvas.delete(self._drag_rect_id)
            self._drag_rect_id = None

        ox, oy, nw, nh = self._disp_rect
        x0 = max(0.0, min(1.0, (min(sx, event.x) - ox) / float(nw)))
        y0 = max(0.0, min(1.0, (min(sy, event.y) - oy) / float(nh)))
        x1 = max(0.0, min(1.0, (max(sx, event.x) - ox) / float(nw)))
        y1 = max(0.0, min(1.0, (max(sy, event.y) - oy) / float(nh)))
        if (x1 - x0) < 0.03 or (y1 - y0) < 0.03:
            return

        self.current_box = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0)
        self.has_saved_label = False
        self._render_current()
        self.status_var.set("New box drawn — click 'Save Box' to write .txt label.")

    def _save_current_box(self) -> None:
        if not self.images or self.current_box is None:
            return
        img_path = self.images[self.idx]
        save_yolo_boxes(get_sidecar_label_path(img_path), [self.current_box])
        self.has_saved_label = True
        self._render_current()
        self.status_var.set(f"Saved bounding box for {img_path.name}.")

    def _autolabel_current(self) -> None:
        if not self.images:
            return
        img_path = self.images[self.idx]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            return
        boxes = auto_label_image(img_bgr, self.current_slug, coco_model=None)
        if boxes:
            self.current_box = boxes[0]
            save_yolo_boxes(get_sidecar_label_path(img_path), boxes)
            self.has_saved_label = True
            self._render_current()
            self.status_var.set(f"Auto-labeled and saved box for {img_path.name}.")

    def _delete_current(self) -> None:
        if not self.images:
            return
        img_path = self.images[self.idx]
        if not messagebox.askyesno("Delete Image", f"Delete {img_path.name} and its label?", parent=self):
            return
        try:
            img_path.unlink(missing_ok=True)
            get_sidecar_label_path(img_path).unlink(missing_ok=True)
        except OSError:
            pass
        self.images.pop(self.idx)
        if self.idx >= len(self.images) and self.images:
            self.idx = len(self.images) - 1
        self._load_current_meta()
        self._render_current()
        self.app._refresh_dataset_ui(force=True)

    def _close(self) -> None:
        self.app._refresh_dataset_ui(force=True)
        self.grab_release()
        self.destroy()


class ObstacleDashboardApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.font_ui, self.font_mono = resolve_ui_fonts(root)

        self.root.title("ESP32 AI Obstacle Studio · YOLO26n")
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        win_w = min(1380, max(1080, int(sw * 0.94)))
        win_h = min(880, max(700, int(sh * 0.90)))
        pos_x = max(0, (sw - win_w) // 2)
        pos_y = max(0, (sh - win_h) // 2 - 12)
        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.minsize(min(1100, sw - 32), min(680, sh - 48))
        self.root.configure(bg=PALETTE["bg"])
        apply_dark_titlebar(self.root)

        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        self._ensure_csv_header()

        try:
            self.ai = OfflineYoloObstacleAI()
        except RuntimeError as exc:
            messagebox.showerror("Missing Offline YOLO26n Weights", str(exc))
            raise

        self.tts = OfflineSpeechWorker()
        initial_mode = detect_initial_camera_mode()
        self.cam = CameraStreamReader(initial_mode=initial_mode)

        self.ui_queue: queue.Queue[dict] = queue.Queue()
        self.stop_event = threading.Event()
        self.capturing = False
        self.capture_is_object = True
        self.capture_progress: Optional[Tuple[str, int, int]] = None
        self.training = False
        self.last_handled_seq = -1

        self._live_lock = threading.Lock()
        self.latest_live_label = "Untrained Model"
        self.latest_live_conf = 0.0
        self.latest_live_ms = 0.0
        self.latest_probs: List[Tuple[str, str, float]] = []
        self.latest_detections: List[Detection] = []
        self.latest_infer_size: Tuple[int, int] = (640, 480)
        self._infer_rev = 0
        self._last_render_sig: Optional[Tuple] = None

        # Camera view controls (aspect ratio, digital zoom, ESP32-CAM sensor preset & orientation)
        self.aspect_mode = "Fit"
        self.zoom_idx = 0
        self.esp_framesize = "svga"
        self.esp_hmirror = False
        self.esp_vflip = False
        self.zoom_label_var = tk.StringVar(value="1.0×")
        self.aspect_btn_var = tk.StringVar(value="Aspect: Fit")
        self.sensor_preset_var = tk.StringVar(value="4:3 SVGA (Full)")

        self.voice_enabled = True
        self.conf_threshold_var = tk.DoubleVar(value=40.0)
        self._conf_threshold_cached: float = 40.0
        self.thresh_badge_var = tk.StringVar(value="40%")
        self.train_epochs_var = tk.IntVar(value=15)
        self.epoch_btns: Dict[int, tk.Button] = {}

        self.cam_card_value_var = tk.StringVar(value="Connecting...")
        self.cam_card_sub_var = tk.StringVar(value=initial_mode)
        self.car_state_var = tk.StringVar(value="Waiting for Car")
        self.car_servo_var = tk.StringVar(value="Servo: -- deg  |  UDP :4210")
        self.distance_var = tk.StringVar(value="-- cm")
        self.distance_sub_var = tk.StringVar(value="Ultrasonic standby")
        self.last_detect_var = tk.StringVar(value="None yet")
        self.last_detect_sub_var = tk.StringVar(value="Click Identify or wait for obstacle")
        self.model_pill_var = tk.StringVar()
        self.train_status_var = tk.StringVar(value=self._initial_model_status())
        self.dataset_summary_var = tk.StringVar(value="")
        self.snap_caption_var = tk.StringVar(value="No snapshot selected")

        self.class_rows_container: Optional[tk.Frame] = None
        self.class_row_widgets: Dict[str, dict] = {}
        self.count_vars: Dict[str, tk.StringVar] = {}
        self.thumb_cache: Dict[str, Tuple[str, ImageTk.PhotoImage]] = {}
        self.dataset_signature: Tuple[Tuple[str, int, int], ...] = ()
        self.tree_row_files: Dict[str, str] = {}
        self.current_snapshot_file: Optional[str] = None
        self._last_external_poll_ts = 0.0

        self._build_ui()
        self._sync_camera_buttons()
        self._sync_epoch_buttons()
        self._refresh_dataset_ui(force=True)
        self._update_model_pill()
        self._load_recent_log_rows()

        self.infer_thread = threading.Thread(target=self._live_inference_loop, daemon=True)
        self.infer_thread.start()

        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.udp_bound = False
        try:
            self.udp_sock.bind(("0.0.0.0", UDP_PORT))
            self.udp_sock.settimeout(0.4)
            self.udp_bound = True
        except OSError as exc:
            self.car_state_var.set("UDP Port Busy")
            self.car_servo_var.set("Port 4210 in use (UI-Only)")
            print(f"[UDP] Could not bind port {UDP_PORT}: {exc}")

        if self.udp_bound:
            self.udp_thread = threading.Thread(target=self._udp_listener_loop, daemon=True)
            self.udp_thread.start()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._tick_ui()

    def _f(self, size: int, bold: bool = False, mono: bool = False) -> Tuple[str, int, str] | Tuple[str, int]:
        fam = self.font_mono if mono else self.font_ui
        return (fam, size, "bold") if bold else (fam, size)

    def _initial_model_status(self) -> str:
        with self.ai.lock:
            has_model = self.ai.model is not None
            classes = list(self.ai.class_names)
            backend = self.ai.runtime_backend
        if has_model and classes:
            names = ", ".join(format_class_slug(s) for s in classes)
            return f"YOLO26n ({backend}) active ({len(classes)} classes): {names}"
        return "YOLO26n untrained — capture object photos and click Train YOLO26n Detector."

    def _update_model_pill(self) -> None:
        with self.ai.lock:
            has_model = self.ai.model is not None
            n_cls = len(self.ai.class_names)
            backend = self.ai.runtime_backend
        if has_model and n_cls > 0:
            self.model_pill_var.set(f"●  YOLO26n · {backend}  ·  {n_cls} Classes")
            self.model_pill_lbl.configure(fg=PALETTE["emerald"])
        else:
            self.model_pill_var.set("○  YOLO26n Untrained")
            self.model_pill_lbl.configure(fg=PALETTE["amber"])

    def _ensure_csv_header(self) -> None:
        if not LOG_CSV_PATH.exists():
            with open(LOG_CSV_PATH, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    ["timestamp", "seq", "distance_cm", "object_label", "confidence_pct", "inference_ms", "snapshot_file"]
                )

    def _make_card(self, parent: tk.Widget, pad_x: int = 14, pad_y: int = 12) -> tk.Frame:
        return tk.Frame(
            parent,
            bg=PALETTE["card"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
            padx=pad_x,
            pady=pad_y,
        )

    def _bind_hover(self, btn: tk.Button, normal_bg: str, hover_bg: str) -> None:
        btn._normal_bg = normal_bg  # type: ignore[attr-defined]
        btn._hover_bg = hover_bg    # type: ignore[attr-defined]
        btn.bind("<Enter>", lambda _e, b=btn: b.configure(bg=b._hover_bg))   # type: ignore[attr-defined]
        btn.bind("<Leave>", lambda _e, b=btn: b.configure(bg=b._normal_bg))  # type: ignore[attr-defined]

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Studio.Treeview",
            background=PALETTE["inset"],
            foreground=PALETTE["text"],
            fieldbackground=PALETTE["inset"],
            borderwidth=0,
            rowheight=32,
            font=self._f(11),
        )
        style.configure(
            "Studio.Treeview.Heading",
            background=PALETTE["elevated"],
            foreground=PALETTE["text_sec"],
            relief="flat",
            borderwidth=0,
            padding=(8, 6),
            font=self._f(11, bold=True),
        )
        style.map(
            "Studio.Treeview",
            background=[("selected", PALETTE["cyan_btn"])],
            foreground=[("selected", "#ffffff")],
        )
        style.map(
            "Studio.Treeview.Heading",
            background=[("active", PALETTE["pill_hover"])],
        )
        style.configure(
            "Studio.Vertical.TScrollbar",
            background=PALETTE["elevated"],
            troughcolor=PALETTE["inset"],
            borderwidth=0,
            arrowcolor=PALETTE["text_muted"],
        )

        # ── Top Header Bar ────────────────────────────────────────────────────
        header = tk.Frame(
            self.root, bg=PALETTE["card"], padx=18, pady=7,
            highlightbackground=PALETTE["border"], highlightthickness=1
        )
        header.pack(fill=tk.X)

        title_wrap = tk.Frame(header, bg=PALETTE["card"])
        title_wrap.pack(side=tk.LEFT)
        tk.Label(
            title_wrap,
            text="ESP32 AI OBSTACLE STUDIO",
            bg=PALETTE["card"],
            fg=PALETTE["text"],
            font=self._f(16, bold=True),
        ).pack(side=tk.LEFT)
        tk.Label(
            title_wrap,
            text="  |  YOLO26n OpenVINO Offline Vision",
            bg=PALETTE["card"],
            fg=PALETTE["text_muted"],
            font=self._f(12),
        ).pack(side=tk.LEFT, pady=(2, 0))

        actions = tk.Frame(header, bg=PALETTE["card"])
        actions.pack(side=tk.RIGHT)

        self.model_pill_lbl = tk.Label(
            actions,
            textvariable=self.model_pill_var,
            bg=PALETTE["pill_bg"],
            fg=PALETTE["emerald"],
            font=self._f(11, bold=True),
            padx=14,
            pady=6,
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
        )
        self.model_pill_lbl.pack(side=tk.LEFT, padx=(0, 10))

        self.voice_btn = tk.Button(
            actions,
            text="Voice: ON",
            command=self._toggle_voice,
            bg=PALETTE["emerald_btn"],
            fg="#ffffff",
            activebackground=PALETTE["emerald_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            padx=14,
            pady=6,
            cursor="hand2",
            font=self._f(11, bold=True),
        )
        self.voice_btn.pack(side=tk.LEFT, padx=(0, 8))
        self._bind_hover(self.voice_btn, PALETTE["emerald_btn"], PALETTE["emerald_hover"])

        snap_dir_btn = tk.Button(
            actions,
            text="Snapshots Folder",
            command=self._open_snapshots_folder,
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            activebackground=PALETTE["pill_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            padx=14,
            pady=6,
            cursor="hand2",
            font=self._f(11, bold=True),
        )
        snap_dir_btn.pack(side=tk.LEFT)
        self._bind_hover(snap_dir_btn, PALETTE["pill_bg"], PALETTE["pill_hover"])

        # ── 4-Card Telemetry Strip ────────────────────────────────────────────
        tele_strip = tk.Frame(self.root, bg=PALETTE["bg"], padx=14, pady=7)
        tele_strip.pack(fill=tk.X)
        for col in range(4):
            tele_strip.grid_columnconfigure(col, weight=1, uniform="tele")

        self.cam_card_lbl = self._build_tele_card(
            tele_strip, 0, "CAMERA SOURCE", self.cam_card_value_var, self.cam_card_sub_var, PALETTE["cyan"]
        )
        self.car_card_lbl = self._build_tele_card(
            tele_strip, 1, "CAR TELEMETRY", self.car_state_var, self.car_servo_var, PALETTE["text_sec"]
        )
        self.dist_card_lbl = self._build_tele_card(
            tele_strip, 2, "OBSTACLE DISTANCE", self.distance_var, self.distance_sub_var, PALETTE["amber"]
        )
        self.detect_card_lbl = self._build_tele_card(
            tele_strip, 3, "LATEST DETECTION", self.last_detect_var, self.last_detect_sub_var, PALETTE["emerald"]
        )

        # ── Main Content Split ────────────────────────────────────────────────
        main = tk.Frame(self.root, bg=PALETTE["bg"], padx=14, pady=0)
        main.pack(fill=tk.BOTH, expand=True, pady=(0, 14))

        self.right_sidebar = tk.Frame(main, bg=PALETTE["bg"], width=488)
        self.right_sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        self.right_sidebar.pack_propagate(False)

        self.left_main = tk.Frame(main, bg=PALETTE["bg"])
        self.left_main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_left_column(self.left_main)
        self._build_right_sidebar(self.right_sidebar)

    def _build_tele_card(
        self,
        parent: tk.Frame,
        col: int,
        title: str,
        value_var: tk.StringVar,
        sub_var: tk.StringVar,
        accent: str,
    ) -> tk.Label:
        padx = (0, 6) if col == 0 else ((6, 0) if col == 3 else (6, 6))
        card = self._make_card(parent, pad_x=12, pad_y=7)
        card.grid(row=0, column=col, sticky="nsew", padx=padx)

        tk.Label(
            card, text=title, bg=PALETTE["card"], fg=PALETTE["text_muted"],
            font=self._f(9, bold=True), anchor=tk.W
        ).pack(fill=tk.X)
        val_lbl = tk.Label(
            card, textvariable=value_var, bg=PALETTE["card"], fg=accent,
            font=self._f(15, bold=True), anchor=tk.W
        )
        val_lbl.pack(fill=tk.X, pady=(1, 1))
        tk.Label(
            card, textvariable=sub_var, bg=PALETTE["card"], fg=PALETTE["text_sec"],
            font=self._f(9), anchor=tk.W
        ).pack(fill=tk.X)
        return val_lbl

    def _build_left_column(self, parent: tk.Frame) -> None:
        log_card = self._make_card(parent, pad_x=14, pad_y=12)
        log_card.pack(side=tk.BOTTOM, fill=tk.X, pady=(12, 0))

        log_hdr = tk.Frame(log_card, bg=PALETTE["card"])
        log_hdr.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            log_hdr,
            text="Obstacle Detection Log & Snapshot Preview",
            bg=PALETTE["card"],
            fg=PALETTE["text"],
            font=self._f(13, bold=True),
        ).pack(side=tk.LEFT)
        tk.Label(
            log_hdr,
            text="Click any row to inspect saved snapshot",
            bg=PALETTE["card"],
            fg=PALETTE["text_muted"],
            font=self._f(10),
        ).pack(side=tk.RIGHT)

        log_body = tk.Frame(log_card, bg=PALETTE["card"])
        log_body.pack(fill=tk.X)

        preview_box = tk.Frame(
            log_body,
            bg=PALETTE["inset"],
            width=232,
            height=176,
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
            padx=6,
            pady=6,
        )
        preview_box.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        preview_box.pack_propagate(False)

        self.snap_img_lbl = tk.Label(
            preview_box,
            bg=PALETTE["viewport"],
            fg=PALETTE["text_muted"],
            text="Snapshot Preview",
            font=self._f(10),
        )
        self.snap_img_lbl.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            preview_box,
            textvariable=self.snap_caption_var,
            bg=PALETTE["inset"],
            fg=PALETTE["text_sec"],
            font=self._f(9, mono=True),
            anchor=tk.CENTER,
        ).pack(fill=tk.X, pady=(5, 0))

        table_wrap = tk.Frame(log_body, bg=PALETTE["inset"])
        table_wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        cols = ("time", "label", "conf", "dist", "ms")
        self.tree = ttk.Treeview(
            table_wrap,
            columns=cols,
            show="headings",
            height=5,
            style="Studio.Treeview",
        )
        for col, title, w, anchor in [
            ("time", "Time", 88, tk.CENTER),
            ("label", "Detected Object", 185, tk.W),
            ("conf", "Confidence", 104, tk.CENTER),
            ("dist", "Distance", 96, tk.CENTER),
            ("ms", "AI Speed", 90, tk.CENTER),
        ]:
            self.tree.heading(col, text=title)
            self.tree.column(col, width=w, minwidth=70, anchor=anchor)

        self.tree.tag_configure("odd", background=PALETTE["inset"])
        self.tree.tag_configure("even", background="#121928")

        scroll = ttk.Scrollbar(
            table_wrap, orient=tk.VERTICAL, command=self.tree.yview,
            style="Studio.Vertical.TScrollbar"
        )
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        cam_card = self._make_card(parent, pad_x=14, pad_y=12)
        cam_card.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        toolbar = tk.Frame(cam_card, bg=PALETTE["card"])
        toolbar.pack(fill=tk.X, pady=(0, 10))

        self.esp_cam_btn = tk.Button(
            toolbar,
            text="ESP32-CAM Wi-Fi",
            command=lambda: self._switch_camera(CAM_MODE_ESP32),
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            relief=tk.FLAT,
            bd=0,
            padx=14,
            pady=7,
            cursor="hand2",
            font=self._f(11, bold=True),
        )
        self.esp_cam_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.webcam_btn = tk.Button(
            toolbar,
            text="Local PC Webcam",
            command=lambda: self._switch_camera(CAM_MODE_WEBCAM),
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            relief=tk.FLAT,
            bd=0,
            padx=14,
            pady=7,
            cursor="hand2",
            font=self._f(11, bold=True),
        )
        self.webcam_btn.pack(side=tk.LEFT, padx=(0, 8))

        reconnect_btn = tk.Button(
            toolbar,
            text="Reconnect",
            command=self._reconnect_camera,
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            activebackground=PALETTE["pill_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            padx=12,
            pady=7,
            cursor="hand2",
            font=self._f(11),
        )
        reconnect_btn.pack(side=tk.LEFT)
        self._bind_hover(reconnect_btn, PALETTE["pill_bg"], PALETTE["pill_hover"])

        identify_btn = tk.Button(
            toolbar,
            text="Identify & Snapshot Now",
            command=self._manual_test_identify,
            bg=PALETTE["cyan_btn"],
            fg="#ffffff",
            activebackground=PALETTE["cyan_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            padx=16,
            pady=7,
            cursor="hand2",
            font=self._f(11, bold=True),
        )
        identify_btn.pack(side=tk.RIGHT)
        self._bind_hover(identify_btn, PALETTE["cyan_btn"], PALETTE["cyan_hover"])

        # Slim second row: Aspect ratio, Digital Zoom, and ESP32-CAM sensor preset / flip controls
        view_bar = tk.Frame(cam_card, bg=PALETTE["card"])
        view_bar.pack(fill=tk.X, pady=(0, 8))

        self.aspect_btn = tk.Button(
            view_bar,
            textvariable=self.aspect_btn_var,
            command=self._toggle_aspect_mode,
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            activebackground=PALETTE["pill_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
            font=self._f(10),
        )
        self.aspect_btn.pack(side=tk.LEFT, padx=(0, 8))
        self._bind_hover(self.aspect_btn, PALETTE["pill_bg"], PALETTE["pill_hover"])

        zoom_lbl = tk.Label(view_bar, text="Zoom:", bg=PALETTE["card"], fg=PALETTE["text_muted"], font=self._f(10))
        zoom_lbl.pack(side=tk.LEFT, padx=(0, 4))

        zoom_out_btn = tk.Button(
            view_bar,
            text="−",
            command=lambda: self._step_zoom(-1),
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            activebackground=PALETTE["pill_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            width=2,
            pady=3,
            cursor="hand2",
            font=self._f(10, bold=True),
        )
        zoom_out_btn.pack(side=tk.LEFT)

        tk.Label(
            view_bar,
            textvariable=self.zoom_label_var,
            bg=PALETTE["inset"],
            fg=PALETTE["cyan"],
            width=5,
            pady=3,
            font=self._f(10, bold=True),
        ).pack(side=tk.LEFT, padx=3)

        zoom_in_btn = tk.Button(
            view_bar,
            text="+",
            command=lambda: self._step_zoom(1),
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            activebackground=PALETTE["pill_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            width=2,
            pady=3,
            cursor="hand2",
            font=self._f(10, bold=True),
        )
        zoom_in_btn.pack(side=tk.LEFT, padx=(0, 12))

        sensor_lbl = tk.Label(view_bar, text="ESP32:", bg=PALETTE["card"], fg=PALETTE["text_muted"], font=self._f(10))
        sensor_lbl.pack(side=tk.LEFT, padx=(0, 4))

        preset_labels = [lbl for _, lbl in ESP32_SENSOR_PRESETS]
        self.sensor_menu = tk.OptionMenu(
            view_bar,
            self.sensor_preset_var,
            *preset_labels,
            command=self._on_sensor_preset_changed,
        )
        self.sensor_menu.configure(
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            activebackground=PALETTE["pill_hover"],
            activeforeground="#ffffff",
            highlightthickness=0,
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=3,
            font=self._f(10),
        )
        self.sensor_menu["menu"].configure(
            bg=PALETTE["inset"],
            fg=PALETTE["text"],
            activebackground=PALETTE["cyan_btn"],
            activeforeground="#ffffff",
            font=self._f(10),
        )
        self.sensor_menu.pack(side=tk.LEFT, padx=(0, 8))

        self.mirror_btn = tk.Button(
            view_bar,
            text="Mirror",
            command=self._toggle_esp_mirror,
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            activebackground=PALETTE["pill_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            padx=9,
            pady=4,
            cursor="hand2",
            font=self._f(10),
        )
        self.mirror_btn.pack(side=tk.LEFT, padx=(0, 4))

        self.flip_btn = tk.Button(
            view_bar,
            text="Flip",
            command=self._toggle_esp_flip,
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            activebackground=PALETTE["pill_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            padx=9,
            pady=4,
            cursor="hand2",
            font=self._f(10),
        )
        self.flip_btn.pack(side=tk.LEFT)

        self.video_container = tk.Frame(
            cam_card,
            bg=PALETTE["viewport"],
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
        )
        self.video_container.pack(fill=tk.BOTH, expand=True)
        self.video_container.pack_propagate(False)

        self.video_label = tk.Label(
            self.video_container,
            bg=PALETTE["viewport"],
            fg=PALETTE["text_muted"],
            text="Starting camera stream...",
            font=self._f(14),
            justify=tk.CENTER,
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

    def _build_right_sidebar(self, outer_parent: tk.Frame) -> None:
        sb_scroll = ttk.Scrollbar(
            outer_parent, orient=tk.VERTICAL, style="Studio.Vertical.TScrollbar"
        )
        sb_canvas = tk.Canvas(
            outer_parent,
            bg=PALETTE["bg"],
            highlightthickness=0,
            bd=0,
            yscrollcommand=sb_scroll.set,
        )
        sb_scroll.configure(command=sb_canvas.yview)
        sb_scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 0))
        sb_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        parent = tk.Frame(sb_canvas, bg=PALETTE["bg"])
        win_id = sb_canvas.create_window((0, 0), window=parent, anchor=tk.NW)
        self.sidebar_canvas = sb_canvas
        self.sidebar_inner = parent

        parent.bind("<Configure>", lambda _e: sb_canvas.configure(scrollregion=sb_canvas.bbox("all")))
        sb_canvas.bind("<Configure>", lambda e: sb_canvas.itemconfigure(win_id, width=e.width))

        def _on_mousewheel(event: tk.Event) -> None:
            if sb_canvas.bbox("all") and sb_canvas.bbox("all")[3] > sb_canvas.winfo_height():
                sb_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        outer_parent.bind("<Enter>", lambda _e: sb_canvas.bind_all("<MouseWheel>", _on_mousewheel))
        outer_parent.bind("<Leave>", lambda _e: sb_canvas.unbind_all("<MouseWheel>"))

        conf_card = self._make_card(parent, pad_x=12, pad_y=8)
        conf_card.pack(fill=tk.X, pady=(0, 8))

        conf_hdr = tk.Frame(conf_card, bg=PALETTE["card"])
        conf_hdr.pack(fill=tk.X, pady=(0, 5))
        tk.Label(
            conf_hdr,
            text="Live AI Confidence",
            bg=PALETTE["card"],
            fg=PALETTE["text"],
            font=self._f(12, bold=True),
        ).pack(side=tk.LEFT)
        tk.Label(
            conf_hdr,
            text="Peak per class",
            bg=PALETTE["card"],
            fg=PALETTE["text_muted"],
            font=self._f(9),
        ).pack(side=tk.RIGHT)

        self.conf_bars = ConfidenceBarsCanvas(conf_card, self.font_ui, self.font_mono)
        self.conf_bars.pack(fill=tk.X, pady=(0, 6))

        thresh_hdr = tk.Frame(conf_card, bg=PALETTE["card"])
        thresh_hdr.pack(fill=tk.X)
        tk.Label(
            thresh_hdr,
            text="Confidence Threshold (Ignore below)",
            bg=PALETTE["card"],
            fg=PALETTE["text_sec"],
            font=self._f(9, bold=True),
        ).pack(side=tk.LEFT)
        tk.Label(
            thresh_hdr,
            textvariable=self.thresh_badge_var,
            bg=PALETTE["pill_bg"],
            fg=PALETTE["cyan"],
            font=self._f(10, bold=True, mono=True),
            padx=8,
            pady=1,
        ).pack(side=tk.RIGHT)

        slider_row = tk.Frame(conf_card, bg=PALETTE["card"])
        slider_row.pack(fill=tk.X, pady=(3, 0))
        self.slider_row = slider_row

        minus_btn = tk.Button(
            slider_row,
            text="-5%",
            command=lambda: self._nudge_threshold(-5),
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=2,
            cursor="hand2",
            font=self._f(9, bold=True),
        )
        minus_btn.pack(side=tk.LEFT)
        self._bind_hover(minus_btn, PALETTE["pill_bg"], PALETTE["pill_hover"])

        # Pack plus_btn BEFORE expand=True slider so it never clips off the right edge
        plus_btn = tk.Button(
            slider_row,
            text="+5%",
            command=lambda: self._nudge_threshold(5),
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=2,
            cursor="hand2",
            font=self._f(9, bold=True),
        )
        plus_btn.pack(side=tk.RIGHT)
        self._bind_hover(plus_btn, PALETTE["pill_bg"], PALETTE["pill_hover"])
        self.plus_btn = plus_btn

        self.thresh_slider = ThresholdSlider(
            slider_row,
            self.conf_threshold_var,
            self.font_ui,
            on_change=self._on_slider_threshold_change,
        )
        self.thresh_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        # Card 2: Dataset & YOLO26n Object Trainer
        trainer_card = self._make_card(parent, pad_x=12, pad_y=8)
        trainer_card.pack(fill=tk.BOTH, expand=True)

        tr_hdr = tk.Frame(trainer_card, bg=PALETTE["card"])
        tr_hdr.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            tr_hdr,
            text="YOLO26n Dataset",
            bg=PALETTE["card"],
            fg=PALETTE["text"],
            font=self._f(12, bold=True),
        ).pack(side=tk.LEFT)
        tk.Label(
            tr_hdr,
            textvariable=self.dataset_summary_var,
            bg=PALETTE["card"],
            fg=PALETTE["cyan"],
            font=self._f(9, bold=True),
        ).pack(side=tk.RIGHT)

        self.class_rows_container = tk.Frame(trainer_card, bg=PALETTE["card"])
        self.class_rows_container.pack(fill=tk.X)

        # Compact Epochs preset row
        epoch_row = tk.Frame(trainer_card, bg=PALETTE["card"])
        epoch_row.pack(fill=tk.X, pady=(5, 0))
        tk.Label(
            epoch_row,
            text="Epochs:",
            bg=PALETTE["card"],
            fg=PALETTE["text_sec"],
            font=self._f(9, bold=True),
        ).pack(side=tk.LEFT, padx=(0, 6))

        for ep_val, ep_label in EPOCH_PRESETS:
            eb = tk.Button(
                epoch_row,
                text=ep_label,
                command=lambda v=ep_val: self._select_epochs(v),
                bg=PALETTE["pill_bg"],
                fg=PALETTE["text_sec"],
                relief=tk.FLAT,
                bd=0,
                padx=8,
                pady=2,
                cursor="hand2",
                font=self._f(9, bold=True),
            )
            eb.pack(side=tk.LEFT, padx=(0, 5))
            self.epoch_btns[ep_val] = eb

        train_btn = tk.Button(
            trainer_card,
            text="Train YOLO26n Detector",
            command=self._start_training,
            bg=PALETTE["emerald_btn"],
            fg="#ffffff",
            activebackground=PALETTE["emerald_hover"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            pady=7,
            cursor="hand2",
            font=self._f(11, bold=True),
        )
        train_btn.pack(fill=tk.X, pady=(6, 6))
        self._bind_hover(train_btn, PALETTE["emerald_btn"], PALETTE["emerald_hover"])

        self.status_lbl = tk.Label(
            trainer_card,
            textvariable=self.train_status_var,
            bg=PALETTE["inset"],
            fg=PALETTE["text_sec"],
            wraplength=436,
            justify=tk.LEFT,
            anchor=tk.W,
            padx=9,
            pady=5,
            font=self._f(9),
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
        )
        self.status_lbl.pack(fill=tk.X, pady=(0, 6))

        footer_btns = tk.Frame(trainer_card, bg=PALETTE["card"])
        footer_btns.pack(fill=tk.X)
        self.footer_btns = footer_btns

        review_btn = tk.Button(
            footer_btns,
            text="Review Boxes",
            command=self._open_box_reviewer,
            bg=PALETTE["elevated"],
            fg=PALETTE["cyan"],
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=4,
            cursor="hand2",
            font=self._f(9, bold=True),
        )
        review_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self._bind_hover(review_btn, PALETTE["elevated"], PALETTE["pill_hover"])

        reload_btn = tk.Button(
            footer_btns,
            text="Reload Model",
            command=self._manual_reload_model,
            bg=PALETTE["pill_bg"],
            fg=PALETTE["text_sec"],
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=4,
            cursor="hand2",
            font=self._f(9, bold=True),
        )
        reload_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self._bind_hover(reload_btn, PALETTE["pill_bg"], PALETTE["pill_hover"])

        clear_all_btn = tk.Button(
            footer_btns,
            text="Reset Photos...",
            command=self._clear_dataset,
            bg=PALETTE["rose_bg"],
            fg="#fecdd3",
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=4,
            cursor="hand2",
            font=self._f(9),
        )
        clear_all_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))
        self._bind_hover(clear_all_btn, PALETTE["rose_bg"], PALETTE["rose_hover"])

    def _select_epochs(self, epochs: int) -> None:
        self.train_epochs_var.set(epochs)
        self._sync_epoch_buttons()

    def _sync_epoch_buttons(self) -> None:
        sel = int(self.train_epochs_var.get())
        for val, btn in self.epoch_btns.items():
            if val == sel:
                btn.configure(bg=PALETTE["cyan_btn"], fg="#ffffff")
                self._bind_hover(btn, PALETTE["cyan_btn"], PALETTE["cyan_hover"])
            else:
                btn.configure(bg=PALETTE["pill_bg"], fg=PALETTE["text_sec"])
                self._bind_hover(btn, PALETTE["pill_bg"], PALETTE["pill_hover"])

    def _open_box_reviewer(self) -> None:
        if self.capturing or self.training:
            return
        BoxReviewDialog(self)

    def _toggle_voice(self) -> None:
        self.voice_enabled = not self.voice_enabled
        if self.voice_enabled:
            self.voice_btn.configure(text="Voice: ON", bg=PALETTE["emerald_btn"])
            self._bind_hover(self.voice_btn, PALETTE["emerald_btn"], PALETTE["emerald_hover"])
        else:
            self.voice_btn.configure(text="Voice: OFF", bg=PALETTE["pill_bg"])
            self._bind_hover(self.voice_btn, PALETTE["pill_bg"], PALETTE["pill_hover"])

    def _open_snapshots_folder(self) -> None:
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(SNAPSHOTS_DIR))

    def _on_slider_threshold_change(self, val: float) -> None:
        self._conf_threshold_cached = float(val)
        self.thresh_badge_var.set(f"{int(val)}%")

    def _nudge_threshold(self, delta: int) -> None:
        val = max(15.0, min(95.0, float(self.conf_threshold_var.get()) + delta))
        self._conf_threshold_cached = val
        self.conf_threshold_var.set(val)
        self.thresh_badge_var.set(f"{int(val)}%")
        self.thresh_slider.redraw()

    def _switch_camera(self, mode: str) -> None:
        if self.cam.get_mode() != mode:
            self.cam.set_mode(mode)
        self._sync_camera_buttons()

    def _reconnect_camera(self) -> None:
        self.cam.reconnect()
        self.cam_card_value_var.set("Reconnecting...")

    def _sync_camera_buttons(self) -> None:
        mode = self.cam.get_mode()
        if mode == CAM_MODE_ESP32:
            self.esp_cam_btn.configure(bg=PALETTE["cyan_btn"], fg="#ffffff")
            self._bind_hover(self.esp_cam_btn, PALETTE["cyan_btn"], PALETTE["cyan_hover"])
            self.webcam_btn.configure(bg=PALETTE["pill_bg"], fg=PALETTE["text_sec"])
            self._bind_hover(self.webcam_btn, PALETTE["pill_bg"], PALETTE["pill_hover"])
        else:
            self.webcam_btn.configure(bg=PALETTE["cyan_btn"], fg="#ffffff")
            self._bind_hover(self.webcam_btn, PALETTE["cyan_btn"], PALETTE["cyan_hover"])
            self.esp_cam_btn.configure(bg=PALETTE["pill_bg"], fg=PALETTE["text_sec"])
            self._bind_hover(self.esp_cam_btn, PALETTE["pill_bg"], PALETTE["pill_hover"])

    def _scan_dataset_state(self) -> Tuple[List[Tuple[str, str, int, Optional[Path]]], Tuple[Tuple[str, int, int], ...]]:
        classes = discover_dataset_classes()
        rows: List[Tuple[str, str, int, Optional[Path]]] = []
        sig: List[Tuple[str, int, int]] = []
        for slug, display in classes:
            cdir = DATASET_DIR / slug
            imgs: List[Path] = []
            if cdir.exists():
                imgs = sorted(
                    p for p in cdir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                )
            sample = imgs[-1] if imgs else None
            mtime_ns = 0
            if sample is not None:
                try:
                    mtime_ns = sample.stat().st_mtime_ns
                except OSError:
                    mtime_ns = 0
            rows.append((slug, display, len(imgs), sample))
            sig.append((slug, len(imgs), mtime_ns))
        return rows, tuple(sig)

    def _get_class_thumb(self, slug: str, sample: Optional[Path]) -> Optional[ImageTk.PhotoImage]:
        if sample is None:
            return None
        key = str(sample)
        cached = self.thumb_cache.get(slug)
        if cached and cached[0] == key:
            return cached[1]
        try:
            with Image.open(sample) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((30, 22), Image.Resampling.LANCZOS)
                bg = Image.new("RGB", (30, 22), (14, 20, 32))
                bg.paste(rgb, ((30 - rgb.width) // 2, (22 - rgb.height) // 2))
                tk_img = ImageTk.PhotoImage(bg)
                self.thumb_cache[slug] = (key, tk_img)
                return tk_img
        except Exception:
            return None

    def _refresh_dataset_ui(self, force: bool = False) -> bool:
        rows, sig = self._scan_dataset_state()
        if not force and sig == self.dataset_signature:
            self._refresh_trained_badges()
            return False
        self.dataset_signature = sig

        total_imgs = sum(c for _, _, c, _ in rows)
        active_dirs = sum(1 for _, _, c, _ in rows if c > 0)
        self.dataset_summary_var.set(f"{total_imgs} imgs · {active_dirs} classes")

        existing_slugs = [slug for slug, _, _, _ in rows]
        if self.class_rows_container is not None and list(self.class_row_widgets.keys()) != existing_slugs:
            for child in self.class_rows_container.winfo_children():
                child.destroy()
            self.class_row_widgets.clear()
            self.count_vars.clear()

            for slug, display, _, _ in rows:
                self._create_class_row(slug, display)

        with self.ai.lock:
            trained_set = set(self.ai.class_names)

        for slug, display, count, sample in rows:
            w = self.class_row_widgets.get(slug)
            if not w:
                continue
            self.count_vars[slug].set(f"{count} imgs")
            is_trained = slug in trained_set or (slug in BACKGROUND_SLUGS and count > 0 and bool(trained_set))
            w["badge"].configure(
                text="✓" if is_trained else "•",
                fg=PALETTE["emerald"] if is_trained else PALETTE["text_muted"],
            )
            thumb = self._get_class_thumb(slug, sample)
            if thumb is not None:
                w["thumb"].configure(image=thumb, text="")
                w["thumb"].image = thumb
            else:
                w["thumb"].configure(image="", text="—")
                w["thumb"].image = None
        return True

    def _refresh_trained_badges(self) -> None:
        with self.ai.lock:
            trained_set = set(self.ai.class_names)
        for slug, w in self.class_row_widgets.items():
            is_trained = slug in trained_set or (slug in BACKGROUND_SLUGS and bool(trained_set))
            w["badge"].configure(
                text="✓" if is_trained else "•",
                fg=PALETTE["emerald"] if is_trained else PALETTE["text_muted"],
            )

    def _create_class_row(self, slug: str, display: str) -> None:
        assert self.class_rows_container is not None
        row = tk.Frame(
            self.class_rows_container,
            bg=PALETTE["inset"],
            padx=7,
            pady=2,
            highlightbackground=PALETTE["border"],
            highlightthickness=1,
        )
        row.pack(fill=tk.X, pady=2)

        thumb_wrap = tk.Frame(row, bg=PALETTE["viewport"], width=30, height=22)
        thumb_wrap.pack(side=tk.LEFT, padx=(0, 6))
        thumb_wrap.pack_propagate(False)
        thumb_lbl = tk.Label(
            thumb_wrap, bg=PALETTE["viewport"], fg=PALETTE["text_muted"],
            text="—", font=self._f(8)
        )
        thumb_lbl.pack(fill=tk.BOTH, expand=True)

        badge_lbl = tk.Label(
            row, text="•", bg=PALETTE["inset"], fg=PALETTE["text_muted"],
            font=self._f(11, bold=True), width=2
        )
        badge_lbl.pack(side=tk.LEFT)

        name_lbl = tk.Label(
            row, text=display, bg=PALETTE["inset"], fg=PALETTE["text"],
            font=self._f(10, bold=True), anchor=tk.W
        )
        name_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        clear_btn = tk.Button(
            row,
            text="✕",
            command=lambda s=slug, d=display: self._clear_single_class(s, d),
            bg=PALETTE["inset"],
            fg=PALETTE["text_muted"],
            activebackground=PALETTE["rose_bg"],
            activeforeground="#fecdd3",
            relief=tk.FLAT,
            bd=0,
            padx=5,
            pady=1,
            cursor="hand2",
            font=self._f(9, bold=True),
        )
        clear_btn.pack(side=tk.RIGHT, padx=(4, 0))
        self._bind_hover(clear_btn, PALETTE["inset"], PALETTE["rose_bg"])

        cap_btn = tk.Button(
            row,
            text="+30",
            command=lambda s=slug, d=display: self._start_capture(s, d),
            bg=PALETTE["elevated"],
            fg=PALETTE["cyan"],
            activebackground=PALETTE["cyan_btn"],
            activeforeground="#ffffff",
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=2,
            cursor="hand2",
            font=self._f(9, bold=True),
        )
        cap_btn.pack(side=tk.RIGHT, padx=(5, 0))
        self._bind_hover(cap_btn, PALETTE["elevated"], PALETTE["cyan_btn"])

        cvar = tk.StringVar(value="0 imgs")
        self.count_vars[slug] = cvar
        cnt_lbl = tk.Label(
            row,
            textvariable=cvar,
            bg=PALETTE["inset"],
            fg=PALETTE["text_sec"],
            font=self._f(9, mono=True),
            width=8,
            anchor=tk.E,
        )
        cnt_lbl.pack(side=tk.RIGHT)

        self.class_row_widgets[slug] = {
            "row": row,
            "thumb": thumb_lbl,
            "badge": badge_lbl,
            "count": cnt_lbl,
        }

    def _start_capture(self, slug: str, display: str) -> None:
        if self.capturing or self.training:
            return
        self.capturing = True
        self.capture_is_object = slug not in BACKGROUND_SLUGS
        self.capture_progress = (display, 0, CAPTURE_FRAMES_PER_CLICK)
        self.train_status_var.set(f"Capturing {CAPTURE_FRAMES_PER_CLICK} frames for {display}...")

        def worker() -> None:
            saved = 0
            target_dir = DATASET_DIR / slug
            target_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(1, CAPTURE_FRAMES_PER_CLICK + 1):
                frame, ok = self.cam.get_latest_frame()
                if ok and frame is not None:
                    fname = target_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                    cv2.imwrite(str(fname), frame)
                    lbl_path = get_sidecar_label_path(fname)
                    if slug in BACKGROUND_SLUGS:
                        save_yolo_boxes(lbl_path, [])
                    else:
                        boxes = auto_label_image(frame, slug, coco_model=None, roi_hint=CAPTURE_ROI_NORM)
                        save_yolo_boxes(lbl_path, boxes)
                    saved += 1
                self.capture_progress = (display, idx, CAPTURE_FRAMES_PER_CLICK)
                time.sleep(CAPTURE_INTERVAL_SEC)
            self.capture_progress = None
            self.ui_queue.put({"type": "capture_done", "display": display, "saved": saved})

        threading.Thread(target=worker, daemon=True).start()

    def _start_training(self) -> None:
        if self.training or self.capturing:
            return
        epochs = int(self.train_epochs_var.get())
        self.training = True
        self.train_status_var.set(f"Preparing dataset & training YOLO26n ({epochs} epochs)...")

        def worker() -> None:
            try:
                n_samples, map50 = self.ai.train_from_dataset(
                    epochs=epochs,
                    progress_cb=lambda msg: self.ui_queue.put({"type": "train_progress", "msg": msg}),
                )
                self.ui_queue.put({"type": "train_done", "n": n_samples, "acc": map50})
            except Exception as exc:
                self.ui_queue.put({"type": "train_error", "error": str(exc)})

        threading.Thread(target=worker, daemon=True).start()

    def _manual_reload_model(self) -> None:
        if self.ai._load_saved_model():
            self._update_model_pill()
            self._refresh_dataset_ui(force=True)
            with self.ai.lock:
                names = ", ".join(format_class_slug(s) for s in self.ai.class_names)
                backend = self.ai.runtime_backend
            self.train_status_var.set(f"Reloaded YOLO26n ({backend}) from disk ({names}).")
        else:
            self.train_status_var.set(f"No saved YOLO26n detector found at {YOLO_CUSTOM_PATH.name}.")

    def _clear_single_class(self, slug: str, display: str) -> None:
        cdir = DATASET_DIR / slug
        imgs = [p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS] if cdir.exists() else []
        all_files = [p for p in cdir.iterdir() if p.is_file()] if cdir.exists() else []
        if not imgs and not all_files:
            self.train_status_var.set(f"No photos in {display} to delete.")
            return
        if not messagebox.askyesno(
            f"Clear {display}",
            f"Delete all {len(imgs)} photos (and labels) in '{display}' ({slug})?\nOther classes will not be affected.",
        ):
            return
        for p in all_files:
            try:
                p.unlink()
            except OSError:
                pass
        self._refresh_dataset_ui(force=True)
        self.train_status_var.set(f"Cleared {len(imgs)} photos from {display}.")

    def _clear_dataset(self) -> None:
        total = 0
        for slug, _ in discover_dataset_classes():
            d = DATASET_DIR / slug
            if d.exists():
                total += sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if total == 0:
            self.train_status_var.set("Dataset is already empty.")
            return
        if not messagebox.askyesno(
            "Reset All Dataset Photos",
            f"Delete ALL {total} training photos and box labels across every class folder?",
        ):
            return
        for slug, _ in discover_dataset_classes():
            d = DATASET_DIR / slug
            if d.exists():
                for p in d.iterdir():
                    if p.is_file():
                        try:
                            p.unlink()
                        except OSError:
                            pass
        self._refresh_dataset_ui(force=True)
        self.train_status_var.set("All dataset photos and labels cleared.")

    def _toggle_aspect_mode(self) -> None:
        self.aspect_mode = "Fill" if self.aspect_mode == "Fit" else "Fit"
        self.aspect_btn_var.set(f"Aspect: {self.aspect_mode}")
        self._last_render_sig = None

    def _step_zoom(self, delta: int) -> None:
        self.zoom_idx = max(0, min(len(ZOOM_LEVELS) - 1, self.zoom_idx + delta))
        self.zoom_label_var.set(f"{ZOOM_LEVELS[self.zoom_idx]:.2g}×")
        self._last_render_sig = None

    def _send_esp_control(self, **params) -> None:
        if self.cam.get_mode() != CAM_MODE_ESP32:
            return

        def worker() -> None:
            try:
                requests.get(CAM_CONTROL_URL, params=params, timeout=1.5)
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _on_sensor_preset_changed(self, chosen_label: str) -> None:
        for code, lbl in ESP32_SENSOR_PRESETS:
            if lbl == chosen_label:
                self.esp_framesize = code
                self._send_esp_control(framesize=code)
                self._last_render_sig = None
                break

    def _toggle_esp_mirror(self) -> None:
        self.esp_hmirror = not self.esp_hmirror
        self.mirror_btn.configure(
            bg=PALETTE["cyan_btn"] if self.esp_hmirror else PALETTE["pill_bg"],
            fg="#ffffff" if self.esp_hmirror else PALETTE["text_sec"],
        )
        self._send_esp_control(hmirror=1 if self.esp_hmirror else 0)

    def _toggle_esp_flip(self) -> None:
        self.esp_vflip = not self.esp_vflip
        self.flip_btn.configure(
            bg=PALETTE["cyan_btn"] if self.esp_vflip else PALETTE["pill_bg"],
            fg="#ffffff" if self.esp_vflip else PALETTE["text_sec"],
        )
        self._send_esp_control(vflip=1 if self.esp_vflip else 0)

    def _live_inference_loop(self) -> None:
        """Non-blocking background YOLO inference loop for the live camera preview."""
        last_seq = -1
        while not self.stop_event.is_set():
            with self.ai.lock:
                is_trained = self.ai.model is not None and bool(self.ai.class_names)

            if not is_trained or self.capturing or self.training:
                time.sleep(0.12)
                continue

            frame, connected, seq = self.cam.get_latest_frame_if_new(last_seq)
            if not connected or frame is None:
                time.sleep(0.005 if connected else 0.08)
                continue
            last_seq = seq

            threshold = self._conf_threshold_cached
            lbl, conf, inf_ms, detailed, detections = self.ai.predict_bgr_detailed(
                frame, threshold, obstacle_event=False
            )
            if self.stop_event.is_set():
                break
            fh, fw = frame.shape[:2]
            with self._live_lock:
                self.latest_live_label = lbl
                self.latest_live_conf = conf
                self.latest_live_ms = inf_ms
                self.latest_probs = detailed
                self.latest_detections = detections
                self.latest_infer_size = (fw, fh)
                self._infer_rev += 1

    def _grab_still_or_stream_frame(self) -> Optional[np.ndarray]:
        if self.cam.get_mode() == CAM_MODE_ESP32:
            try:
                r = requests.get(CAM_CAPTURE_URL, timeout=1.0)
                if r.status_code == 200 and r.content:
                    arr = np.frombuffer(r.content, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        return frame
            except Exception:
                pass
        frame, _ = self.cam.get_latest_frame()
        return frame

    def _handle_obstacle_event(self, seq: int, dist_cm: float, manual: bool = False) -> None:
        frame = self._grab_still_or_stream_frame()
        if frame is None:
            if not manual:
                self._send_ack(seq)
            return

        threshold = self._conf_threshold_cached
        label, conf_pct, inf_ms, detections = self.ai.predict_bgr(
            frame, threshold, obstacle_event=not manual
        )

        if not manual:
            self._send_ack(seq)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_snap = Image.fromarray(rgb)
        pil_snap = draw_pil_detections(pil_snap, detections, (frame.shape[1], frame.shape[0]))

        ts_str = datetime.now().strftime("%H:%M:%S")
        banner = f"{label} ({conf_pct:.1f}%)  •  {dist_cm:.1f} cm  •  {inf_ms:.1f} ms  •  {ts_str}"
        dot = (16, 185, 129) if detections else (245, 158, 11)
        annotated_rgb = draw_pil_hud_banner(
            pil_snap, banner, dot_color=dot, full_width_bar=True
        )
        annotated_bgr = cv2.cvtColor(np.array(annotated_rgb), cv2.COLOR_RGB2BGR)

        ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_name = f"obs_{ts_file}_seq{seq}.jpg"
        cv2.imwrite(str(SNAPSHOTS_DIR / snap_name), annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])

        with open(LOG_CSV_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    datetime.now().isoformat(timespec="seconds"),
                    seq,
                    f"{dist_cm:.1f}",
                    label,
                    f"{conf_pct:.1f}",
                    f"{inf_ms:.1f}",
                    snap_name,
                ]
            )

        if self.voice_enabled:
            if label not in {"Untrained Model", "No Obstacle", "Background / Unknown"}:
                self.tts.speak(f"{label} detected")

        self.ui_queue.put(
            {
                "type": "detection",
                "time": ts_str,
                "dist": f"{dist_cm:.1f} cm",
                "label": label,
                "conf": f"{conf_pct:.1f}%",
                "ms": f"{inf_ms:.1f} ms",
                "file": snap_name,
            }
        )

    def _send_ack(self, seq: int) -> None:
        try:
            payload = f"ACK:{seq}".encode("utf-8")
            self.udp_sock.sendto(payload, (CAR_IP, UDP_PORT))
        except Exception as exc:
            print(f"[UDP] ACK send error: {exc}")

    def _manual_test_identify(self) -> None:
        threading.Thread(
            target=self._handle_obstacle_event, args=(0, 0.0, True), daemon=True
        ).start()

    def _udp_listener_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                data, _ = self.udp_sock.recvfrom(1024)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                msg = json.loads(data.decode("utf-8", errors="ignore"))
            except Exception:
                continue

            evt = msg.get("event")
            if evt == "TELEMETRY":
                self.ui_queue.put(
                    {
                        "type": "telemetry",
                        "state": str(msg.get("state", "UNKNOWN")),
                        "dist": float(msg.get("distance_cm", 999.0)),
                        "servo": msg.get("servo_deg"),
                    }
                )
            elif evt == "OBSTACLE":
                seq = int(msg.get("seq", 0))
                dist_cm = float(msg.get("distance_cm", 0.0))
                if seq != self.last_handled_seq:
                    self.last_handled_seq = seq
                    threading.Thread(
                        target=self._handle_obstacle_event,
                        args=(seq, dist_cm, False),
                        daemon=True,
                    ).start()

    def _load_recent_log_rows(self) -> None:
        if not LOG_CSV_PATH.exists():
            return
        try:
            with open(LOG_CSV_PATH, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            return
        recent = rows[-30:]
        for idx, row in enumerate(reversed(recent)):
            ts = str(row.get("timestamp", ""))
            time_part = ts.split("T")[-1][:8] if "T" in ts else ts[:8]
            dist = f"{row.get('distance_cm', '0.0')} cm"
            label = row.get("object_label", "")
            conf = f"{row.get('confidence_pct', '0.0')}%"
            ms = f"{row.get('inference_ms', '0.0')} ms"
            snap_file = row.get("snapshot_file", "")
            tag = "even" if idx % 2 == 0 else "odd"
            iid = self.tree.insert("", tk.END, values=(time_part, label, conf, dist, ms), tags=(tag,))
            self.tree_row_files[iid] = snap_file

        if recent:
            last = recent[-1]
            self.last_detect_var.set(str(last.get("object_label", "None")))
            self.last_detect_sub_var.set(
                f"{last.get('confidence_pct', '0.0')}%  ·  {last.get('inference_ms', '0.0')} ms"
            )
            self._show_snapshot_preview(last.get("snapshot_file", ""))

    def _retag_tree_rows(self) -> None:
        for idx, iid in enumerate(self.tree.get_children()):
            self.tree.item(iid, tags=("even" if idx % 2 == 0 else "odd",))

    def _on_tree_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        snap_file = self.tree_row_files.get(sel[0], "")
        self._show_snapshot_preview(snap_file)

    def _show_snapshot_preview(self, snap_file: str) -> None:
        if not snap_file:
            return
        path = SNAPSHOTS_DIR / snap_file
        if not path.exists():
            self.snap_img_lbl.configure(image="", text="Snapshot not found")
            self.snap_img_lbl.image = None
            self.snap_caption_var.set(snap_file)
            return
        try:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((216, 138), Image.Resampling.LANCZOS)
                tk_img = ImageTk.PhotoImage(rgb)
                self.snap_img_lbl.configure(image=tk_img, text="")
                self.snap_img_lbl.image = tk_img
                self.current_snapshot_file = snap_file
                self.snap_caption_var.set(snap_file)
        except Exception:
            pass

    def _poll_external_updates(self) -> None:
        now = time.perf_counter()
        if now - self._last_external_poll_ts < 2.0:
            return
        self._last_external_poll_ts = now

        reloaded = self.ai.reload_if_updated()
        dataset_changed = self._refresh_dataset_ui(force=False)
        if reloaded:
            self._update_model_pill()
            with self.ai.lock:
                names = ", ".join(format_class_slug(s) for s in self.ai.class_names)
                backend = self.ai.runtime_backend
            self.train_status_var.set(f"Synced updated YOLO26n ({backend}) from disk ({names}).")
        elif dataset_changed and not self.capturing and not self.training:
            self.train_status_var.set("Detected external dataset update.")

    def _tick_ui(self) -> None:
        while not self.ui_queue.empty():
            item = self.ui_queue.get_nowait()
            t = item["type"]
            if t == "telemetry":
                raw_state = item["state"]
                pretty, color = CAR_STATE_LABELS.get(raw_state, (raw_state.replace("_", " ").title(), PALETTE["text_sec"]))
                self.car_state_var.set(pretty)
                self.car_card_lbl.configure(fg=color)
                servo = item.get("servo")
                self.car_servo_var.set(
                    f"Servo: {servo} deg  |  UDP :4210" if servo is not None else "Connected via UDP :4210"
                )
                d = item["dist"]
                if d >= 400:
                    self.distance_var.set("Clear")
                    self.distance_sub_var.set("> 400 cm unobstructed")
                    self.dist_card_lbl.configure(fg=PALETTE["emerald"])
                elif d <= 25.0:
                    self.distance_var.set(f"{d:.1f} cm")
                    self.distance_sub_var.set("Obstacle trigger range (<=25 cm)")
                    self.dist_card_lbl.configure(fg=PALETTE["rose"])
                else:
                    self.distance_var.set(f"{d:.1f} cm")
                    self.distance_sub_var.set("Path clear ahead")
                    self.dist_card_lbl.configure(fg=PALETTE["amber"])
            elif t == "detection":
                self.last_detect_var.set(item["label"])
                self.last_detect_sub_var.set(f"{item['conf']}  ·  {item['ms']}  ·  {item['dist']}")
                iid = self.tree.insert(
                    "", 0,
                    values=(item["time"], item["label"], item["conf"], item["dist"], item["ms"]),
                )
                self.tree_row_files[iid] = item["file"]
                self._retag_tree_rows()
                self._show_snapshot_preview(item["file"])
            elif t == "capture_done":
                self.capturing = False
                self._refresh_dataset_ui(force=True)
                self.train_status_var.set(f"Captured & auto-labeled {item['saved']} photos for {item['display']}.")
            elif t == "train_progress":
                self.train_status_var.set(item["msg"])
            elif t == "train_done":
                self.training = False
                self._update_model_pill()
                self._refresh_dataset_ui(force=True)
                with self.ai.lock:
                    backend = self.ai.runtime_backend
                self.train_status_var.set(
                    f"Trained YOLO26n ({backend}) on {item['n']} imgs · mAP50: {item['acc']:.1f}% | Ready offline."
                )
            elif t == "train_error":
                self.training = False
                self.train_status_var.set(f"Training error: {item['error']}")

        self._poll_external_updates()

        frame, connected, frame_seq = self.cam.get_latest_frame_if_new(-1)
        mode = self.cam.get_mode()
        fps = self.cam.get_fps()

        if mode == CAM_MODE_WEBCAM:
            if connected:
                self.cam_card_value_var.set("PC Webcam")
                self.cam_card_sub_var.set(f"Live stream  ·  {fps:.0f} FPS")
                self.cam_card_lbl.configure(fg=PALETTE["emerald"])
            else:
                self.cam_card_value_var.set("Opening...")
                self.cam_card_sub_var.set("Local PC Webcam")
                self.cam_card_lbl.configure(fg=PALETTE["amber"])
            waiting_msg = (
                "Opening Local PC Webcam...\n\n"
                "Ensure Windows camera permissions allow Python, or switch to ESP32-CAM Wi-Fi."
            )
        else:
            if connected:
                self.cam_card_value_var.set("ESP32-CAM")
                self.cam_card_sub_var.set(f"192.168.4.1  ·  {fps:.0f} FPS")
                self.cam_card_lbl.configure(fg=PALETTE["emerald"])
            else:
                self.cam_card_value_var.set("Connecting...")
                self.cam_card_sub_var.set("Waiting for RobotCar_AI (192.168.4.1)")
                self.cam_card_lbl.configure(fg=PALETTE["amber"])
            waiting_msg = (
                "Waiting for ESP32-CAM stream (http://192.168.4.1:81/stream)...\n\n"
                "Connect Wi-Fi to 'RobotCar_AI' (pass: 12345678) or click 'Local PC Webcam' above."
            )

        with self.ai.lock:
            is_trained = self.ai.model is not None and bool(self.ai.class_names)

        threshold = float(self.conf_threshold_var.get())
        with self._live_lock:
            live_lbl = self.latest_live_label
            live_conf = self.latest_live_conf
            live_ms = self.latest_live_ms
            live_probs = list(self.latest_probs)
            live_dets = list(self.latest_detections)
            infer_size = self.latest_infer_size
            infer_rev = self._infer_rev

        if is_trained:
            self.conf_bars.update_data(live_probs, threshold, True)
        else:
            self.conf_bars.update_data([], threshold, False)

        if frame is not None:
            box_w = max(520, self.video_container.winfo_width() - 4)
            box_h = max(300, self.video_container.winfo_height() - 4)
            zoom_val = ZOOM_LEVELS[self.zoom_idx]
            cap_state = None
            if self.capture_progress is not None:
                cap_state = (self.capture_is_object, *self.capture_progress)
            render_sig = (frame_seq, infer_rev, is_trained, box_w, box_h, zoom_val, self.aspect_mode, cap_state)

            if render_sig != self._last_render_sig:
                self._last_render_sig = render_sig
                scaled_bgr, crop_rect = compute_view_crop_and_resize(
                    frame, box_w, box_h, zoom=zoom_val, aspect_mode=self.aspect_mode
                )
                rgb = cv2.cvtColor(scaled_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)

                if self.capture_progress is not None:
                    if self.capture_is_object:
                        pil_img = draw_pil_capture_guide(pil_img, CAPTURE_ROI_NORM)
                    c_disp, c_idx, c_tot = self.capture_progress
                    pil_img = draw_pil_hud_banner(
                        pil_img,
                        f"CAPTURING {c_disp.upper()}  ·  {c_idx}/{c_tot}",
                        dot_color=(56, 189, 248),
                        progress=c_idx / max(1, c_tot),
                    )
                elif is_trained:
                    if live_dets:
                        pil_img = draw_pil_detections(pil_img, live_dets, infer_size, crop_rect=crop_rect)
                    dot_col = (16, 185, 129) if live_dets else (245, 158, 11)
                    banner_txt = (
                        f"YOLO26n: {live_lbl}  {live_conf:.0f}%  ·  {live_ms:.0f} ms"
                        if live_dets
                        else f"YOLO26n: Scanning  ·  {live_ms:.0f} ms"
                    )
                    pil_img = draw_pil_hud_banner(pil_img, banner_txt, dot_color=dot_col)

                imgtk = ImageTk.PhotoImage(image=pil_img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk, text="")
        else:
            if self._last_render_sig is not None or self.video_label.imgtk is not None:
                self._last_render_sig = None
                self.video_label.imgtk = None
                self.video_label.configure(image="", text=waiting_msg)

        if not self.stop_event.is_set():
            self.root.after(16, self._tick_ui)

    def on_close(self) -> None:
        self.stop_event.set()
        self.cam.stop()
        self.tts.stop()
        try:
            self.udp_sock.close()
        except Exception:
            pass
        self.root.destroy()


def main() -> None:
    enable_high_dpi_awareness()
    register_bundled_fonts()
    root = tk.Tk()
    ObstacleDashboardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
