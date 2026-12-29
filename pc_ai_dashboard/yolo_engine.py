"""
Offline YOLO26n Object Detection, Auto-Labeling, OpenVINO & Training Engine
---------------------------------------------------------------------------
Provides:
  1. Smart 2-Stage Auto-Labeler (COCO vehicle hint + GrabCut/LAB central
     foreground segmentation) that writes standard YOLO `.txt` sidecar labels
     alongside images in `dataset/<class_slug>/`.
  2. Deterministic dataset builder (`dataset_yolo/`) + offline CPU trainer
     using Ultralytics `yolo26n.pt` with live epoch progress callbacks,
     atomic deployment to `models/custom_obstacle_yolo.pt`, and automatic
     FP32 OpenVINO export (`models/custom_obstacle_yolo_openvino_model/`).
  3. Thread-safe, low-latency OpenVINO/PyTorch CPU inference returning
     bounding boxes (`Detection`) and per-class peak confidence scores.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import importlib.util
import math
import random
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO, settings

settings.update({"sync": False})


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
YOLO_DATASET_DIR = BASE_DIR / "dataset_yolo"
MODELS_DIR = BASE_DIR / "models"
YOLO_BASE_PATH = MODELS_DIR / "yolo26n.pt"
YOLO_FALLBACK_BASE_PATH = MODELS_DIR / "yolo11n.pt"
YOLO_CUSTOM_PATH = MODELS_DIR / "custom_obstacle_yolo.pt"
YOLO_OPENVINO_DIR = MODELS_DIR / "custom_obstacle_yolo_openvino_model"

BACKGROUND_SLUGS = {"background_unknown"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

CLASSES: List[Tuple[str, str]] = [
    ("mini_car", "Mini Car"),
    ("box_crate", "Box / Crate"),
    ("traffic_cone", "Traffic Cone"),
    ("cylinder_barrel", "Cylinder Barrel"),
    ("mini_house", "Mini House"),
    ("background_unknown", "Background / Unknown"),
]
SLUG_TO_DISPLAY: Dict[str, str] = dict(CLASSES)

# COCO vehicle classes (excludes laptop=63, cell phone=67 present in desk backgrounds)
COCO_HINT_CLASSES: Dict[str, set[int]] = {
    "mini_car": {2, 3, 5, 7},  # car, motorcycle, bus, truck
}


@dataclass
class Detection:
    slug: str
    display: str
    conf_pct: float
    x1: int
    y1: int
    x2: int
    y2: int


def format_class_slug(slug: str) -> str:
    """Return a clean human-readable label for a dataset folder slug."""
    return SLUG_TO_DISPLAY.get(slug, slug.replace("_", " ").title())


def discover_dataset_classes() -> List[Tuple[str, str]]:
    """Return built-in classes followed by any extra dataset directories found on disk."""
    known = list(CLASSES)
    known_slugs = {slug for slug, _ in known}
    if DATASET_DIR.exists():
        extra_dirs = sorted(
            p for p in DATASET_DIR.iterdir()
            if p.is_dir() and p.name not in known_slugs
        )
        for d in extra_dirs:
            has_imgs = any(f.is_file() and f.suffix.lower() in IMAGE_EXTS for f in d.iterdir())
            if has_imgs:
                known.append((d.name, format_class_slug(d.name)))
    return known


def get_sidecar_label_path(img_path: Path) -> Path:
    """Return the YOLO `.txt` sidecar label path next to an image file."""
    return img_path.with_suffix(".txt")


def _clamp_box_xywh(xc: float, yc: float, w: float, h: float) -> Tuple[float, float, float, float]:
    x0 = max(0.01, min(0.98, xc - w / 2.0))
    y0 = max(0.01, min(0.98, yc - h / 2.0))
    x1 = max(x0 + 0.01, min(0.99, xc + w / 2.0))
    y1 = max(y0 + 0.01, min(0.99, yc + h / 2.0))
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0


def _xyxy_norm_to_xywh(x0: float, y0: float, x1: float, y1: float) -> Tuple[float, float, float, float]:
    x0 = max(0.005, min(0.985, x0))
    y0 = max(0.005, min(0.985, y0))
    x1 = max(x0 + 0.01, min(0.995, x1))
    y1 = max(y0 + 0.01, min(0.995, y1))
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0


def load_yolo_boxes(label_path: Path) -> Optional[List[Tuple[float, float, float, float]]]:
    """Read normalized (xc, yc, w, h) boxes from a sidecar `.txt` file.

    Returns None if the file does not exist, or [] if the file is empty.
    """
    if not label_path.exists():
        return None
    boxes: List[Tuple[float, float, float, float]] = []
    try:
        text = label_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            xc = float(parts[1])
            yc = float(parts[2])
            bw = float(parts[3])
            bh = float(parts[4])
        except ValueError:
            continue
        if bw > 0.0 and bh > 0.0:
            boxes.append(_clamp_box_xywh(xc, yc, bw, bh))
    return boxes


def save_yolo_boxes(label_path: Path, boxes: List[Tuple[float, float, float, float]]) -> None:
    """Atomically write YOLO sidecar labels (`0 xc yc w h`) to disk."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        for xc, yc, bw, bh in (_clamp_box_xywh(*b) for b in boxes)
    ]
    content = ("\n".join(lines) + "\n") if lines else ""
    tmp_path = label_path.with_suffix(".txt.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, label_path)


def _lab_border_otsu_mask(small_bgr: np.ndarray) -> np.ndarray:
    """Compute foreground mask via CIE-LAB distance from left/right side border strips."""
    h, w = small_bgr.shape[:2]
    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    y0 = int(0.25 * h)
    y1 = max(y0 + 2, int(0.85 * h))
    strip_w = max(4, int(0.08 * w))
    left_strip = lab[y0:y1, :strip_w, :].reshape(-1, 3)
    right_strip = lab[y0:y1, w - strip_w :, :].reshape(-1, 3)
    border_pixels = np.vstack([left_strip, right_strip])
    bg_med = np.median(border_pixels, axis=0)

    dist = np.linalg.norm(lab - bg_med[None, None, :], axis=2)
    dist_u8 = np.clip(dist * (255.0 / max(1.0, float(dist.max()))), 0, 255).astype(np.uint8)
    _, otsu = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return otsu


def _pick_inner_component(
    mask_u8: np.ndarray,
    offset_x: int,
    offset_y: int,
    sw: int,
    sh: int,
    rw: int,
    rh: int,
    is_portrait: bool,
    roi_hint: Optional[Tuple[float, float, float, float]],
    min_area_ratio: float = 0.008,
) -> Optional[Tuple[int, int, int, int]]:
    """Extract and merge the dominant central foreground component from a binary mask."""
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, open_k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    total_img_px = float(sw * sh)

    cands: List[Tuple[float, int, int, int, int]] = []
    for lbl_idx in range(1, num_labels):
        cx, cy, cw, ch, area = stats[lbl_idx]
        area_img_ratio = float(area) / total_img_px
        if area_img_ratio < 0.004:
            continue
        gx0 = offset_x + int(cx)
        gy0 = offset_y + int(cy)
        gx1 = gx0 + int(cw)
        gy1 = gy0 + int(ch)
        if is_portrait and roi_hint is None and gy1 <= int(0.16 * sh):
            continue
        c_xc = (cx + cw * 0.5) / float(max(1, rw))
        c_yc = (cy + ch * 0.5) / float(max(1, rh))
        dist_r = math.hypot(c_xc - 0.5, c_yc - 0.5)
        score = area_img_ratio * max(0.12, 1.15 - 1.8 * dist_r)
        cands.append((score, gx0, gy0, gx1, gy1))

    if not cands:
        return None

    cands.sort(key=lambda item: item[0], reverse=True)
    _, ix0, iy0, ix1, iy1 = cands[0]
    iw = ix1 - ix0
    ih = iy1 - iy0
    pad_mx = max(6, int(0.08 * iw))
    pad_my = max(6, int(0.08 * ih))
    for _, cx0, cy0, cx1, cy1 in cands[1:]:
        if cx0 <= ix1 + pad_mx and cx1 >= ix0 - pad_mx and cy0 <= iy1 + pad_my and cy1 >= iy0 - pad_my:
            ix0 = min(ix0, cx0)
            iy0 = min(iy0, cy0)
            ix1 = max(ix1, cx1)
            iy1 = max(iy1, cy1)

    inner_area = float((ix1 - ix0) * (iy1 - iy0))
    if (inner_area / total_img_px) >= min_area_ratio:
        return ix0, iy0, ix1, iy1
    return None


def _refine_inner_turntable_box(
    small_bgr: np.ndarray,
    mx0: int,
    my0: int,
    mx1: int,
    my1: int,
    is_portrait: bool,
    roi_hint: Optional[Tuple[float, float, float, float]],
) -> Tuple[int, int, int, int]:
    """Shrink boxes that accidentally wrap a uniform/shadowed turntable or desk+plate down to the object."""
    sh, sw = small_bgr.shape[:2]
    total_img_px = float(sw * sh)

    # Check B FIRST (on full image when roi_hint is None): detect white/grey turntable disk directly
    if roi_hint is None:
        full_lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        full_hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        full_sat = full_hsv[:, :, 1].astype(np.float32)

        bright_neutral = ((full_lab[:, :, 0] > 160.0) & (full_sat < 42.0)).astype(np.uint8) * 255
        plate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        bright_neutral = cv2.morphologyEx(bright_neutral, cv2.MORPH_CLOSE, plate_k)
        p_contours, _ = cv2.findContours(bright_neutral, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_cnt = None
        best_c_area = 0.0
        for cnt in p_contours:
            c_area = cv2.contourArea(cnt)
            frac = c_area / total_img_px
            if 0.08 <= frac <= 0.88 and c_area > best_c_area:
                best_c_area = c_area
                best_cnt = cnt

        if best_cnt is not None:
            filled_disk = np.zeros((sh, sw), dtype=np.uint8)
            cv2.drawContours(filled_disk, [best_cnt], -1, 255, thickness=cv2.FILLED)
            disk_area = float(np.count_nonzero(filled_disk))
            rim_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            inner_disk = cv2.erode(filled_disk, rim_k) > 0
            plate_vals = full_lab[inner_disk & (full_lab[:, :, 0] > 160.0) & (full_sat < 42.0)]
            if len(plate_vals) > 20:
                plate_med = np.median(plate_vals, axis=0)
                p_dab = np.linalg.norm(full_lab[:, :, 1:] - plate_med[None, None, 1:], axis=2)
                p_distinct = inner_disk & ((p_dab > 17.0) | (full_sat > 52.0))
                px, py, pw, ph = cv2.boundingRect(best_cnt)
                px1, py1 = px + pw, py + ph
                res = _pick_inner_component(
                    (p_distinct[py:py1, px:px1]).astype(np.uint8) * 255,
                    px,
                    py,
                    sw,
                    sh,
                    pw,
                    ph,
                    is_portrait=is_portrait,
                    roi_hint=roi_hint,
                    min_area_ratio=0.005,
                )
                if res is not None:
                    ix0, iy0, ix1, iy1 = res
                    if float((ix1 - ix0) * (iy1 - iy0)) < 0.85 * disk_area:
                        return ix0, iy0, ix1, iy1

    # Check A (Fallback): Uniform or shadowed neutral outer-ring surface inside candidate R
    rw = mx1 - mx0
    rh = my1 - my0
    if rw < 24 or rh < 24:
        return mx0, my0, mx1, my1

    r_area = float(rw * rh)
    crop = small_bgr[my0:my1, mx0:mx1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat_f = hsv[:, :, 1].astype(np.float32)

    bx = max(2, int(0.18 * rw))
    by = max(2, int(0.18 * rh))
    ring = np.zeros((rh, rw), dtype=bool)
    ring[:by, :] = True
    ring[max(0, rh - by) :, :] = True
    ring[:, :bx] = True
    ring[:, max(0, rw - bx) :] = True

    ring_lab = lab[ring]
    ring_sat = sat_f[ring]
    surf_lab = np.median(ring_lab, axis=0)
    std_l = float(np.std(ring_lab[:, 0]))
    std_ab = float(max(np.std(ring_lab[:, 1]), np.std(ring_lab[:, 2])))
    surf_sat = float(np.median(ring_sat))

    d_lab = np.linalg.norm(lab - surf_lab[None, None, :], axis=2)
    d_ab = np.linalg.norm(lab[:, :, 1:] - surf_lab[None, None, 1:], axis=2)
    near_surf_frac = float(np.mean(d_lab <= 18.0))

    shadowed_neutral = std_ab < 12.0 and surf_sat < 50.0
    uniform_surface = (std_l < 22.0 and std_ab < 12.0) or (surf_sat < 55.0 and near_surf_frac >= 0.35)
    if uniform_surface or shadowed_neutral:
        if std_l >= 22.0 and surf_sat < 50.0:
            distinct = (d_ab > 16.0) | (sat_f > (surf_sat + 28.0))
        else:
            distinct = d_lab > 18.0
            if surf_sat < 50.0:
                distinct = distinct | (sat_f > (surf_sat + 30.0))

        res = _pick_inner_component(
            distinct.astype(np.uint8) * 255,
            mx0,
            my0,
            sw,
            sh,
            rw,
            rh,
            is_portrait=is_portrait,
            roi_hint=roi_hint,
            min_area_ratio=0.008,
        )
        if res is not None:
            ix0, iy0, ix1, iy1 = res
            if float((ix1 - ix0) * (iy1 - iy0)) < 0.85 * r_area:
                return ix0, iy0, ix1, iy1

    return mx0, my0, mx1, my1


def auto_label_image(
    img_bgr: np.ndarray,
    slug: str,
    coco_model: Optional[YOLO] = None,
    roi_hint: Optional[Tuple[float, float, float, float]] = None,
) -> List[Tuple[float, float, float, float]]:
    """Smart 2-stage auto-labeler producing tight normalized (xc, yc, w, h) boxes."""
    if slug in BACKGROUND_SLUGS:
        return []
    if img_bgr is None or img_bgr.size == 0:
        return [(0.5, 0.5, 0.72, 0.72)]

    orig_h, orig_w = img_bgr.shape[:2]

    # Stage 1: Pretrained COCO hint for known vehicle-like classes
    hint_cls_set = COCO_HINT_CLASSES.get(slug)
    if coco_model is not None and hint_cls_set and roi_hint is None:
        try:
            results = coco_model.predict(img_bgr, imgsz=320, conf=0.22, verbose=False)
            best_score = -1.0
            best_box: Optional[Tuple[float, float, float, float]] = None
            if results:
                boxes_obj = results[0].boxes
                if boxes_obj is not None and len(boxes_obj) > 0:
                    xyxyn = boxes_obj.xyxyn.cpu().numpy()
                    confs = boxes_obj.conf.cpu().numpy()
                    clss = boxes_obj.cls.cpu().numpy().astype(int)
                    for (x0, y0, x1, y1), conf, cls_id in zip(xyxyn, confs, clss):
                        if cls_id not in hint_cls_set:
                            continue
                        bw = float(x1 - x0)
                        bh = float(y1 - y0)
                        area = bw * bh
                        xc = float((x0 + x1) * 0.5)
                        yc = float((y0 + y1) * 0.5)
                        if not (0.02 <= area <= 0.96):
                            continue
                        if not (0.08 <= xc <= 0.92):
                            continue
                        center_dist = math.hypot(xc - 0.5, yc - 0.5)
                        score = float(conf) * (1.0 - 0.5 * center_dist)
                        if score > best_score:
                            best_score = score
                            pad_x = 0.02 * bw
                            pad_y = 0.02 * bh
                            best_box = _xyxy_norm_to_xywh(
                                float(x0) - pad_x,
                                float(y0) - pad_y,
                                float(x1) + pad_x,
                                float(y1) + pad_y,
                            )
            if best_box is not None:
                return [best_box]
        except Exception:
            pass

    # Stage 2: Central Foreground / GrabCut + Turntable-Buster Estimator
    scale = 320.0 / float(max(orig_h, orig_w))
    if scale < 1.0:
        sw = max(32, int(round(orig_w * scale)))
        sh = max(32, int(round(orig_h * scale)))
        small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = img_bgr.copy()
        sh, sw = small.shape[:2]

    is_portrait = sh > 1.25 * sw

    if roi_hint is not None:
        hx0, hy0, hx1, hy1 = roi_hint
        rx = max(1, min(sw - 6, int(hx0 * sw)))
        ry = max(1, min(sh - 6, int(hy0 * sh)))
        rw = max(4, min(sw - rx - 1, int((hx1 - hx0) * sw)))
        rh = max(4, min(sh - ry - 1, int((hy1 - hy0) * sh)))
    elif is_portrait:
        rx = max(1, int(0.08 * sw))
        ry = max(1, int(0.20 * sh))
        rw = max(4, min(sw - rx - 1, int(0.84 * sw)))
        rh = max(4, min(sh - ry - 1, int(0.62 * sh)))
    else:
        rx = max(1, int(0.08 * sw))
        ry = max(1, int(0.08 * sh))
        rw = max(4, min(sw - rx - 1, int(0.84 * sw)))
        rh = max(4, min(sh - ry - 1, int(0.84 * sh)))

    fg_mask: Optional[np.ndarray] = None
    try:
        gc_mask = np.zeros((sh, sw), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(
            small,
            gc_mask,
            (rx, ry, rw, rh),
            bgd_model,
            fgd_model,
            3,
            cv2.GC_INIT_WITH_RECT,
        )
        fg_mask = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
            255,
            0,
        ).astype(np.uint8)
    except Exception:
        fg_mask = None

    total_px = float(sw * sh)
    if fg_mask is None:
        fg_mask = _lab_border_otsu_mask(small)
    else:
        cov = float(np.count_nonzero(fg_mask)) / total_px
        if cov < 0.02 or cov > 0.90:
            fg_mask = _lab_border_otsu_mask(small)

    if is_portrait and roi_hint is None:
        fg_mask[: int(0.16 * sh), :] = 0

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, close_kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)

    cz_x0, cz_y0 = 0.22 * sw, 0.22 * sh
    cz_x1, cz_y1 = 0.78 * sw, 0.82 * sh

    candidates: List[Tuple[float, int, int, int, int]] = []
    for lbl_idx in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl_idx]
        area_ratio = float(area) / total_px
        if not (0.02 <= area_ratio <= 0.94):
            continue
        bx1, by1 = x + bw, y + bh
        overlaps_center = (x < cz_x1 and bx1 > cz_x0 and y < cz_y1 and by1 > cz_y0)

        xc_norm = (x + bw * 0.5) / sw
        yc_norm = (y + bh * 0.5) / sh
        center_dist = math.hypot(xc_norm - 0.5, yc_norm - 0.5)

        score = area_ratio * (1.8 if overlaps_center else 0.45) * max(0.25, 1.15 - center_dist)
        if is_portrait and y <= 2:
            score *= 0.25
        if is_portrait and yc_norm < 0.22:
            score *= 0.35
        candidates.append((score, int(x), int(y), int(bx1), int(by1)))

    if candidates:
        candidates.sort(key=lambda c: c[0], reverse=True)
        _, mx0, my0, mx1, my1 = candidates[0]
        m_w = mx1 - mx0
        m_h = my1 - my0
        pad_merge_x = max(6, int(0.08 * m_w))
        pad_merge_y = max(6, int(0.08 * m_h))

        for _, cx0, cy0, cx1, cy1 in candidates[1:]:
            overlaps_center = (cx0 < cz_x1 and cx1 > cz_x0 and cy0 < cz_y1 and cy1 > cz_y0)
            near_primary = (
                cx0 <= mx1 + pad_merge_x
                and cx1 >= mx0 - pad_merge_x
                and cy0 <= my1 + pad_merge_y
                and cy1 >= my0 - pad_merge_y
            )
            if overlaps_center and near_primary:
                mx0 = min(mx0, cx0)
                my0 = min(my0, cy0)
                mx1 = max(mx1, cx1)
                my1 = max(my1, cy1)

        # Refine candidate if it wrapped a uniform turntable/plate around the object
        mx0, my0, mx1, my1 = _refine_inner_turntable_box(
            small, mx0, my0, mx1, my1, is_portrait=is_portrait, roi_hint=roi_hint
        )

        box_w = max(1, mx1 - mx0)
        box_h = max(1, my1 - my0)
        pad_x = 0.025 * box_w
        pad_y = 0.025 * box_h
        nx0 = (mx0 - pad_x) / sw
        ny0 = (my0 - pad_y) / sh
        nx1 = (mx1 + pad_x) / sw
        ny1 = (my1 + pad_y) / sh
        xc, yc, bw_n, bh_n = _xyxy_norm_to_xywh(nx0, ny0, nx1, ny1)

        if bw_n >= 0.06 and bh_n >= 0.06 and (bw_n * bh_n) >= 0.008:
            return [(xc, yc, bw_n, bh_n)]

    if roi_hint is not None:
        return [_xyxy_norm_to_xywh(*roi_hint)]
    return [(0.5, 0.5, 0.72, 0.72)]


def ensure_dataset_labels(
    class_slugs: List[str],
    progress_cb: Optional[Callable[[str], None]] = None,
    overwrite: bool = False,
) -> Dict[str, int]:
    """Ensure every image in the specified `dataset/<slug>/` folders has a `.txt` sidecar label."""
    work_items: List[Tuple[str, Path]] = []
    for slug in class_slugs:
        cdir = DATASET_DIR / slug
        if not cdir.exists():
            continue
        imgs = sorted(
            p for p in cdir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for img_path in imgs:
            lbl_path = get_sidecar_label_path(img_path)
            if overwrite or not lbl_path.exists():
                work_items.append((slug, img_path))

    counts: Dict[str, int] = {slug: 0 for slug in class_slugs}
    if not work_items:
        return counts

    coco_model: Optional[YOLO] = None
    needs_coco = any(slug in COCO_HINT_CLASSES for slug, _ in work_items)
    if needs_coco and YOLO_BASE_PATH.exists():
        try:
            coco_model = YOLO(str(YOLO_BASE_PATH))
        except Exception:
            coco_model = None

    total = len(work_items)
    for idx, (slug, img_path) in enumerate(work_items, start=1):
        lbl_path = get_sidecar_label_path(img_path)
        if slug in BACKGROUND_SLUGS:
            save_yolo_boxes(lbl_path, [])
        else:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is not None:
                boxes = auto_label_image(img_bgr, slug, coco_model=coco_model)
            else:
                boxes = [(0.5, 0.5, 0.72, 0.72)]
            save_yolo_boxes(lbl_path, boxes)
        counts[slug] = counts.get(slug, 0) + 1
        if progress_cb and (idx % 10 == 0 or idx == total):
            progress_cb(f"Auto-labeling bounding boxes {idx}/{total}...")

    return counts


def _evenly_spaced_slice(imgs: List[Path], limit: int) -> List[Path]:
    """Select up to `limit` evenly-spaced images from a sorted list."""
    if limit <= 0:
        return []
    if len(imgs) <= limit:
        return list(imgs)
    if limit == 1:
        return [imgs[len(imgs) // 2]]
    indices = [int(round(i * (len(imgs) - 1) / (limit - 1))) for i in range(limit)]
    seen = set()
    selected: List[Path] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            selected.append(imgs[idx])
    if len(selected) < limit:
        for idx, path in enumerate(imgs):
            if idx not in seen:
                seen.add(idx)
                selected.append(path)
                if len(selected) == limit:
                    break
    return selected


def _balanced_sample(imgs: List[Path], limit: int) -> List[Path]:
    """Select up to `limit` images via prefix-stratified evenly-spaced sampling."""
    if limit <= 0 or len(imgs) <= limit:
        return list(imgs)

    groups: Dict[str, List[Path]] = {}
    for path in sorted(imgs):
        stem = path.stem.lower()
        prefix = stem.split("_", 1)[0] if "_" in stem else stem
        groups.setdefault(prefix, []).append(path)

    if len(groups) <= 1:
        return _evenly_spaced_slice(sorted(imgs), limit)

    num_groups = len(groups)
    if limit >= num_groups:
        min_floor = max(1, min(15, limit // (num_groups * 2)))
        alloc: Dict[str, int] = {k: min(len(g), min_floor) for k, g in groups.items()}
    else:
        alloc = {k: 0 for k in groups}

    remaining = limit - sum(alloc.values())
    while remaining > 0:
        eligible = [k for k, g in groups.items() if alloc[k] < len(g)]
        if not eligible:
            break
        total_w = sum(len(groups[k]) for k in eligible)
        exact = {k: remaining * len(groups[k]) / float(total_w) for k in eligible}
        added_any = 0
        for k in eligible:
            cap = len(groups[k]) - alloc[k]
            add_k = min(cap, int(math.floor(exact[k])))
            if add_k > 0:
                alloc[k] += add_k
                remaining -= add_k
                added_any += add_k
        if remaining > 0:
            rem_eligible = [k for k in eligible if alloc[k] < len(groups[k])]
            if not rem_eligible:
                break
            rem_eligible.sort(
                key=lambda k: (exact[k] - math.floor(exact[k]), len(groups[k]), k),
                reverse=True,
            )
            progress = False
            for k in rem_eligible:
                if remaining <= 0:
                    break
                if alloc[k] < len(groups[k]):
                    alloc[k] += 1
                    remaining -= 1
                    progress = True
            if not progress and added_any == 0:
                break

    selected: List[Path] = []
    for prefix in sorted(groups.keys()):
        selected.extend(_evenly_spaced_slice(groups[prefix], alloc[prefix]))
    selected.sort()
    return selected


def _generate_bg_composites(
    train_items: List[Tuple[Path, List[Tuple[float, float, float, float]]]],
    bg_paths: List[Path],
    cls_idx: int,
    out_img_dir: Path,
    out_lbl_dir: Path,
    count: int,
    rng: random.Random,
) -> int:
    """Paste clean foreground object cutouts onto random backgrounds with exact tight labels."""
    if not train_items or not bg_paths or count <= 0:
        return 0

    clean_items = [(p, b) for p, b in train_items if b and (b[0][2] * b[0][3]) <= 0.55]
    pool = clean_items if len(clean_items) >= 5 else train_items

    bg_w, bg_h = 384, 288
    created = 0
    for i in range(count):
        src_path, boxes = rng.choice(pool)
        bg_path = rng.choice(bg_paths)
        src_bgr = cv2.imread(str(src_path))
        bg_bgr = cv2.imread(str(bg_path))
        if src_bgr is None or bg_bgr is None or not boxes:
            continue

        sh, sw = src_bgr.shape[:2]
        xc, yc, bw, bh = boxes[0]
        pad = 0.02
        x0 = max(0, int((xc - bw * 0.5 - pad) * sw))
        y0 = max(0, int((yc - bh * 0.5 - pad) * sh))
        x1 = min(sw, int((xc + bw * 0.5 + pad) * sw))
        y1 = min(sh, int((yc + bh * 0.5 + pad) * sh))
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue

        crop = src_bgr[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if max(ch, cw) > 220:
            sc = 220.0 / float(max(ch, cw))
            crop = cv2.resize(crop, (max(16, int(cw * sc)), max(16, int(ch * sc))), interpolation=cv2.INTER_AREA)
            ch, cw = crop.shape[:2]

        # Border-aware GrabCut + contour fill to strip uniform backdrops while keeping white stripes
        alpha_u8: Optional[np.ndarray] = None
        if cw >= 20 and ch >= 20:
            try:
                lab_c = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
                hsv_c = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                b_px = max(2, min(4, min(cw, ch) // 8))
                border_mask = np.zeros((ch, cw), dtype=bool)
                border_mask[:b_px, :] = True
                border_mask[ch - b_px :, :] = True
                border_mask[:, :b_px] = True
                border_mask[:, cw - b_px :] = True

                border_lab = np.median(lab_c[border_mask], axis=0)
                d_lab = np.linalg.norm(lab_c - border_lab[None, None, :], axis=2)

                gc_mask = np.full((ch, cw), cv2.GC_PR_BGD, dtype=np.uint8)
                gc_mask[(d_lab < 14.0) & (hsv_c[:, :, 1] < 65)] = cv2.GC_PR_BGD
                gc_mask[border_mask] = cv2.GC_BGD

                # Mark central high-contrast pixels as definite foreground
                inner_e_x = max(2, int(0.10 * cw))
                inner_e_y = max(2, int(0.10 * ch))
                interior = np.zeros((ch, cw), dtype=bool)
                interior[inner_e_y : ch - inner_e_y, inner_e_x : cw - inner_e_x] = True
                fg_seeds = interior & (d_lab > 22.0)
                if np.count_nonzero(fg_seeds) >= 12:
                    gc_mask[fg_seeds] = cv2.GC_FGD
                    bgd_m = np.zeros((1, 65), np.float64)
                    fgd_m = np.zeros((1, 65), np.float64)
                    cv2.grabCut(crop, gc_mask, None, bgd_m, fgd_m, 2, cv2.GC_INIT_WITH_MASK)
                else:
                    gc_mask.fill(0)
                    bgd_m = np.zeros((1, 65), np.float64)
                    fgd_m = np.zeros((1, 65), np.float64)
                    rect = (b_px, b_px, max(4, cw - 2 * b_px), max(4, ch - 2 * b_px))
                    cv2.grabCut(crop, gc_mask, rect, bgd_m, fgd_m, 2, cv2.GC_INIT_WITH_RECT)

                fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
                close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, close_k)

                # Fill holes inside outer contours so internal white cone stripes stay opaque
                contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                min_area = 0.04 * float(cw * ch)
                big_cnts = [c for c in contours if cv2.contourArea(c) >= min_area]
                if big_cnts:
                    filled = np.zeros((ch, cw), dtype=np.uint8)
                    cv2.drawContours(filled, big_cnts, -1, 255, thickness=cv2.FILLED)
                    cov = float(np.count_nonzero(filled)) / float(cw * ch)
                    if 0.12 <= cov <= 0.96:
                        alpha_u8 = filled
            except Exception:
                alpha_u8 = None

        if alpha_u8 is None:
            alpha_u8 = np.zeros((ch, cw), dtype=np.uint8)
            cv2.ellipse(alpha_u8, (cw // 2, ch // 2), (max(4, int(cw * 0.45)), max(4, int(ch * 0.45))), 0, 0, 360, 255, -1)

        # Mild edge feather and subtle rotation (-10..+10 deg)
        alpha_f = cv2.GaussianBlur(alpha_u8.astype(np.float32) / 255.0, (3, 3), 0)
        angle = rng.uniform(-10.0, 10.0)
        if abs(angle) > 1.0:
            mat = cv2.getRotationMatrix2D((cw * 0.5, ch * 0.5), angle, 1.0)
            cos_a = abs(mat[0, 0])
            sin_a = abs(mat[0, 1])
            nw = max(16, int(ch * sin_a + cw * cos_a))
            nh = max(16, int(ch * cos_a + cw * sin_a))
            mat[0, 2] += nw * 0.5 - cw * 0.5
            mat[1, 2] += nh * 0.5 - ch * 0.5
            crop = cv2.warpAffine(crop, mat, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            alpha_f = cv2.warpAffine(alpha_f, mat, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0.0)
            ch, cw = crop.shape[:2]

        ys, xs = np.where(alpha_f > 0.25)
        if len(xs) < 16 or len(ys) < 16:
            continue
        tx0, tx1 = int(xs.min()), int(xs.max()) + 1
        ty0, ty1 = int(ys.min()), int(ys.max()) + 1
        crop = crop[ty0:ty1, tx0:tx1]
        alpha_f = alpha_f[ty0:ty1, tx0:tx1]
        ch, cw = crop.shape[:2]

        # Wide scale range (0.16..0.72 of bg_h) so YOLO learns distant and close objects
        target_max = rng.uniform(0.16, 0.72) * bg_h
        scale = min(target_max / float(max(ch, cw)), (bg_w - 16) / float(cw), (bg_h - 16) / float(ch))
        pw = max(16, int(round(cw * scale)))
        ph = max(16, int(round(ch * scale)))
        crop_r = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
        alpha_r = cv2.resize(alpha_f, (pw, ph), interpolation=cv2.INTER_AREA)[:, :, None]

        # Slight lighting jitter to match indoor camera exposure
        gain = rng.uniform(0.85, 1.15)
        bias = rng.uniform(-12.0, 12.0)
        crop_r = np.clip(crop_r * gain + bias, 0.0, 255.0)

        canvas = cv2.resize(bg_bgr, (bg_w, bg_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        px = rng.randint(4, max(4, bg_w - pw - 4))
        py = rng.randint(4, max(4, bg_h - ph - 4))

        roi = canvas[py : py + ph, px : px + pw]
        canvas[py : py + ph, px : px + pw] = crop_r * alpha_r + roi * (1.0 - alpha_r)

        # Compute exact tight bounding box from alpha > 0.35 after pasting
        ays, axs = np.where(alpha_r[:, :, 0] > 0.35)
        if len(axs) < 12 or len(ays) < 12:
            continue
        bx0 = px + int(axs.min())
        bx1 = px + int(axs.max()) + 1
        by0 = py + int(ays.min())
        by1 = py + int(ays.max()) + 1

        stem = f"synth_{cls_idx}_{i:04d}"
        cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), np.clip(canvas, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])

        bxc = (bx0 + bx1) * 0.5 / bg_w
        byc = (by0 + by1) * 0.5 / bg_h
        bbw = (bx1 - bx0) / float(bg_w)
        bbh = (by1 - by0) / float(bg_h)
        bxc, byc, bbw, bbh = _clamp_box_xywh(bxc, byc, bbw, bbh)
        (out_lbl_dir / f"{stem}.txt").write_text(f"{cls_idx} {bxc:.6f} {byc:.6f} {bbw:.6f} {bbh:.6f}\n", encoding="utf-8")
        created += 1

    return created


def _has_openvino() -> bool:
    return importlib.util.find_spec("openvino") is not None


def _export_openvino(pt_path: Path, imgsz: int) -> Optional[Path]:
    """Export a PyTorch YOLO `.pt` checkpoint to lossless FP32 OpenVINO IR format."""
    if not _has_openvino() or not pt_path.exists():
        return None
    try:
        export_model = YOLO(str(pt_path))
        out = export_model.export(format="openvino", imgsz=imgsz, half=False)
        out_dir = Path(out) if out else YOLO_OPENVINO_DIR
        if out_dir.exists() and out_dir.resolve() != YOLO_OPENVINO_DIR.resolve():
            if YOLO_OPENVINO_DIR.exists():
                shutil.rmtree(YOLO_OPENVINO_DIR, ignore_errors=True)
            shutil.copytree(out_dir, YOLO_OPENVINO_DIR)
        has_xml = any(YOLO_OPENVINO_DIR.glob("*.xml"))
        has_bin = any(YOLO_OPENVINO_DIR.glob("*.bin"))
        if has_xml and has_bin:
            return YOLO_OPENVINO_DIR
    except Exception as exc:
        print(f"[OpenVINO] Export failed, falling back to PyTorch: {exc}")
    return None


class OfflineYoloObstacleAI:
    """Thread-safe offline YOLO26n + OpenVINO detector, dataset builder, and CPU trainer."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.infer_lock = threading.Lock()
        self.model: Optional[YOLO] = None
        self.class_names: List[str] = []
        self.model_mtime_ns: int = 0
        self.train_imgsz: int = 256
        self.infer_imgsz: int = 320
        self.runtime_backend: str = "PyTorch"
        self.model_label: str = "YOLO26n"

        if not YOLO_BASE_PATH.exists() and not YOLO_FALLBACK_BASE_PATH.exists():
            raise RuntimeError(
                f"Offline YOLO26n base weights missing at {YOLO_BASE_PATH}. "
                "Connect to the internet once and run `python download_weights.py`."
            )

        self._load_saved_model()

    @staticmethod
    def _is_openvino_fresh(pt_mtime_ns: int) -> bool:
        if not YOLO_OPENVINO_DIR.exists():
            return False
        xml_files = list(YOLO_OPENVINO_DIR.glob("*.xml"))
        bin_files = list(YOLO_OPENVINO_DIR.glob("*.bin"))
        if not xml_files or not bin_files:
            return False
        try:
            return xml_files[0].stat().st_mtime_ns >= pt_mtime_ns
        except OSError:
            return False

    def _load_saved_model(self) -> bool:
        if not YOLO_CUSTOM_PATH.exists():
            return False
        for attempt in range(3):
            try:
                stat_ns = YOLO_CUSTOM_PATH.stat().st_mtime_ns
                backend = "PyTorch"
                model: Optional[YOLO] = None

                if _has_openvino():
                    if not self._is_openvino_fresh(stat_ns):
                        _export_openvino(YOLO_CUSTOM_PATH, self.infer_imgsz)
                    if self._is_openvino_fresh(stat_ns):
                        try:
                            model = YOLO(str(YOLO_OPENVINO_DIR), task="detect")
                            backend = "OpenVINO"
                        except Exception as exc:
                            print(f"[OpenVINO] Load failed, falling back to PyTorch: {exc}")
                            model = None

                if model is None:
                    model = YOLO(str(YOLO_CUSTOM_PATH))
                    backend = "PyTorch"

                names_dict = getattr(model, "names", None) or {}
                if isinstance(names_dict, dict):
                    ordered_names = [str(names_dict[k]) for k in sorted(names_dict.keys())]
                else:
                    ordered_names = [str(n) for n in names_dict]

                dummy = np.zeros((self.infer_imgsz, self.infer_imgsz, 3), dtype=np.uint8)
                with self.infer_lock:
                    model.predict(
                        dummy,
                        imgsz=self.infer_imgsz,
                        conf=0.25,
                        device="cpu",
                        verbose=False,
                    )

                with self.lock:
                    self.model = model
                    self.class_names = ordered_names
                    self.model_mtime_ns = stat_ns
                    self.runtime_backend = backend
                return True
            except (OSError, RuntimeError, EOFError) as exc:
                if attempt < 2:
                    time.sleep(0.08)
                else:
                    print(f"[YOLO] Failed to load saved detector: {exc}")
            except Exception as exc:
                print(f"[YOLO] Failed to load saved detector: {exc}")
                return False
        return False

    def reload_if_updated(self) -> bool:
        """Hot-reload YOLO detector if custom_obstacle_yolo.pt changed on disk."""
        if not YOLO_CUSTOM_PATH.exists():
            return False
        try:
            current_mtime = YOLO_CUSTOM_PATH.stat().st_mtime_ns
        except OSError:
            return False
        with self.lock:
            known_mtime = self.model_mtime_ns
        if current_mtime != known_mtime:
            return self._load_saved_model()
        return False

    def train_from_dataset(
        self,
        epochs: int = 15,
        freeze: int = 4,
        max_per_class: int = 230,
        max_background: int = 150,
        synth_per_class: int = 45,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[int, float]:
        """Auto-label dataset/, assemble dataset_yolo/, and train YOLO11n offline on CPU."""
        all_classes = discover_dataset_classes()
        non_empty_slugs: List[str] = []
        class_images: Dict[str, List[Path]] = {}

        for slug, _ in all_classes:
            cdir = DATASET_DIR / slug
            if not cdir.exists():
                continue
            imgs = sorted(
                p for p in cdir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if imgs:
                non_empty_slugs.append(slug)
                limit = max_background if slug in BACKGROUND_SLUGS else max_per_class
                class_images[slug] = _balanced_sample(imgs, limit)

        object_classes = [s for s in non_empty_slugs if s not in BACKGROUND_SLUGS]
        if len(object_classes) < 1:
            raise ValueError(
                "Please capture photos for at least 1 object class (e.g. Mini Car or Traffic Cone) before training."
            )

        ensure_dataset_labels(non_empty_slugs, progress_cb=progress_cb, overwrite=False)

        if progress_cb:
            progress_cb("Building YOLO train/val dataset split...")

        if YOLO_DATASET_DIR.exists():
            shutil.rmtree(YOLO_DATASET_DIR, ignore_errors=True)

        for split in ("train", "val"):
            (YOLO_DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
            (YOLO_DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

        rng = random.Random(42)
        total_images = 0
        bg_paths: List[Path] = []
        for bg_slug in BACKGROUND_SLUGS:
            bg_dir = DATASET_DIR / bg_slug
            if bg_dir.exists():
                bg_paths.extend(
                    sorted(p for p in bg_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
                )

        train_items_by_cls: Dict[int, List[Tuple[Path, List[Tuple[float, float, float, float]]]]] = {}

        for slug in non_empty_slugs:
            imgs = list(class_images[slug])
            rng.shuffle(imgs)
            total_images += len(imgs)

            if len(imgs) >= 4:
                n_val = max(1, int(round(len(imgs) * 0.15)))
            elif len(imgs) >= 2:
                n_val = 1
            else:
                n_val = 0

            val_set = set(imgs[:n_val])
            cls_idx = object_classes.index(slug) if slug in object_classes else -1

            for idx, img_path in enumerate(imgs):
                split = "val" if img_path in val_set else "train"
                stem = f"{slug}_{idx:04d}_{img_path.stem}"
                dst_img = YOLO_DATASET_DIR / "images" / split / f"{stem}{img_path.suffix.lower()}"
                dst_lbl = YOLO_DATASET_DIR / "labels" / split / f"{stem}.txt"

                try:
                    os.link(img_path, dst_img)
                except OSError:
                    shutil.copy2(img_path, dst_img)

                if cls_idx < 0:
                    dst_lbl.write_text("", encoding="utf-8")
                else:
                    boxes = load_yolo_boxes(get_sidecar_label_path(img_path))
                    if not boxes:
                        boxes = [(0.5, 0.5, 0.72, 0.72)]
                    lines = [
                        f"{cls_idx} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
                        for xc, yc, bw, bh in boxes
                    ]
                    dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    if split == "train":
                        train_items_by_cls.setdefault(cls_idx, []).append((img_path, boxes))

        if bg_paths and synth_per_class > 0:
            if progress_cb:
                progress_cb("Generating background-composite training samples...")
            for cls_idx, items in train_items_by_cls.items():
                total_images += _generate_bg_composites(
                    items,
                    bg_paths,
                    cls_idx,
                    YOLO_DATASET_DIR / "images" / "train",
                    YOLO_DATASET_DIR / "labels" / "train",
                    synth_per_class,
                    rng,
                )

        data_yaml = YOLO_DATASET_DIR / "data.yaml"
        names_lines = "\n".join(f"  {i}: {slug}" for i, slug in enumerate(object_classes))
        yaml_text = (
            f"path: {YOLO_DATASET_DIR.resolve().as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "names:\n"
            f"{names_lines}\n"
        )
        data_yaml.write_text(yaml_text, encoding="utf-8")

        base_weights = YOLO_BASE_PATH if YOLO_BASE_PATH.exists() else YOLO_FALLBACK_BASE_PATH
        model_tag = "YOLO26n" if base_weights == YOLO_BASE_PATH else "YOLO11n"

        if progress_cb:
            progress_cb(f"Starting {model_tag} training ({epochs} epochs on CPU)...")

        train_model = YOLO(str(base_weights))

        def _on_fit_epoch_end(trainer) -> None:
            if not progress_cb:
                return
            tot = int(getattr(trainer, "epochs", epochs))
            ep = min(int(getattr(trainer, "epoch", 0)) + 1, tot)
            metrics = getattr(trainer, "metrics", {}) or {}
            map50 = float(metrics.get("metrics/mAP50(B)", 0.0) or 0.0)
            progress_cb(f"Training {model_tag} · Epoch {ep}/{tot} (mAP50: {map50 * 100.0:.1f}%)...")

        train_model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

        runs_project = MODELS_DIR / "yolo_runs"
        run_dir = runs_project / "obstacle_train"
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)

        results = train_model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=self.train_imgsz,
            batch=16,
            device="cpu",
            workers=0,
            amp=False,
            cache=True,
            freeze=freeze,
            box=9.0,
            cls=0.6,
            mosaic=1.0,
            mixup=0.0,
            degrees=0.0,
            erasing=0.10,
            scale=0.6,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.45,
            close_mosaic=max(4, epochs // 3),
            plots=False,
            verbose=False,
            exist_ok=True,
            project=str(runs_project),
            name="obstacle_train",
        )

        weights_dir = runs_project / "obstacle_train" / "weights"
        best_pt = weights_dir / "best.pt"
        last_pt = weights_dir / "last.pt"
        src_pt = best_pt if best_pt.exists() else last_pt
        if not src_pt.exists():
            raise RuntimeError("YOLO training finished but no best.pt/last.pt weights were produced.")

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        tmp_path = YOLO_CUSTOM_PATH.with_suffix(".pt.tmp")
        shutil.copy2(src_pt, tmp_path)
        os.replace(tmp_path, YOLO_CUSTOM_PATH)

        if _has_openvino():
            if progress_cb:
                progress_cb("Exporting OpenVINO CPU accelerator...")
            _export_openvino(YOLO_CUSTOM_PATH, self.infer_imgsz)

        results_dict = getattr(results, "results_dict", {}) or {}
        map50_pct = float(results_dict.get("metrics/mAP50(B)", 0.0) or 0.0) * 100.0

        self._load_saved_model()
        return total_images, map50_pct

    @staticmethod
    def _normalize_threshold(confidence_threshold: float) -> float:
        if 0.0 < confidence_threshold <= 1.0:
            return float(confidence_threshold) * 100.0
        return float(confidence_threshold)

    def predict_bgr_detailed(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float = 45.0,
        obstacle_event: bool = False,
    ) -> Tuple[str, float, float, List[Tuple[str, str, float]], List[Detection]]:
        """Run YOLO11n inference and return (label, conf_pct, inf_ms, per_class_scores, active_detections)."""
        t0 = time.perf_counter()
        with self.lock:
            model = self.model
            class_names = list(self.class_names)

        if model is None or not class_names:
            return "Untrained Model", 0.0, 0.0, [], []

        thresh_pct = self._normalize_threshold(confidence_threshold)
        peak_by_slug: Dict[str, float] = {slug: 0.0 for slug in class_names}
        active_detections: List[Detection] = []

        with self.infer_lock:
            results = model.predict(
                frame_bgr,
                imgsz=self.infer_imgsz,
                conf=0.10,
                iou=0.40,
                agnostic_nms=True,
                device="cpu",
                verbose=False,
            )

        if results:
            boxes_obj = results[0].boxes
            if boxes_obj is not None and len(boxes_obj) > 0:
                xyxy = boxes_obj.xyxy.cpu().numpy()
                confs = boxes_obj.conf.cpu().numpy()
                clss = boxes_obj.cls.cpu().numpy().astype(int)
                for (fx1, fy1, fx2, fy2), conf, cls_id in zip(xyxy, confs, clss):
                    if cls_id < 0 or cls_id >= len(class_names):
                        continue
                    slug = class_names[cls_id]
                    conf_pct = float(conf) * 100.0
                    if conf_pct > peak_by_slug.get(slug, 0.0):
                        peak_by_slug[slug] = conf_pct
                    if conf_pct >= thresh_pct:
                        active_detections.append(
                            Detection(
                                slug=slug,
                                display=format_class_slug(slug),
                                conf_pct=conf_pct,
                                x1=int(round(fx1)),
                                y1=int(round(fy1)),
                                x2=int(round(fx2)),
                                y2=int(round(fy2)),
                            )
                        )

        active_detections.sort(key=lambda d: d.conf_pct, reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        per_class_scores = sorted(
            [
                (slug, format_class_slug(slug), peak_by_slug.get(slug, 0.0))
                for slug in class_names
            ],
            key=lambda item: item[2],
            reverse=True,
        )

        if active_detections:
            top = active_detections[0]
            return top.display, top.conf_pct, elapsed_ms, per_class_scores, active_detections

        best_raw_conf = per_class_scores[0][2] if per_class_scores else 0.0
        primary_label = "Unknown Obstacle" if obstacle_event else "No Obstacle"
        return primary_label, best_raw_conf, elapsed_ms, per_class_scores, []

    def predict_bgr(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float = 45.0,
        obstacle_event: bool = False,
    ) -> Tuple[str, float, float, List[Detection]]:
        """Convenience wrapper returning (display_label, conf_pct, inf_ms, active_detections)."""
        label, conf_pct, elapsed_ms, _, detections = self.predict_bgr_detailed(
            frame_bgr, confidence_threshold, obstacle_event=obstacle_event
        )
        return label, conf_pct, elapsed_ms, detections
