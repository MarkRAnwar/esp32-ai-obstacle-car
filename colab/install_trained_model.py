#!/usr/bin/env python3
"""
Install a newly trained YOLO model downloaded from Google Colab into
`pc_ai_dashboard/models/custom_obstacle_yolo.pt`, backing up the old one
and refreshing the OpenVINO CPU model automatically.
"""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

COLAB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = COLAB_DIR.parent
DASHBOARD_DIR = PROJECT_ROOT / "pc_ai_dashboard"
MODELS_DIR = DASHBOARD_DIR / "models"
TARGET_PT = MODELS_DIR / "custom_obstacle_yolo.pt"
BACKUP_DIR = MODELS_DIR / "backups"
OPENVINO_DIR = MODELS_DIR / "custom_obstacle_yolo_openvino_model"


def _find_candidate(arg_path: str | None) -> Path:
    if arg_path:
        p = Path(arg_path.strip('"')).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"[ERROR] File not found: {p}")
        return p

    # Check Downloads folder for the newest matching .pt file
    downloads = Path.home() / "Downloads"
    candidates: list[Path] = []
    if downloads.exists():
        for pattern in ("custom_obstacle_yolo*.pt", "best*.pt"):
            candidates.extend(downloads.glob(pattern))
    candidates.extend(COLAB_DIR.glob("custom_obstacle_yolo*.pt"))
    candidates.extend(COLAB_DIR.glob("best*.pt"))

    if not candidates:
        raise SystemExit(
            "[ERROR] No downloaded model found.\n"
            "Pass the path as an argument, or drag-and-drop your .pt file onto install_new_model.bat."
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main() -> None:
    src = _find_candidate(sys.argv[1] if len(sys.argv) > 1 else None)
    size_mb = src.stat().st_size / (1024 * 1024)
    print(f"Selected model: {src} ({size_mb:.2f} MB)")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET_PT.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = BACKUP_DIR / f"custom_obstacle_yolo_{stamp}.pt"
        shutil.copy2(TARGET_PT, backup_path)
        print(f"Backed up previous model to: {backup_path}")

    tmp_path = TARGET_PT.with_suffix(".pt.tmp")
    shutil.copy2(src, tmp_path)
    tmp_path.replace(TARGET_PT)
    print(f"[OK] Installed: {TARGET_PT}")

    # Refresh OpenVINO IR immediately if openvino is installed
    sys.path.insert(0, str(DASHBOARD_DIR))
    try:
        from yolo_engine import _export_openvino, _has_openvino

        if _has_openvino():
            print("Exporting OpenVINO CPU accelerator (this takes ~10-20s)...")
            out = _export_openvino(TARGET_PT, imgsz=320)
            if out:
                print(f"[OK] OpenVINO refreshed: {out}")
            else:
                print("[WARN] OpenVINO export returned None; dashboard will retry on launch.")
        else:
            print("[INFO] OpenVINO not installed in this Python env; dashboard will auto-export when launched.")
    except Exception as exc:
        print(f"[WARN] Could not refresh OpenVINO right now ({exc}).")
        # Remove stale OpenVINO dir so dashboard cleanly regenerates on next launch
        if OPENVINO_DIR.exists():
            shutil.rmtree(OPENVINO_DIR, ignore_errors=True)
            print("[INFO] Cleared old OpenVINO cache so the dashboard will rebuild it on next launch.")

    print("\nAll set! Run run_dashboard.bat to test your new model.")


if __name__ == "__main__":
    main()
