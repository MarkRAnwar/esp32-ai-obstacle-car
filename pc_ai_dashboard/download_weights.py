"""
One-Time Online Setup: Cache YOLO26n Base Weights & Font Locally
-----------------------------------------------------------------
Run this script ONCE while your PC has internet access.
It downloads the official Ultralytics YOLO26n (`yolo26n.pt`) base model and
caches the rendering font locally so that `app.py` and `yolo_engine.py` work
100% offline when your PC connects to the ESP32-CAM's "RobotCar_AI" hotspot.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")


def main() -> None:
    from ultralytics import YOLO, settings
    from ultralytics.utils.checks import check_font

    settings.update({"sync": False})

    base_dir = Path(__file__).resolve().parent
    models_dir = base_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / "yolo26n.pt"
    cwd_weight = Path.cwd() / "yolo26n.pt"

    print("Downloading Ultralytics YOLO26n base weights (yolo26n.pt)...")
    if out_path.exists() and out_path.stat().st_size > 4_000_000:
        print(f"YOLO26n already cached at: {out_path}")
        YOLO(str(out_path))
    else:
        _ = YOLO("yolo26n.pt")
        if cwd_weight.exists() and cwd_weight.resolve() != out_path.resolve():
            shutil.move(str(cwd_weight), str(out_path))
        elif not out_path.exists():
            model = YOLO("yolo26n.pt")
            ckpt_path = Path(getattr(model, "ckpt_path", ""))
            if ckpt_path.exists():
                shutil.copy2(str(ckpt_path), str(out_path))
            if cwd_weight.exists() and cwd_weight.resolve() != out_path.resolve():
                cwd_weight.unlink()

    if not out_path.exists() or out_path.stat().st_size <= 4_000_000:
        raise RuntimeError(f"Failed to cache valid yolo26n.pt at {out_path}")

    try:
        check_font("Arial.ttf")
        print("Cached Ultralytics offline font (Arial.ttf).")
    except Exception as exc:
        print(f"[Warn] Could not pre-cache Arial.ttf: {exc}")

    print(f"Saved offline YOLO26n weights to: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    print("You can now disconnect from the internet and connect to 'RobotCar_AI'!")


if __name__ == "__main__":
    main()
