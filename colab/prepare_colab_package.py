#!/usr/bin/env python3
"""
Pack the ESP32 AI Obstacle Car dataset, base weights, and Colab notebook
into `colab/upload_to_drive/` so you can drag-and-drop it straight to Google Drive.
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

COLAB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = COLAB_DIR.parent
DASHBOARD_DIR = PROJECT_ROOT / "pc_ai_dashboard"
DATASET_DIR = DASHBOARD_DIR / "dataset"
MODELS_DIR = DASHBOARD_DIR / "models"
OUTPUT_DIR = COLAB_DIR / "upload_to_drive"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
BACKGROUND_SLUGS = {"background_unknown"}


def main() -> None:
    if not DATASET_DIR.exists():
        raise SystemExit(f"[ERROR] Dataset folder not found: {DATASET_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = OUTPUT_DIR / "dataset.zip"

    print(f"Scanning dataset: {DATASET_DIR}")
    print("-" * 60)

    total_imgs = 0
    total_txts = 0
    missing_labels = 0
    files_to_pack: list[tuple[Path, str]] = []

    for class_dir in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir()):
        imgs = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        txts = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".txt"
        )
        if not imgs:
            continue

        img_stems = {p.stem for p in imgs}
        txt_stems = {p.stem for p in txts}
        missing = 0 if class_dir.name in BACKGROUND_SLUGS else len(img_stems - txt_stems)
        missing_labels += missing
        total_imgs += len(imgs)
        total_txts += len(txts)

        tag = " (background negatives)" if class_dir.name in BACKGROUND_SLUGS else ""
        miss_note = f"  [!] {missing} missing .txt" if missing else ""
        print(f"  {class_dir.name:<22} {len(imgs):>4} images, {len(txts):>4} labels{tag}{miss_note}")

        for p in imgs:
            files_to_pack.append((p, f"dataset/{class_dir.name}/{p.name}"))
        for p in txts:
            files_to_pack.append((p, f"dataset/{class_dir.name}/{p.name}"))

    if total_imgs == 0:
        raise SystemExit("[ERROR] No images found inside pc_ai_dashboard/dataset/.")

    print("-" * 60)
    print(f"Packing {len(files_to_pack)} files ({total_imgs} images) into {zip_path.name}...")

    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for src, arcname in files_to_pack:
            zf.write(src, arcname=arcname)
    tmp_zip.replace(zip_path)

    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"  [OK] {zip_path.name} ({zip_mb:.1f} MB)")

    # Copy helper model weights if present
    for model_name in ("yolo26n.pt", "custom_obstacle_yolo.pt"):
        src = MODELS_DIR / model_name
        if src.exists():
            dst = OUTPUT_DIR / model_name
            shutil.copy2(src, dst)
            mb = dst.stat().st_size / (1024 * 1024)
            print(f"  [OK] {model_name} ({mb:.2f} MB)")
        else:
            print(f"  [--] {model_name} not found locally (Colab will download if needed)")

    # Copy notebook alongside so everything to upload is in one folder
    notebook_src = COLAB_DIR / "ESP32_Car_YOLO26n_Colab_Training.ipynb"
    if notebook_src.exists():
        shutil.copy2(notebook_src, OUTPUT_DIR / notebook_src.name)
        print(f"  [OK] {notebook_src.name}")

    print()
    print("=" * 60)
    print("DONE! Upload the contents of this folder to Google Drive:")
    print(f"  Local folder : {OUTPUT_DIR}")
    print("  Drive folder : My Drive/ESP32_AI_Car_Colab/")
    print("=" * 60)
    if missing_labels:
        print(
            f"\n[TIP] {missing_labels} object image(s) are missing .txt label files.\n"
            "      Use 'Review Boxes' in the PC dashboard before re-packing if you want\n"
            "      custom bounding boxes for them."
        )


if __name__ == "__main__":
    main()
