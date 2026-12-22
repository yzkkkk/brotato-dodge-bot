from __future__ import annotations

import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "training" / "dataset_v3" / "data.yaml"
RUNS_DIR = ROOT / "training" / "runs"
MODEL_OUT = ROOT / "models" / "brotato_yolo11s.pt"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available")

    print(f"Targeted fine-tuning 9-class YOLO11s @ 800px on {torch.cuda.get_device_name(0)}...")
    model = YOLO(str(MODEL_OUT))
    results = model.train(
        data=str(DATA_YAML),
        epochs=10,
        imgsz=800,
        batch=24,
        device=0,
        workers=4,
        amp=True,
        cache="ram",
        lr0=0.0015,
        lrf=0.05,
        project=str(RUNS_DIR),
        name="brotato_yolo11s_9cls_800_v2",
        exist_ok=True,
        flipud=0.0,
        fliplr=0.5,
        degrees=0.0,
        translate=0.12,
        scale=0.35,
        mosaic=0.45,
        close_mosaic=3,
        hsv_h=0.010,
        hsv_s=0.22,
        hsv_v=0.20,
        verbose=True,
    )

    best_pt = RUNS_DIR / "brotato_yolo11s_9cls_800_v2" / "weights" / "best.pt"
    shutil.copy2(best_pt, MODEL_OUT)
    print(f"\n[DONE] Updated {MODEL_OUT}")
    print(f"Metrics: {getattr(results, 'results_dict', {})}")


if __name__ == "__main__":
    main()
