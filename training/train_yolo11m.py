from __future__ import annotations

import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "training" / "dataset_v3" / "data.yaml"
RUNS_DIR = ROOT / "training" / "runs"
MODEL_OUT = ROOT / "models" / "brotato_yolo11m.pt"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available in PyTorch!")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"Training 9-class YOLO11m (20.1M params) @ 800px on {gpu_name} ({vram_gb:.1f} GB VRAM)...")

    model = YOLO("yolo11m.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=25,
        imgsz=800,
        batch=8,
        device=0,
        workers=4,
        amp=True,
        cache="ram",
        project=str(RUNS_DIR),
        name="brotato_yolo11m_9cls_800",
        exist_ok=True,
        flipud=0.0,
        fliplr=0.5,
        degrees=0.0,
        translate=0.12,
        scale=0.35,
        mosaic=0.60,
        close_mosaic=6,
        hsv_h=0.010,
        hsv_s=0.25,
        hsv_v=0.22,
        patience=10,
        verbose=True,
    )

    best_pt = RUNS_DIR / "brotato_yolo11m_9cls_800" / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained weights at {best_pt}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, MODEL_OUT)
    print(f"\n[DONE] Saved 9-class YOLO11m @ 800px model to: {MODEL_OUT}")
    print(f"Metrics: {getattr(results, 'results_dict', {})}")


if __name__ == "__main__":
    main()
