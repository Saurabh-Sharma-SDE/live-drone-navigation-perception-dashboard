#!/usr/bin/env python3
"""Fine-tune + validate + export the obstacle detector (Ultralytics YOLO).

  python training/train_detector.py --epochs 50 --model yolov8n.pt --device 0
Outputs: models/best.pt (+ models/best.onnx). backend/detector.py picks models/best.* up automatically.
"""
import argparse, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "training" / "dataset.yaml"))
    ap.add_argument("--model", default="yolov8n.pt", help="starting weights (yolov8n.pt / yolo11n.pt / ...)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for first GPU, 'cpu' otherwise (auto if omitted)")
    ap.add_argument("--no-onnx", action="store_true")
    a = ap.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics is not installed:  pip install ultralytics   (see requirements.txt)")

    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project=str(ROOT / "runs"), name="obstacle", exist_ok=True, patience=20)
    metrics = model.val(data=a.data, split="val")
    print(f"\nvalidation  mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}  precision={metrics.box.mp:.3f}  recall={metrics.box.mr:.3f}")
    best = ROOT / "runs" / "obstacle" / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "models" / "best.pt")
    if not a.no_onnx:
        out = YOLO(str(best)).export(format="onnx", imgsz=a.imgsz, simplify=True)
        shutil.copy(out, ROOT / "models" / "best.onnx")
    print("saved ->", ROOT / "models")


if __name__ == "__main__":
    main()
