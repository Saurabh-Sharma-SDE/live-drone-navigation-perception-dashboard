#!/usr/bin/env python3
"""Fine-tune a YOLO detector on your obstacle dataset, validate, and export for inference.

  python training/train_detector.py --model yolov8n.pt --epochs 80 --imgsz 640 --export onnx

Best weights are copied to models/best.pt  ->  set MODEL_PATH=models/best.pt to use them.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt", help="starting weights (n/s/m ... or a previous best.pt)")
    ap.add_argument("--data", default=str(Path(__file__).with_name("dataset.yaml")))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="", help="'' auto, 'cpu', '0'")
    ap.add_argument("--export", default="", choices=["", "onnx", "engine", "openvino", "tflite"],
                    help="optional extra export for fast / edge inference")
    a = ap.parse_args()

    from ultralytics import YOLO  # heavy import, keep after arg parsing

    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device or None,
                project=str(ROOT / "models" / "runs"), name="obstacle", exist_ok=True,
                patience=20, mosaic=1.0, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4)   # lighting robustness
    best = Path(model.trainer.best)
    dest = ROOT / "models" / "best.pt"
    shutil.copy2(best, dest)
    print(f"best weights -> {dest}")

    metrics = YOLO(str(dest)).val(data=a.data, split="val", device=a.device or None)
    print(f"val mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")

    if a.export:
        out = YOLO(str(dest)).export(format=a.export, imgsz=a.imgsz)
        print(f"exported -> {out}")


if __name__ == "__main__":
    main()
