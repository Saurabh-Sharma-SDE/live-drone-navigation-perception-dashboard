#!/usr/bin/env python3
"""Calibrate monocular depth scale and camera focal length from known reference distances.

Depth scale  (metric = scale * raw + shift)
  Collect pairs of (what the system reported, what you measured with a tape) at several
  distances, e.g. a CSV with header `estimated_m,true_m`:

      python training/calibrate_depth.py depth --csv pairs.csv            # scale only (through origin)
      python training/calibrate_depth.py depth --csv pairs.csv --affine   # scale + shift
      python training/calibrate_depth.py depth --pair 1.8 2.0 --pair 3.6 4.0 --pair 5.1 6.0

  Use the *uncalibrated* readings (while depth_scale = 1, shift = 0) or pass --current-scale
  if the readings were taken with the current calibration active.

Focal length  (fx = pixel_width * distance / real_width)
      python training/calibrate_depth.py focal --pixel-width 212 --real-width 0.30 --distance 2.0

Results are written to models/depth_calibration.json and picked up at server start.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.config import CALIB_PATH, save_depth_calibration  # noqa: E402


def fit_depth(est: np.ndarray, true: np.ndarray, affine: bool):
    if affine:
        A = np.stack([est, np.ones_like(est)], axis=1)
        (scale, shift), *_ = np.linalg.lstsq(A, true, rcond=None)
    else:
        scale, shift = float((est @ true) / (est @ est)), 0.0
    pred = scale * est + shift
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    mape = float(np.mean(np.abs(pred - true) / true) * 100)
    return float(scale), float(shift), rmse, mape


def cmd_depth(a) -> None:
    pairs = [tuple(p) for p in (a.pair or [])]
    if a.csv:
        with open(a.csv, newline="") as f:
            for r in csv.DictReader(f):
                pairs.append((float(r["estimated_m"]), float(r["true_m"])))
    if len(pairs) < (3 if a.affine else 1):
        sys.exit("need more reference pairs (>=1 for scale only, >=3 for --affine)")
    est = np.array([p[0] for p in pairs], float)
    true = np.array([p[1] for p in pairs], float)
    scale, shift, rmse, mape = fit_depth(est, true, a.affine)
    if a.current_scale:
        scale *= a.current_scale      # readings already included the current scale
        shift = shift
    print(f"scale = {scale:.4f}  shift = {shift:.4f} m  |  RMSE {rmse:.3f} m  MAPE {mape:.1f}% over {len(pairs)} points")
    if not a.dry_run:
        save_depth_calibration(scale, shift)
        print(f"saved -> {CALIB_PATH}")


def cmd_focal(a) -> None:
    fx = a.pixel_width * a.distance / a.real_width
    print(f"fx = {fx:.1f} px at frame width {a.frame_width}  (hfov = {2 * np.degrees(np.arctan(a.frame_width / 2 / fx)):.1f} deg)")
    if not a.dry_run:
        save_depth_calibration(*(_current()), fx=fx, frame_width=a.frame_width)
        print(f"saved -> {CALIB_PATH}  (set FRAME_WIDTH={a.frame_width} if you changed it)")


def _current():
    import json
    if CALIB_PATH.exists():
        d = json.loads(CALIB_PATH.read_text())
        return d.get("scale", 1.0), d.get("shift", 0.0)
    return 1.0, 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("depth")
    d.add_argument("--csv")
    d.add_argument("--pair", nargs=2, type=float, action="append", metavar=("EST", "TRUE"))
    d.add_argument("--affine", action="store_true")
    d.add_argument("--current-scale", type=float, default=0.0)
    d.add_argument("--dry-run", action="store_true")
    d.set_defaults(fn=cmd_depth)
    f = sub.add_parser("focal")
    f.add_argument("--pixel-width", type=float, required=True)
    f.add_argument("--real-width", type=float, required=True)
    f.add_argument("--distance", type=float, required=True)
    f.add_argument("--frame-width", type=int, default=640)
    f.add_argument("--dry-run", action="store_true")
    f.set_defaults(fn=cmd_focal)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
