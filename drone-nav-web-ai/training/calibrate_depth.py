#!/usr/bin/env python3
"""Calibrate metric depth scale and camera focal length from known reference distances.

1) Depth scale   Z_true = scale * Z_measured + shift
   Record pairs while the dashboard has depth_scale=1.0 / depth_shift=0.0 (Settings -> Reset), then:
     python training/calibrate_depth.py depth --pairs "2.3:2.0,3.8:3.0,5.9:5.0"
     python training/calibrate_depth.py depth --csv pairs.csv --scale-only        # csv: measured,true
2) Focal length  fx = pixel_width * distance / real_width    (object of known width at known distance)
     python training/calibrate_depth.py focal --obs "212:2.0:0.60,105:4.0:0.60"   # px_width:distance_m:real_width_m
Writes models/calibration.json, which backend/config.py loads at start-up.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "models" / "calibration.json"


def load():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save(d):
    OUT.parent.mkdir(exist_ok=True); cur = load(); cur.update(d); OUT.write_text(json.dumps(cur, indent=2)); print("wrote", OUT, "->", d)


def depth(a):
    if a.pairs: rows = [tuple(map(float, p.split(":"))) for p in a.pairs.split(",")]
    else: rows = [tuple(map(float, l.split(",")[:2])) for l in Path(a.csv).read_text().splitlines() if l.strip() and l[0].isdigit()]
    m, t = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    if len(m) < (1 if a.scale_only else 2): sys.exit("need more reference pairs")
    if a.scale_only: scale, shift = float((m * t).sum() / (m * m).sum()), 0.0
    else: scale, shift = (float(v) for v in np.polyfit(m, t, 1))
    pred = scale * m + shift
    rmse = float(np.sqrt(np.mean((pred - t) ** 2))); rel = float(np.mean(np.abs(pred - t) / t) * 100)
    print(f"before: mean abs error {np.mean(np.abs(m - t) / t) * 100:.1f}%   after: RMSE {rmse:.3f} m, mean abs error {rel:.1f}%")
    print(f"depth_scale={scale:.4f}  depth_shift={shift:.4f}")
    save(dict(depth_scale=round(scale, 5), depth_shift=round(shift, 5)))


def focal(a):
    fx = [float(w) * float(z) / float(rw) for w, z, rw in (o.split(":") for o in a.obs.split(","))]
    print("per-observation fx:", [round(v, 1) for v in fx], "| median:", round(float(np.median(fx)), 1))
    save(dict(fx_px=round(float(np.median(fx)), 2)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    d = s.add_parser("depth"); d.add_argument("--pairs"); d.add_argument("--csv"); d.add_argument("--scale-only", action="store_true"); d.set_defaults(f=depth)
    f = s.add_parser("focal"); f.add_argument("--obs", required=True); f.set_defaults(f=focal)
    a = ap.parse_args()
    if a.cmd == "depth" and not (a.pairs or a.csv): sys.exit("give --pairs or --csv")
    a.f(a)
