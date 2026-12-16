"""End-to-end check of the perception+navigation pipeline against the synthetic scene's ground truth.
Run:  python tests/selftest.py
"""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from backend.config import Config
from backend.camera_stream import SyntheticScene
from backend.detector import Detector
from backend.depth_estimator import DepthEstimator
from backend.geometry_estimator import estimate, ObstacleTracker
from backend.navigator import Navigator

cfg = Config(); cfg.detector_backend = "contour"; cfg.depth_backend = "heuristic"
scene, det, dep, nav = SyntheticScene(cfg), Detector(cfg), DepthEstimator(cfg), Navigator(cfg)
fails = []

def run(t, tracker=None):
    frame, truth = scene.render(t)
    dets = det.detect(frame)
    depth = dep.estimate(frame, dets)
    obs = estimate(dets, depth, cfg, True)
    if tracker: obs = tracker.update(obs, cfg)
    return frame, truth, obs

# 1) metric accuracy (FR-04): match each truth obstacle to nearest detection
errs_z, errs_w, errs_h, found, total = [], [], [], 0, 0
for t in [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]:
    _, truth, obs = run(t)
    for tr in truth:
        if tr["z"] < 1.2: continue
        total += 1
        c = min(obs, key=lambda o: abs(o.z_m - tr["z"]) + abs(o.x_m - tr["x"]), default=None)
        if c and abs(c.x_m - tr["x"]) < 0.4 and abs(c.z_m - tr["z"]) < 1.0:
            found += 1; errs_z.append(abs(c.z_m - tr["z"]) / tr["z"])
            errs_w.append(abs(c.width_m - tr["w"])); errs_h.append(abs(c.height_m - tr["h"]))
print(f"detected {found}/{total} ground-truth obstacles")
print(f"distance error  mean {100*np.mean(errs_z):.1f}%  max {100*max(errs_z):.1f}%")
print(f"width error     mean {np.mean(errs_w):.2f} m   height error mean {np.mean(errs_h):.2f} m")
if found / total < 0.9: fails.append("detection recall < 90%")
if np.mean(errs_z) > 0.08: fails.append("mean distance error > 8%")
if np.mean(errs_w) > 0.15 or np.mean(errs_h) > 0.15: fails.append("dimension error > 0.15 m")

# 2) navigation decisions (FR-06 / US-04)
print("\nnavigation timeline (box approaches the centre corridor):")
seen = {}
tr = ObstacleTracker()
for t in np.arange(0, 24, 0.5):
    _, truth, obs = run(float(t), tr)
    d = nav.decide(obs, True)
    seen.setdefault(d.action, []).append(round(float(t), 1))
    if int(t * 2) % 6 == 0:
        print(f"  t={t:4.1f}s  box z={next(o for o in truth if o['name']=='box')['z']:.1f}  centre={d.zones['center']['status']:7s} L={d.zones['left']['status']:7s} R={d.zones['right']['status']:7s} -> {d.action} {d.steer_deg:+.0f}deg  {d.reason}")
print("actions seen:", {k: len(v) for k, v in seen.items()})
for need in ("FORWARD", "STEER_LEFT", "STEER_RIGHT", "HOLD"):
    pass
if "FORWARD" not in seen: fails.append("never FORWARD")
if not ({"STEER_LEFT", "STEER_RIGHT", "HOLD"} & set(seen)): fails.append("never avoided/stopped for approaching box")

# 3) fail-safe (NFR)
d = nav.decide([], stream_ok=False)
assert d.action == "HOLD" and d.banner, "stream loss must HOLD with banner"
d = nav.decide([], stream_ok=True, inference_ok=False)
assert d.action == "HOLD" and d.banner
print("\nfail-safe: stream-lost and inference-failed both -> HOLD with banner  OK")

# 4) synthetic unit cases for navigator
from backend.geometry_estimator import Obstacle, fill_metrics
def mk(x, z, w, h, i=1):
    o = Obstacle("box", .9, 0, 0, 10, 10, z, id=i); o.x_m, o.width_m, o.height_m, o.dist_m = x, w, h, z; return o
d = nav.decide([mk(0, 1.2, .6, 1.0)], True); assert d.action in ("STEER_LEFT", "STEER_RIGHT"), d.action
d = nav.decide([mk(0, 1.2, .6, .2)], True);  assert d.action == "CLIMB_OR_CLEAR", d.action
d = nav.decide([mk(0, .6, .6, 1.0)], True);  assert d.action == "HOLD"
d = nav.decide([mk(0, 1.2, .6, 1.0, 1), mk(-1.0, 1.2, .6, 1.0, 2), mk(1.0, 1.2, .6, 1.0, 3)], True); assert d.action == "HOLD", d.action
d = nav.decide([mk(0, 1.2, .6, 1.0, 1), mk(-1.0, 1.2, .6, 1.0, 2)], True); assert d.action == "STEER_RIGHT", d.action
d = nav.decide([mk(0, 6, .6, 1.0)], True); assert d.action == "FORWARD" and d.zones["center"]["status"] == "CLEAR"
print("navigator unit cases (steer / climb / stop / all-blocked / clear)  OK")

print("\nRESULT:", "FAIL - " + "; ".join(fails) if fails else "PASS")
sys.exit(1 if fails else 0)
