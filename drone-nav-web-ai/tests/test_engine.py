"""Engine-level tests: phone ingest path, fail-safes, calibration. Run: python tests/test_engine.py"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2, numpy as np
from backend.config import Config
from backend.engine import Engine
from backend.camera_stream import SyntheticScene

def wait(eng, pred, timeout=6):
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = eng.packet
        if p and pred(p): return p
        time.sleep(0.05)
    raise AssertionError("timeout waiting for condition; last=" + str(eng.packet and eng.packet["telemetry"]["action"]))

cfg = Config(); cfg.source = "browser"; cfg.stale_timeout_s = 1.0
eng = Engine(cfg); eng.start()

# 1. no video yet -> fail-safe HOLD + banner
p = wait(eng, lambda p: True)
t = p["telemetry"]; assert t["action"] == "HOLD" and t["banner"] and not t["stream_ok"]
print("1 no stream      ->", t["action"], "|", t["banner"])

# 2. phone pushes JPEG frames (what /ws/ingest does) -> live pipeline
sc = SyntheticScene(cfg); frame, _ = sc.render(2.0)
ok, buf = cv2.imencode(".jpg", frame)
stop = False
import threading
def feeder():
    while not stop: eng.camera.push_jpeg(buf.tobytes()); time.sleep(0.07)
th = threading.Thread(target=feeder, daemon=True); th.start()
p = wait(eng, lambda p: p["telemetry"]["stream_ok"] and p["frame"])
t = p["telemetry"]; print("2 phone frames   ->", t["action"], f"| {len(t['obstacles'])} obstacles | {t['fps']} fps")
assert len(t["obstacles"]) >= 3
json.dumps(p)  # fully serialisable

# 3. calibration: pretend true distance of nearest obstacle is 20% larger -> scale ~1.2
o = min(t["obstacles"], key=lambda o: o["z"]); before = o["z"]
r = eng.calibrate(o["id"], before * 1.2); print("3 calibrate      ->", r)
assert r["ok"] and abs(r["depth_scale"] - 1.2) < 0.05
time.sleep(0.6); p = eng.packet; o2 = [x for x in p["telemetry"]["obstacles"] if x["id"] != -1]
assert min(x["z"] for x in o2) > before * 1.1
eng.calibrate  # reset
cfg.update({"depth_scale": 1.0}); eng.tracker.reset()

# 4. stream drops mid-run -> HOLD with banner within stale timeout
stop = True; th.join(); t0 = time.time()
p = wait(eng, lambda p: not p["telemetry"]["stream_ok"], timeout=5)
print(f"4 stream dropped -> {p['telemetry']['action']} after {time.time()-t0:.1f}s | {p['telemetry']['banner']}")
assert p["telemetry"]["action"] == "HOLD" and "LOST" in p["telemetry"]["banner"]

# 5. inference failure -> HOLD (monkeypatch detector to raise)
eng.detector.detect = lambda f: (_ for _ in ()).throw(RuntimeError("boom"))
stop = False; th = threading.Thread(target=feeder, daemon=True); th.start()
p = wait(eng, lambda p: "INFERENCE" in p["telemetry"]["banner"])
print("5 inference fail ->", p["telemetry"]["action"], "|", p["telemetry"]["banner"]); assert p["telemetry"]["action"] == "HOLD"
stop = True; eng.stop()
print("\nALL ENGINE TESTS PASSED")
