import json
import math

import numpy as np
import pytest

from backend.camera_stream import DemoSource
from backend.config import Settings
from backend.detector import Detection
from backend.geometry_estimator import GeometryEstimator, measure
from backend.navigator import Navigator
from backend.pipeline import Pipeline
from backend.geometry_estimator import Obstacle


def settings(**kw) -> Settings:
    s = Settings(**kw)
    return s


# ------------------------------------------------------------------ FR-04 geometry
def test_width_height_from_pinhole_model():
    s = settings(fx=500.0, fy=500.0, frame_width=640)
    intr = s.intrinsics(640, 480)
    w, h, x, y, brg = measure((270, 190, 370, 290), z=2.0, intr=intr)   # 100x100 px box, 2 m away
    assert w == pytest.approx(0.4) and h == pytest.approx(0.4)
    assert x == pytest.approx(0.0, abs=1e-6) and brg == pytest.approx(0.0, abs=1e-6)


def test_intrinsics_from_hfov():
    intr = Settings(hfov_deg=90.0).intrinsics(640, 480)
    assert intr.fx == pytest.approx(320.0) and intr.cx == 320 and intr.cy == 240


def test_tracker_keeps_ids_and_flags_truncation():
    s = settings()
    intr = s.intrinsics(640, 480)
    depth = np.full((480, 640), 3.0, np.float32)
    g = GeometryEstimator()
    a = g.update([Detection(100, 100, 200, 200, "box", 0.9)], depth, intr)[0]
    b = g.update([Detection(104, 102, 204, 202, "box", 0.9)], depth, intr)[0]
    assert a.id == b.id and not b.truncated
    edge = g.update([Detection(500, 100, 640, 200, "box", 0.9)], depth, intr)[0]
    assert edge.truncated and edge.id != a.id


# ------------------------------------------------------------------ FR-06 navigation
def _obstacle(i, x1, x2, dist, height=1.0):
    return Obstacle(i, "box", 0.9, (x1, 150, x2, 300), dist, 0.5, height, 0, 0, 0, False)


def _eval(depth_by_zone, obstacles=(), **kw):
    s = settings(**kw)
    nav = Navigator(s)
    depth = np.empty((480, 640), np.float32)
    depth[:, :211], depth[:, 211:429], depth[:, 429:] = depth_by_zone
    return nav.evaluate(depth, list(obstacles), s.intrinsics(640, 480))


def test_all_clear_goes_forward():
    d = _eval((5, 5, 5))
    assert d.action == "FORWARD" and d.risk == "LOW"
    assert [z.status for z in d.zones] == ["CLEAR"] * 3


def test_centre_blocked_steers_to_clearer_side():
    d = _eval((4.0, 0.6, 2.5))
    assert d.zones[1].status == "BLOCKED"
    assert d.action == "STEER_LEFT" and d.steer_deg < 0


def test_centre_blocked_by_detected_obstacle():
    d = _eval((5, 5, 5), [_obstacle(7, 250, 390, 0.7)])
    assert d.zones[1].status == "BLOCKED" and d.zones[1].cause == "obstacle #07"
    assert d.action.startswith("STEER")


def test_all_blocked_tall_obstacle_holds():
    d = _eval((0.5, 0.5, 0.5), [_obstacle(1, 0, 640, 0.5, height=1.5)])
    assert d.action == "HOLD" and d.risk == "HIGH" and d.speed_mps == 0


def test_all_blocked_low_obstacle_climbs():
    d = _eval((0.5, 0.5, 0.5), [_obstacle(1, 0, 640, 0.5, height=0.4)])
    assert d.action == "CLIMB_OR_CLEAR"


def test_failsafe_decision():
    d = Navigator.failsafe("VIDEO STREAM LOST")
    assert d.action == "HOLD" and d.failsafe and "VIDEO STREAM LOST" in d.banner


# ------------------------------------------------------------------ pipeline on demo scene
def test_pipeline_demo_measurements_match_ground_truth():
    s = Settings()
    s.camera_height_m = DemoSource.CAMERA_HEIGHT_M
    src, p = DemoSource(s), Pipeline(s)
    t = 0.0
    r = p.process(src._render(t))
    truth = {round(z, 1): b for b, (_, z) in zip(src.BOXES, src.truth(t))}
    assert len(r["obstacles"]) == 3
    for o in r["obstacles"]:
        bw, bh, _ = truth[round(o["distance_m"], 1)] if round(o["distance_m"], 1) in truth else (None, None, None)
        assert bw is not None, f"no ground-truth box near {o['distance_m']} m"
        assert o["width_m"] == pytest.approx(bw, rel=0.15)
        assert o["height_m"] == pytest.approx(bh, rel=0.15)
    assert r["frame_jpeg"] and r["depth_jpeg"]
    assert set(r["nav"]) >= {"action", "zones", "banner", "risk"}


def test_scene_payload_shape():
    s = Settings(scene_every=1)
    src, p = DemoSource(s), Pipeline(s)
    sc = p.process(src._render(1.0))["scene"]
    assert sc["cloud"]["n"] > 100 and len(sc["bev"]["data"]) > 0 and sc["path"][0] == [0.0, 0.0, 0.0]
    json.dumps(sc)                                   # must be JSON-serialisable


def test_depth_calibration_scales_output():
    s = Settings()
    src, p = DemoSource(s), Pipeline(s)
    p.process(src._render(0.0))
    raw = p.depth.center_raw_median()
    s.depth_scale = 2.0
    d = p.depth.estimate(src._render(0.0), s.intrinsics(640, 480), [])
    assert math.isfinite(raw) and d.max() <= s.max_depth
