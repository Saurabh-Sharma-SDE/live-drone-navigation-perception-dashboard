"""Glue: frame -> detect -> depth -> geometry -> navigate -> annotate -> payload."""
from __future__ import annotations

import base64
import time
from typing import Optional

import cv2
import numpy as np

from .config import Settings, save_depth_calibration
from .depth_estimator import DepthEstimator
from .detector import Detector
from .geometry_estimator import GeometryEstimator
from .navigator import NavDecision, Navigator
from .scene_3d import build_scene

STATUS_COLOR = {"CLEAR": (80, 200, 80), "WARNING": (0, 190, 255), "BLOCKED": (60, 60, 240), "UNKNOWN": (150, 150, 150)}


def _jpg_b64(img: np.ndarray, quality: int) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


class Pipeline:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.detector = Detector(settings)
        self.depth = DepthEstimator(settings)
        self.geometry = GeometryEstimator()
        self.navigator = Navigator(settings)
        self._n = 0
        self._last_done: Optional[float] = None
        self._fps = 0.0

    # ---------------------------------------------------------------- helpers
    def _resize(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w == self.s.frame_width:
            return frame
        return cv2.resize(frame, (self.s.frame_width, int(round(h * self.s.frame_width / w))))

    def _annotate(self, frame, obstacles, decision: NavDecision) -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]
        s = self.s
        for x in (int(w * s.zone_edge_left), int(w * s.zone_edge_right)):
            cv2.line(img, (x, 0), (x, h), (255, 255, 255), 1, cv2.LINE_AA)
        for o in obstacles:
            col = (60, 60, 240) if o.distance_m < s.safety_distance_m else \
                  (0, 190, 255) if o.distance_m < s.warn_distance_m else (80, 200, 80)
            x1, y1, x2, y2 = o.box
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            lines = [f"#{o.id:02d} {o.label} {o.conf:.2f}",
                     f"D {o.distance_m:.1f}m  W {o.width_m:.2f}  H {o.height_m:.2f}" + ("*" if o.truncated else "")]
            for i, t in enumerate(lines):
                ty = max(y1 - 6 - 14 * (len(lines) - 1 - i), 12)
                (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                cv2.rectangle(img, (x1, ty - th - 3), (x1 + tw + 4, ty + 3), (0, 0, 0), -1)
                cv2.putText(img, t, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        edges = [0, int(w * s.zone_edge_left), int(w * s.zone_edge_right), w]
        for i, z in enumerate(decision.zones):
            cx = (edges[i] + edges[i + 1]) // 2
            txt = f"{z.name[0]}: {z.status}" + (f" {z.clearance_m:.1f}m" if np.isfinite(z.clearance_m) else "")
            cv2.putText(img, txt, (cx - 55, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, STATUS_COLOR[z.status], 1, cv2.LINE_AA)
        return img

    # ---------------------------------------------------------------- main
    def process(self, frame_bgr: np.ndarray, ts: Optional[float] = None) -> dict:
        t0 = time.perf_counter()
        s = self.s
        frame = self._resize(frame_bgr)
        h, w = frame.shape[:2]
        intr = s.intrinsics(w, h)

        dets = self.detector.detect(frame)
        t1 = time.perf_counter()
        depth = self.depth.estimate(frame, intr, dets)
        t2 = time.perf_counter()
        obstacles = self.geometry.update(dets, depth, intr)
        decision = self.navigator.evaluate(depth, obstacles, intr)
        t3 = time.perf_counter()

        annotated = self._annotate(frame, obstacles, decision)
        heat = self.depth.heatmap(depth)
        self._n += 1
        scene = build_scene(frame, depth, obstacles, decision, s, intr) if self._n % max(s.scene_every, 1) == 0 else None
        t4 = time.perf_counter()

        now = time.perf_counter()
        if self._last_done is not None:
            inst = 1.0 / max(now - self._last_done, 1e-3)
            self._fps = inst if self._fps == 0 else 0.8 * self._fps + 0.2 * inst
        self._last_done = now

        return {
            "type": "frame",
            "status": "OK",
            "ts": ts or time.time(),
            "size": [w, h],
            "frame_jpeg": _jpg_b64(annotated, s.jpeg_quality),
            "depth_jpeg": _jpg_b64(heat, s.jpeg_quality),
            "obstacles": [{
                "id": o.id, "label": o.label, "conf": round(o.conf, 2),
                "distance_m": round(o.distance_m, 2), "width_m": round(o.width_m, 2),
                "height_m": round(o.height_m, 2), "x_m": round(o.x_m, 2),
                "bearing_deg": round(o.bearing_deg, 1), "zones": o.zones, "truncated": o.truncated,
            } for o in obstacles],
            "nav": self._nav_dict(decision),
            "scene": scene,
            "telemetry": {
                "fps": round(self._fps, 1),
                "latency_ms": round((t4 - t0) * 1000, 1),
                "stage_ms": {"detect": round((t1 - t0) * 1000, 1), "depth": round((t2 - t1) * 1000, 1),
                             "geometry+nav": round((t3 - t2) * 1000, 1), "render": round((t4 - t3) * 1000, 1)},
                "detector": self.detector.name,
                "depth_backend": self.depth.backend,
                "depth_scale": s.depth_scale,
                "safety_distance_m": s.safety_distance_m,
                "warn_distance_m": s.warn_distance_m,
            },
        }

    @staticmethod
    def _nav_dict(d: NavDecision) -> dict:
        return {
            "action": d.action, "steer_deg": round(d.steer_deg, 1), "speed_mps": round(d.speed_mps, 2),
            "risk": d.risk, "banner": d.banner, "message": d.message, "failsafe": d.failsafe,
            "zones": [{"name": z.name, "clearance_m": None if not np.isfinite(z.clearance_m) else round(z.clearance_m, 2),
                       "status": z.status, "cause": z.cause} for z in d.zones],
        }

    def failsafe_result(self, reason: str) -> dict:
        d = Navigator.failsafe(reason)
        return {"type": "frame", "status": "FAILSAFE", "reason": reason, "ts": time.time(),
                "obstacles": [], "nav": self._nav_dict(d), "scene": None,
                "telemetry": {"fps": 0.0, "latency_ms": 0.0, "detector": self.detector.name,
                              "depth_backend": self.depth.backend}}

    # ---------------------------------------------------------------- calibration
    def calibrate_scale(self, known_m: float) -> dict:
        """Place a flat object `known_m` metres in front of the lens, aim at it, call this."""
        raw = self.depth.center_raw_median()
        if raw is None or raw <= 0:
            raise ValueError("no frame processed yet")
        self.s.depth_scale, self.s.depth_shift = known_m / raw, 0.0
        save_depth_calibration(self.s.depth_scale, 0.0)
        return {"scale": self.s.depth_scale, "raw_median_m": raw, "known_m": known_m}
