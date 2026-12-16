"""Pipeline engine: camera -> detect -> depth -> geometry -> navigate -> render -> packet.

Kept free of any web framework so it can be tested stand-alone and reused by app.py.
"""
from __future__ import annotations

import base64
import threading
import time

import cv2
import numpy as np

from .camera_stream import CameraStream
from .config import Config
from .depth_estimator import DepthEstimator
from .detector import Detector
from .geometry_estimator import ObstacleTracker, estimate
from .navigator import Navigator
from .scene_3d import build_cloud, build_overlay

THREAT_BGR = {"green": (90, 200, 80), "amber": (40, 170, 245), "red": (60, 60, 235)}
ZONE_BGR = {"CLEAR": (90, 200, 80), "WARNING": (40, 170, 245), "BLOCKED": (60, 60, 235)}


class Engine:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config.load()
        self.camera = CameraStream(self.cfg)
        self.detector = Detector(self.cfg)
        self.depth = DepthEstimator(self.cfg)
        self.tracker = ObstacleTracker()
        self.nav = Navigator(self.cfg)
        self._packet: dict | None = None
        self._seq = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_count = -1
        self._fps, self._lat = 0.0, 0.0
        self._scene_every = 0
        self._sent_cloud = False
        self._last_obstacles = []
        self._last_frame_depth = None
        self._skip = 0
        self.log: list[str] = []

    # -- lifecycle -----------------------------------------------------
    def start(self):
        self.camera.start()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="engine")
        self._thread.start()

    def stop(self):
        self._stop.set()
        self.camera.stop()

    def set_source(self, source: str):
        self.tracker.reset()
        self._last_count = -1
        self._sent_cloud = False
        self.camera.set_source(source)

    # -- consumers -----------------------------------------------------
    @property
    def packet(self):
        return self._packet

    def wait_packet(self, last_seq: int, timeout: float = 2.0):
        with self._cond:
            if self._seq <= last_seq:
                self._cond.wait(timeout)
            return self._packet if self._seq > last_seq else None

    def info(self):
        return dict(detector=self.detector.info, depth=self.depth.info, source=self.cfg.source,
                    camera_mode=self.camera.mode, camera_error=self.camera.error)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _jpg_b64(img, q):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
        return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

    def calibrate(self, obstacle_id: int, true_distance_m: float) -> dict:
        """Single-value depth scale: Z_true = scale * Z_measured (shift reset to 0)."""
        for o in self._last_obstacles:
            if o.id == obstacle_id and o.z_m > 0.1 and true_distance_m > 0:
                raw = (o.z_m - self.cfg.depth_shift) / max(self.cfg.depth_scale, 1e-6)
                self.cfg.depth_scale = float(true_distance_m / max(raw, 1e-6))
                self.cfg.depth_shift = 0.0
                self.tracker.reset()
                return dict(ok=True, depth_scale=round(self.cfg.depth_scale, 4))
        return dict(ok=False, error="obstacle not found")

    # -- drawing ---------------------------------------------------------
    def _annotate(self, frame, obstacles, dec):
        c = self.cfg
        img = frame.copy()
        zb, half = self.nav.bounds()
        H = c.cam_height_m
        near, far = max(0.6, c.stop_dist_m * 0.8), c.warn_dist_m + 1.5
        overlay = img.copy()
        for name, (lo, hi) in zb.items():
            def P(x, z):
                return [int(c.cx + x * c.fx / z), int(c.cy + H * c.fy / z)]
            poly = np.array([P(lo, near), P(hi, near), P(hi, far), P(lo, far)], np.int32)
            cv2.fillConvexPoly(overlay, poly, ZONE_BGR[dec.zones[name]["status"]])
        cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
        for name, (lo, hi) in zb.items():
            st = dec.zones[name]
            tx = int(c.cx + ((lo + hi) / 2) * c.fx / near)
            label = f"{name.upper()} {st['status']}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            x0 = int(min(max(tx - tw / 2, 4), c.width - tw - 10)); y0 = c.height - 8
            cv2.rectangle(img, (x0 - 4, y0 - th - 5), (x0 + tw + 4, y0 + 4), (15, 15, 15), -1)
            cv2.putText(img, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ZONE_BGR[st["status"]], 1, cv2.LINE_AA)
        for o in obstacles:
            col = THREAT_BGR[o.threat]
            p1, p2 = (int(o.x1), int(o.y1)), (int(o.x2), int(o.y2))
            cv2.rectangle(img, p1, p2, col, 2)
            lines = [f"#{o.id} {o.cls} {o.conf:.2f}", f"Z {o.z_m:.1f}m  W {o.width_m:.2f} H {o.height_m:.2f}m"]
            y = max(p1[1] - 4, 30)
            for i, t in enumerate(reversed(lines)):
                (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                yy = y - i * (th + 6)
                cv2.rectangle(img, (p1[0], yy - th - 3), (p1[0] + tw + 6, yy + 3), (20, 20, 20), -1)
                cv2.putText(img, t, (p1[0] + 3, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        if dec.banner:
            cv2.rectangle(img, (0, 0), (c.width, 34), (40, 40, 200), -1)
            cv2.putText(img, "! " + dec.banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    def _telemetry(self, obstacles, dec, ok, note=""):
        return dict(
            fps=round(self._fps, 1), latency_ms=round(self._lat, 0), stream_ok=ok,
            action=dec.action if dec else "HOLD", reason=dec.reason if dec else note,
            steer=dec.steer_deg if dec else 0, speed=dec.speed_mps if dec else 0,
            risk=dec.risk if dec else "HIGH", banner=dec.banner if dec else note,
            zones=dec.zones if dec else {}, goal=[self.cfg.goal_x_m, self.cfg.goal_z_m],
            obstacles=[o.to_dict() for o in obstacles],
            models=dict(detector=self.detector.info, depth=self.depth.info),
            source=self.cfg.source, camera_error=self.camera.error)

    def _emit(self, pkt):
        with self._cond:
            self._seq += 1
            pkt["seq"] = self._seq
            self._packet = pkt
            self._cond.notify_all()

    # -- main loop -------------------------------------------------------
    def _loop(self):
        c = self.cfg
        last_emit = 0.0
        ema = None
        while not self._stop.is_set():
            frame, ts, count = self.camera.read()
            age = time.time() - ts if ts else 1e9
            stream_ok = frame is not None and age <= c.stale_timeout_s
            if not stream_ok:
                # fail-safe: HOLD with a banner, repeated at 2 Hz
                if time.time() - last_emit > 0.5:
                    dec = self.nav.decide([], stream_ok=False)
                    msg = self.camera.error or ("waiting for video stream..." if frame is None else "video stream stalled")
                    dec.banner = f"VIDEO STREAM LOST - HOLD / STOP ({msg})"
                    pkt = dict(telemetry=self._telemetry([], dec, False, dec.banner), frame=None, depth=None, scene=None)
                    self._emit(pkt)
                    last_emit = time.time()
                self._stop.wait(0.05)
                continue
            if count == self._last_count:
                self._stop.wait(0.005)
                continue
            self._last_count = count
            t0 = time.time()
            try:
                dets = self.detector.detect(frame)
                depth = self.depth.estimate(frame, dets)
                obs = estimate(dets, depth, c, self.depth.backend == "heuristic")
                obs = self.tracker.update(obs, c)
                dec = self.nav.decide(obs, stream_ok=True)
                self._last_obstacles = obs
                ann = self._annotate(frame, obs, dec)
                heat = self.depth.heatmap(depth)
                scene = build_overlay(obs, dec, c)            # boxes + path + goal: every frame (small)
                self._scene_every += 1
                if self._scene_every >= c.cloud_every_n or not self._sent_cloud:
                    self._scene_every = 0; self._sent_cloud = True
                    scene.update(build_cloud(frame, depth, c))   # point cloud: ~5 Hz (large)
                pkt = dict(telemetry=self._telemetry(obs, dec, True),
                           frame=self._jpg_b64(ann, c.jpeg_quality),
                           depth=self._jpg_b64(heat, c.jpeg_quality), scene=scene)
            except Exception as exc:  # inference failure -> fail-safe
                dec = self.nav.decide([], stream_ok=True, inference_ok=False)
                self.log.append(repr(exc))
                pkt = dict(telemetry=self._telemetry([], dec, True, f"inference error: {exc!r}"),
                           frame=self._jpg_b64(frame, c.jpeg_quality), depth=None, scene=None)
            dt = time.time() - t0
            self._lat = dt * 1000
            inst = 1.0 / max(dt, 1e-3)
            ema = inst if ema is None else 0.8 * ema + 0.2 * inst
            self._fps = min(ema, c.target_fps) if self.camera.mode == "demo" else ema
            pkt["telemetry"]["fps"], pkt["telemetry"]["latency_ms"] = round(self._fps, 1), round(self._lat)
            self._emit(pkt)
            last_emit = time.time()
