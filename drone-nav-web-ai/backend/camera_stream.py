"""FR-01 Camera ingestion: demo scene, phone-browser push, IP/RTSP/MJPEG/webcam/file."""
from __future__ import annotations

import math
import os
import threading
import time

import cv2
import numpy as np

from .config import Config

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# --------------------------------------------------------------------------
# Synthetic indoor corridor with obstacles of known size/position.
# Rendered with the *same* pinhole model the geometry module inverts, so the
# whole pipeline can be verified end-to-end without any hardware.
# --------------------------------------------------------------------------
class SyntheticScene:
    CEILING_M = 2.4
    HALF_WIDTH_M = 1.6
    END_WALL_M = 14.0

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._bg = None
        self._bg_key = None

    # obstacle definitions: (name, X, w, h, d, BGR colour, motion)
    @staticmethod
    def _hsv(h, s=230, v=235):
        return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])

    def truth(self, t: float):
        """Ground-truth obstacles at time t: dicts with x, z, w, h, d."""
        phase = t % 24.0
        box_z = max(1.3, 7.5 - 0.34 * phase)       # approaches, dwells, then resets
        tall = int(t // 24.0) % 2 == 0              # alternate: tall box (steer) / low box (climb)
        return [
            dict(name="box", x=0.0, z=box_z, w=0.6, h=0.9 if tall else 0.3, d=0.5, color=self._hsv(12)),
            dict(name="barrel", x=-1.0 + 0.15 * math.sin(t * 0.4), z=4.5, w=0.45, h=0.9, d=0.45, color=self._hsv(88)),
            dict(name="cabinet", x=1.05, z=6.0, w=0.6, h=1.7, d=0.5, color=self._hsv(140)),
            dict(name="crate", x=0.6, z=3.4, w=0.5, h=0.25, d=0.4, color=self._hsv(32)),
        ]

    def _background(self):
        c = self.cfg
        key = (c.width, c.height, round(c.fx, 3), c.cam_height_m)
        if key == self._bg_key:
            return self._bg
        w, h, H = c.width, c.height, c.cam_height_m
        a, b = np.meshgrid((np.arange(w) - c.cx) / c.fx, (np.arange(h) - c.cy) / c.fy)
        Hc = max(self.CEILING_M - H, 0.5)
        inf = 1e9
        with np.errstate(divide="ignore", invalid="ignore"):
            zf = np.where(b > 1e-6, H / b, inf)
            zc = np.where(b < -1e-6, Hc / -b, inf)
            zw = np.where(np.abs(a) > 1e-6, self.HALF_WIDTH_M / np.abs(a), inf)
        ze = np.full_like(zf, self.END_WALL_M)
        stack = np.stack([zf, zc, zw, ze])
        idx, z = stack.argmin(0), stack.min(0)
        X = a * z
        tile = ((np.floor(X / 0.6) + np.floor(z / 0.6)) % 2).astype(np.float32)
        floor = np.where(tile[..., None] > 0, (150, 153, 158), (112, 116, 122)).astype(np.float32)
        seam = ((z % 1.5) < 0.05)[..., None]
        wall = np.where(seam, (120, 120, 118), (160, 158, 152)).astype(np.float32)
        ceil = np.where((np.abs(X) < 0.25)[..., None], (235, 235, 230), (200, 200, 205)).astype(np.float32)
        endw = np.full((h, w, 3), (128, 128, 134), np.float32)
        img = np.where((idx == 0)[..., None], floor,
              np.where((idx == 1)[..., None], ceil,
              np.where((idx == 2)[..., None], wall, endw)))
        fog = (0.55 + 0.45 * np.exp(-z / 7.0))[..., None]
        self._bg = np.clip(img * fog, 0, 255).astype(np.uint8)
        self._bg_key = key
        return self._bg

    def render(self, t: float):
        return self.render_obstacles(self.truth(t))

    def render_obstacles(self, obstacles):
        """Render an arbitrary list of obstacle dicts (name, x, z, w, h, d, color)."""
        c = self.cfg
        img = self._background().copy()
        H = c.cam_height_m

        def P(x, y, z):
            return [int(round(c.cx + x * c.fx / z)), int(round(c.cy + (H - y) * c.fy / z))]

        obs = sorted(obstacles, key=lambda o: -o["z"])
        for o in obs:
            z0, z1 = o["z"], o["z"] + o["d"]
            if z0 < 0.4:
                continue
            xl, xr, h = o["x"] - o["w"] / 2, o["x"] + o["w"] / 2, o["h"]
            col = np.array(o["color"], np.float32)
            front = [P(xl, 0, z0), P(xr, 0, z0), P(xr, h, z0), P(xl, h, z0)]
            top = [P(xl, h, z0), P(xr, h, z0), P(xr, h, z1), P(xl, h, z1)]
            xs = xl if o["x"] > 0 else xr
            side = [P(xs, 0, z0), P(xs, h, z0), P(xs, h, z1), P(xs, 0, z1)]
            for poly, k in ((side, 0.65), (top, 1.12), (front, 1.0)):
                cv2.fillConvexPoly(img, np.array(poly, np.int32), tuple(float(v) for v in np.clip(col * k, 0, 255)))
                cv2.polylines(img, [np.array(poly, np.int32)], True, (25, 25, 25), 1, cv2.LINE_AA)
        noise = np.random.randint(-3, 4, img.shape, dtype=np.int16)
        return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8), obs


# --------------------------------------------------------------------------
class CameraStream:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mode = ""
        self.error = ""
        self._frame = None
        self._ts = 0.0
        self._count = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.scene = SyntheticScene(cfg)
        self.t0 = time.time()

    # -- control -----------------------------------------------------------
    def start(self):
        self.set_source(self.cfg.source)

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

    def set_source(self, source: str):
        self.stop()
        self._stop = threading.Event()
        source = str(source).strip() or "demo"
        self.cfg.source = source
        with self._lock:
            self._frame, self._ts = None, 0.0
        self.error = ""
        if source == "demo":
            self.mode, target = "demo", self._run_demo
        elif source == "browser":
            self.mode, target = "browser", None
        else:
            self.mode, target = "capture", self._run_capture
        if target:
            self._thread = threading.Thread(target=target, args=(self._stop,), daemon=True, name="camera")
            self._thread.start()

    # -- producers ---------------------------------------------------------
    def _publish(self, frame):
        frame = self._fit(frame)
        with self._lock:
            self._frame, self._ts = frame, time.time()
            self._count += 1

    def _fit(self, f):
        """Centre-crop to the configured aspect ratio, then resize."""
        c = self.cfg
        h, w = f.shape[:2]
        target = c.width / c.height
        if abs(w / h - target) > 0.02:
            if w / h > target:
                nw = int(h * target)
                x0 = (w - nw) // 2
                f = f[:, x0:x0 + nw]
            else:
                nh = int(w / target)
                y0 = (h - nh) // 2
                f = f[y0:y0 + nh]
        if f.shape[1] != c.width or f.shape[0] != c.height:
            f = cv2.resize(f, (c.width, c.height))
        return f

    def push_jpeg(self, data: bytes):
        """Called by /ws/ingest (phone browser page)."""
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            self._publish(img)

    def _run_demo(self, stop):
        period = 1.0 / max(self.cfg.target_fps, 1)
        while not stop.is_set():
            t = time.time() - self.t0
            frame, _ = self.scene.render(t)
            self._publish(frame)
            stop.wait(period)

    def _run_capture(self, stop):
        src = self.cfg.source
        is_file = os.path.isfile(src)
        if is_file and src.lower().endswith(IMG_EXT):
            img = cv2.imread(src)
            if img is None:
                self.error = f"cannot read image {src}"
                return
            while not stop.is_set():
                self._publish(img)
                stop.wait(0.1)
            return
        target = int(src) if src.isdigit() else src
        cap = cv2.VideoCapture(target)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        while not stop.is_set():
            ok, f = cap.read()
            if not ok:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.error = "stream dropped - reconnecting"
                cap.release()
                stop.wait(1.0)
                cap = cv2.VideoCapture(target)
                continue
            self.error = ""
            self._publish(f)
            if is_file:
                stop.wait(1.0 / fps)
        cap.release()

    # -- consumer ----------------------------------------------------------
    def read(self):
        """-> (frame copy | None, timestamp, frame counter)"""
        with self._lock:
            if self._frame is None:
                return None, 0.0, self._count
            return self._frame.copy(), self._ts, self._count
