"""Frame sources (FR-01): phone browser upload, IP-camera / RTSP / MJPEG URL, and a
built-in synthetic demo scene so the whole stack can be tried without a camera.

Every source exposes ``read() -> (frame_bgr | None, timestamp, seq)``. ``seq`` increases
whenever a *new* frame is available, so the processing loop never re-processes a frame
and always works on the latest one (adaptive frame skipping).
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import Settings

log = logging.getLogger("camera")
ReadResult = Tuple[Optional[np.ndarray], float, int]


class FrameSource:
    name = "base"

    def read(self) -> ReadResult:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class PhoneSource(FrameSource):
    """Receives JPEG frames pushed by the phone's browser over a WebSocket."""

    name = "phone"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._ts = 0.0
        self._seq = 0
        self._decoded_seq = -1
        self._frame: Optional[np.ndarray] = None

    def push(self, jpeg: bytes) -> None:
        with self._lock:
            self._jpeg = jpeg
            self._ts = time.time()
            self._seq += 1

    def read(self) -> ReadResult:
        with self._lock:
            jpeg, ts, seq = self._jpeg, self._ts, self._seq
        if jpeg is None:
            return None, 0.0, -1
        if seq != self._decoded_seq:
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            self._decoded_seq = seq
            self._frame = frame
        return self._frame, ts, seq


class UrlSource(FrameSource):
    """Background thread reading RTSP / HTTP-MJPEG with automatic reconnect."""

    name = "url"

    def __init__(self, url: str) -> None:
        self.url = url
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ts = 0.0
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="url-source")
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.url)
            if not cap.isOpened():
                log.warning("cannot open %s, retrying in 2 s", self.url)
                cap.release()
                self._stop.wait(2.0)
                continue
            log.info("stream opened: %s", self.url)
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    log.warning("stream dropped, reconnecting")
                    break
                with self._lock:
                    self._frame, self._ts, self._seq = frame, time.time(), self._seq + 1
            cap.release()
            self._stop.wait(1.0)

    def read(self) -> ReadResult:
        with self._lock:
            return self._frame, self._ts, (self._seq if self._frame is not None else -1)

    def close(self) -> None:
        self._stop.set()


class DemoSource(FrameSource):
    """Physically consistent synthetic scene (floor + coloured boxes).

    Box size / position in the image follow the pinhole model for the configured camera,
    so distance and dimension readouts can be sanity-checked against known ground truth.
    """

    name = "demo"
    FPS = 15.0
    CAMERA_HEIGHT_M = 0.45   # low ground robot: keeps near boxes inside the frame (ground-plane depth)

    # (width_m, height_m, colour BGR)
    BOXES = [(0.5, 0.5, (40, 40, 230)), (0.8, 1.1, (230, 120, 20)), (0.4, 0.3, (30, 200, 30))]

    def __init__(self, settings: Settings, width: int = 640, height: int = 480) -> None:
        self.s = settings
        self.w, self.h = width, height
        self._t0 = time.time()
        self._last = 0.0
        self._frame: Optional[np.ndarray] = None
        self._seq = 0

    def truth(self, t: float):
        """Ground-truth (X, Z) of each box at time t (metres, camera frame)."""
        return [
            (0.8 * math.sin(t * 0.3), 3.8 + 2.8 * math.sin(t * 0.35)),  # approaches / retreats
            (-1.2, 3.2),                                                # static, left
            (1.1, 2.6 + 0.4 * math.sin(t * 0.8)),                       # right, wobbling
        ]

    def _render(self, t: float) -> np.ndarray:
        intr = self.s.intrinsics(self.w, self.h)
        img = np.full((self.h, self.w, 3), 150, np.uint8)
        horizon = int(intr.cy)
        img[:horizon] = (170, 165, 160)                       # wall
        img[horizon:] = (95, 100, 105)                        # floor
        for x in range(0, self.w, 64):                        # texture so it isn't flat
            cv2.line(img, (x, 0), (x, horizon), (160, 156, 152), 1)
        for (bw, bh, col), (X, Z) in sorted(zip(self.BOXES, self.truth(t)), key=lambda p: -p[1][1]):
            if Z < 0.4:
                continue
            u = intr.cx + intr.fx * X / Z
            half_w = intr.fx * bw / Z / 2
            v_bot = intr.cy + intr.fy * self.CAMERA_HEIGHT_M / Z
            v_top = v_bot - intr.fy * bh / Z
            p1, p2 = (int(u - half_w), int(v_top)), (int(u + half_w), int(v_bot))
            cv2.rectangle(img, p1, p2, col, -1)
            cv2.rectangle(img, p1, p2, (0, 0, 0), 1)
        cv2.putText(img, "DEMO SOURCE", (10, self.h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def read(self) -> ReadResult:
        now = time.time()
        if self._frame is None or now - self._last >= 1.0 / self.FPS:
            self._frame = self._render(now - self._t0)
            self._last = now
            self._seq += 1
        return self._frame, self._last, self._seq
