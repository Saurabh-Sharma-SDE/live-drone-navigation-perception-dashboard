"""FR-02 Object detection: Ultralytics YOLO, with a dependency-free fallback."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config, MODELS_DIR


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_name: str


class Detector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.backend = "contour"
        self.model = None
        self.info = "contour (fallback)"
        want = cfg.detector_backend
        if want in ("auto", "yolo"):
            try:
                from ultralytics import YOLO  # noqa: WPS433

                weights = cfg.yolo_weights
                for name in ("best.pt", "best.onnx"):  # prefer your fine-tuned model
                    if (MODELS_DIR / name).exists():
                        weights = str(MODELS_DIR / name)
                        break
                self.model = YOLO(weights)
                self.backend = "yolo"
                self.info = f"YOLO ({weights})"
            except Exception as exc:  # missing package / weights / no network
                print(f"[detector] YOLO unavailable ({exc!r}); using contour fallback")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.backend == "yolo":
            return self._yolo(frame)
        return self._contours(frame)

    # -- YOLO --------------------------------------------------------------
    def _yolo(self, frame):
        r = self.model.predict(frame, conf=self.cfg.conf_thres, imgsz=self.cfg.imgsz, verbose=False)[0]
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append(Detection(x1, y1, x2, y2, float(b.conf[0]), str(r.names[int(b.cls[0])])))
        return out

    # -- fallback: saturated, compact colour blobs (works on the demo scene;
    #    use YOLO for real-world footage) ----------------------------------
    def _contours(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat_mask = (hsv[..., 1] > 110) & (hsv[..., 2] > 50)
        hue = hsv[..., 0].astype(np.int32)
        k = np.ones((5, 5), np.uint8)
        out = []
        for lo in range(0, 180, 15):
            m = (sat_mask & (hue >= lo) & (hue < lo + 15)).astype(np.uint8) * 255
            if m.sum() < 255 * 120:
                continue
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
            n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area < 150 or w < 8 or h < 8:
                    continue
                conf = float(min(0.99, 0.5 + 0.5 * area / (w * h)))
                if conf >= self.cfg.conf_thres:
                    out.append(Detection(x, y, x + w, y + h, conf, "obstacle"))
        return out
