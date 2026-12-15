"""Object detection (FR-02).

* ``yolo``  - Ultralytics YOLO (default weights ``yolov8n.pt`` or your fine-tuned ``models/best.pt``)
* ``blob``  - dependency-free colour-blob detector. It only exists so the demo source and the
              test-suite run without a GPU / model download; use YOLO for real scenes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from .config import Settings

log = logging.getLogger("detector")


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    conf: float


class BlobDetector:
    name = "blob (fallback)"

    def __init__(self, settings: Settings) -> None:
        self.s = settings

    def detect(self, frame: np.ndarray) -> List[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = ((hsv[..., 1] > 110) & (hsv[..., 2] > 70)).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: List[Detection] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < 400:
                continue
            out.append(Detection(x, y, x + w, y + h, "object", 0.6))
        return out


class YoloDetector:
    def __init__(self, settings: Settings) -> None:
        from ultralytics import YOLO  # imported lazily: heavy dependency

        self.s = settings
        self.model = YOLO(settings.model_path)
        self.name = f"YOLO ({settings.model_path})"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        res = self.model(
            frame,
            imgsz=self.s.imgsz,
            conf=self.s.conf_threshold,   # read every call -> live-adjustable
            iou=self.s.iou_threshold,
            device=self.s.device or None,
            verbose=False,
        )[0]
        names = res.names
        out: List[Detection] = []
        for b in res.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append(Detection(x1, y1, x2, y2, str(names[int(b.cls[0])]), float(b.conf[0])))
        return out


class Detector:
    """Facade that picks a backend and degrades gracefully."""

    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.impl = None
        want = settings.detector_backend
        if want in ("auto", "yolo"):
            try:
                self.impl = YoloDetector(settings)
            except Exception as exc:  # noqa: BLE001 - any import / weight error -> fallback
                if want == "yolo":
                    raise
                log.warning("YOLO unavailable (%s) - using blob fallback detector", exc)
        if self.impl is None:
            self.impl = BlobDetector(settings)

    @property
    def name(self) -> str:
        return self.impl.name

    def detect(self, frame: np.ndarray) -> List[Detection]:
        return self.impl.detect(frame)
