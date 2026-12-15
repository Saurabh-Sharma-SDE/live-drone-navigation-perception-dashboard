"""Metric depth + 2D heatmap (FR-03).

Backends
--------
transformers : Depth Anything V2 *metric indoor* (Hugging Face) - the real thing.
heuristic    : flat-floor ground-plane model (camera height + intrinsics) with obstacle boxes
               ranged from their ground-contact row. No model download, runs anywhere; used
               for the demo / tests and as a graceful fallback. It cannot see walls or
               overhanging objects.

Calibration (SRS "Calibrability"):  metric = depth_scale * raw + depth_shift
"""
from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np

from .config import Intrinsics, Settings

log = logging.getLogger("depth")


class DepthEstimator:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.backend = "heuristic (ground-plane)"
        self._model = None
        self._proc = None
        self._torch = None
        self._device = "cpu"
        self.last_raw: Optional[np.ndarray] = None
        want = settings.depth_backend
        if want in ("auto", "transformers"):
            try:
                self._load_transformers()
            except Exception as exc:  # noqa: BLE001
                if want == "transformers":
                    raise
                log.warning("depth model unavailable (%s) - using ground-plane heuristic", exc)

    # ------------------------------------------------------------------ models
    def _load_transformers(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._torch = torch
        self._device = self.s.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self._device.isdigit():
            self._device = f"cuda:{self._device}"
        self._proc = AutoImageProcessor.from_pretrained(self.s.depth_model)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.s.depth_model)
        self._model.to(self._device).eval()
        self.backend = f"{self.s.depth_model.split('/')[-1]} [{self._device}]"

    def _infer(self, frame_bgr: np.ndarray) -> np.ndarray:
        torch = self._torch
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self._proc(images=rgb, return_tensors="pt").to(self._device)
        with torch.no_grad():
            pred = self._model(**inputs).predicted_depth          # (1, h', w') metres
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
        )[0, 0]
        return pred.float().cpu().numpy()

    def _heuristic(self, h: int, w: int, intr: Intrinsics, dets: Optional[List]) -> np.ndarray:
        s = self.s
        dv = np.arange(h, dtype=np.float32)[:, None] - intr.cy
        z = np.where(dv > 2.0, intr.fy * s.camera_height_m / np.maximum(dv, 1e-3), s.max_depth * 2)
        raw = np.repeat(z, w, axis=1).astype(np.float32)
        for d in dets or []:
            x1, y1 = max(int(d.x1), 0), max(int(d.y1), 0)
            x2, y2 = min(int(d.x2), w), min(int(d.y2), h)
            dvb = d.y2 - intr.cy                                  # ground-contact row
            if dvb > 2.0 and x2 > x1 and y2 > y1:
                raw[y1:y2, x1:x2] = intr.fy * s.camera_height_m / dvb
        return raw

    # ------------------------------------------------------------------ public
    def estimate(self, frame: np.ndarray, intr: Intrinsics, detections: Optional[List] = None) -> np.ndarray:
        """Return calibrated metric depth, float32 (H, W) in metres."""
        h, w = frame.shape[:2]
        raw = self._infer(frame) if self._model is not None else self._heuristic(h, w, intr, detections)
        self.last_raw = raw
        s = self.s
        depth = raw * s.depth_scale + s.depth_shift
        return np.clip(depth, s.min_depth, s.max_depth).astype(np.float32)

    def heatmap(self, depth: np.ndarray) -> np.ndarray:
        """Colour-mapped 2D depth heatmap: near = warm (red), far = cool (blue)."""
        s = self.s
        near = 1.0 - (depth - s.min_depth) / (s.max_depth - s.min_depth)
        img8 = (np.clip(near, 0, 1) * 255).astype(np.uint8)
        out = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
        h, w = out.shape[:2]
        bar = cv2.applyColorMap(np.linspace(255, 0, 120, dtype=np.uint8)[None, :], cv2.COLORMAP_TURBO)
        bar = cv2.resize(bar, (120, 8))
        out[h - 22:h - 14, w - 130:w - 10] = bar
        for txt, x in ((f"{s.min_depth:.1f}m", w - 130), (f"{s.max_depth:.0f}m", w - 34)):
            cv2.putText(out, txt, (x, h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def center_raw_median(self, frac: float = 0.2) -> Optional[float]:
        """Median *uncalibrated* depth of a small window at the image centre (for calibration)."""
        if self.last_raw is None:
            return None
        h, w = self.last_raw.shape
        dh, dw = int(h * frac / 2), int(w * frac / 2)
        win = self.last_raw[h // 2 - dh:h // 2 + dh, w // 2 - dw:w // 2 + dw]
        win = win[np.isfinite(win)]
        return float(np.median(win)) if win.size else None
