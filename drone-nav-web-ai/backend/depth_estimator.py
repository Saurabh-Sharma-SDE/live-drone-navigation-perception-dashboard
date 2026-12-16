"""FR-03 Metric depth + 2D heatmap.

Backends
  depth_anything : Depth-Anything-V2 *metric indoor* via HuggingFace transformers.
  heuristic      : ground-plane geometry (no GPU / no model download). Floor pixels
                   get Z = fy*H/(v-cy); a detected obstacle is assigned the depth of
                   its floor-contact row. Valid for a level camera at known height.
Calibration (NFR "Calibrability"):  Z = depth_scale * Z_raw + depth_shift
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import Config
from .detector import Detection


class DepthEstimator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.backend = "heuristic"
        self.info = "ground-plane heuristic"
        self.pipe = None
        self._cache = None
        self._n = 0
        self.error = ""
        self._ground = None
        self._ground_key = None
        if cfg.depth_backend in ("auto", "depth_anything"):
            try:
                from transformers import pipeline  # noqa: WPS433
                import torch

                dev = 0 if torch.cuda.is_available() else -1
                self.pipe = pipeline("depth-estimation", model=cfg.depth_model, device=dev)
                self.backend = "depth_anything"
                self.info = cfg.depth_model.split("/")[-1]
            except Exception as exc:
                print(f"[depth] neural depth unavailable ({exc!r}); using ground-plane heuristic")

    # ------------------------------------------------------------------
    def estimate(self, frame: np.ndarray, dets: list[Detection]) -> np.ndarray:
        """-> float32 HxW depth in metres (forward distance along the optical axis)."""
        c = self.cfg
        if self.backend == "depth_anything":
            try:
                raw = self._neural(frame)
            except Exception as exc:
                self.error = repr(exc)
                self.backend, self.info = "heuristic", "ground-plane heuristic (neural failed)"
                raw = self._heuristic(frame.shape, dets)
        else:
            raw = self._heuristic(frame.shape, dets)
        return np.clip(c.depth_scale * raw + c.depth_shift, 0.1, c.max_depth_m).astype(np.float32)

    def _neural(self, frame):
        h, w = frame.shape[:2]
        self._n += 1
        if self._cache is None or self._n % max(self.cfg.depth_every_n, 1) == 0 or self._cache.shape != (h, w):
            from PIL import Image

            out = self.pipe(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            d = out["predicted_depth"].squeeze().float().cpu().numpy()
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
            if "metric" not in self.cfg.depth_model.lower():
                # relative (inverse-depth-like) model: crude conversion, needs calibration
                d = 1.0 / np.maximum(d / max(float(d.max()), 1e-6), 0.05)
            self._cache = d.astype(np.float32)
        return self._cache

    def _ground_depth(self, h, w):
        c = self.cfg
        key = (h, w, round(c.fy, 3), round(c.cy, 3), c.cam_height_m, c.max_depth_m)
        if key != self._ground_key:
            v = np.arange(h, dtype=np.float32) - c.cy
            z = np.where(v > 1.0, c.fy * c.cam_height_m / np.maximum(v, 1.0), c.max_depth_m * 2)
            self._ground = np.repeat(np.clip(z, 0.1, c.max_depth_m * 2)[:, None], w, axis=1).astype(np.float32)
            self._ground_key = key
        return self._ground.copy()

    def _heuristic(self, shape, dets):
        c = self.cfg
        h, w = shape[:2]
        depth = self._ground_depth(h, w)
        for d in dets:
            y2 = int(min(max(d.y2, c.cy + 2), h - 1))
            z = c.fy * c.cam_height_m / max(y2 - c.cy, 1.0)
            x1, x2, y1 = int(max(d.x1, 0)), int(min(d.x2, w)), int(max(d.y1, 0))
            depth[y1:int(min(d.y2, h)), x1:x2] = z
        return depth

    # ------------------------------------------------------------------
    def heatmap(self, depth: np.ndarray) -> np.ndarray:
        """Colour-mapped depth: near = warm/high-priority, far = cool/low-priority."""
        zmax = self.cfg.max_depth_m
        v = 1.0 - np.clip((depth - 0.3) / (zmax - 0.3), 0, 1)
        return cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
