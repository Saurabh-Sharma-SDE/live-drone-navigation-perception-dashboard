"""Obstacle distance, width & height (FR-04).

Pinhole model:   X = (u - cx) * Z / fx      width  = (x2 - x1) * Z / fx
                 Y = (v - cy) * Z / fy      height = (y2 - y1) * Z / fy

Z is a robust depth taken from the box (low percentile of its central region, so the
object wins over the background that leaks into the box corners). A small IoU tracker
gives each obstacle a stable id and smooths its readouts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .config import Intrinsics
from .detector import Detection


@dataclass
class Obstacle:
    id: int
    label: str
    conf: float
    box: Tuple[int, int, int, int]
    distance_m: float
    width_m: float
    height_m: float
    x_m: float                 # lateral offset of box centre (+right)
    y_m: float                 # vertical offset of box centre (+down, camera frame)
    bearing_deg: float
    truncated: bool            # box touches the image border -> dimensions are lower bounds
    zones: List[str] = field(default_factory=list)   # filled in by the navigator


def _iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def box_depth(depth: np.ndarray, box, shrink: float = 0.2, pct: float = 25.0) -> float:
    h, w = depth.shape
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    xa, xb = int(max(x1 + dx, 0)), int(min(x2 - dx, w))
    ya, yb = int(max(y1 + dy, 0)), int(min(y2 - dy, h))
    if xb <= xa or yb <= ya:
        xa, xb, ya, yb = int(max(x1, 0)), int(min(x2, w)), int(max(y1, 0)), int(min(y2, h))
    roi = depth[ya:yb, xa:xb]
    roi = roi[np.isfinite(roi)]
    return float(np.percentile(roi, pct)) if roi.size else float("nan")


def measure(box, z: float, intr: Intrinsics) -> Tuple[float, float, float, float, float]:
    """Return (width, height, x_centre, y_centre, bearing_deg) in metres / degrees."""
    x1, y1, x2, y2 = box
    width = (x2 - x1) * z / intr.fx
    height = (y2 - y1) * z / intr.fy
    x_c = ((x1 + x2) / 2 - intr.cx) * z / intr.fx
    y_c = ((y1 + y2) / 2 - intr.cy) * z / intr.fy
    bearing = math.degrees(math.atan2(x_c, z))
    return width, height, x_c, y_c, bearing


class GeometryEstimator:
    def __init__(self, ema: float = 0.5, max_missed: int = 5) -> None:
        self.ema = ema
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: Dict[int, dict] = {}

    def update(self, dets: List[Detection], depth: np.ndarray, intr: Intrinsics) -> List[Obstacle]:
        h, w = depth.shape
        unmatched = set(self._tracks)
        results: List[Obstacle] = []
        for d in sorted(dets, key=lambda d: -d.conf):
            box = (max(d.x1, 0), max(d.y1, 0), min(d.x2, w), min(d.y2, h))
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            z = box_depth(depth, box)
            if not math.isfinite(z):
                continue
            wd, ht, xc, yc, brg = measure(box, z, intr)

            best, best_iou = None, 0.3
            for tid in unmatched:
                i = _iou(box, self._tracks[tid]["box"])
                if i > best_iou:
                    best, best_iou = tid, i
            if best is None:
                best = self._next_id
                self._next_id += 1
                self._tracks[best] = {"vals": np.array([z, wd, ht, xc, yc, brg]), "missed": 0}
            else:
                unmatched.discard(best)
                t = self._tracks[best]
                t["vals"] = self.ema * t["vals"] + (1 - self.ema) * np.array([z, wd, ht, xc, yc, brg])
            self._tracks[best]["box"] = box
            self._tracks[best]["missed"] = 0
            z, wd, ht, xc, yc, brg = (float(v) for v in self._tracks[best]["vals"])
            trunc = box[0] <= 1 or box[1] <= 1 or box[2] >= w - 1 or box[3] >= h - 1
            results.append(Obstacle(best, d.label, d.conf, tuple(int(v) for v in box),
                                    z, wd, ht, xc, yc, brg, trunc))
        for tid in list(unmatched):
            self._tracks[tid]["missed"] += 1
            if self._tracks[tid]["missed"] > self.max_missed:
                del self._tracks[tid]
        results.sort(key=lambda o: o.distance_m)
        return results
