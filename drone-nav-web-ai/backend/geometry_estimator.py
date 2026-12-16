"""FR-04 Obstacle distance, width and height from bbox pixels + depth + intrinsics.

    X = (u - cx) * Z / fx        width_m  = w_px * Z / fx
                                 height_m = h_px * Z / fy
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Config
from .detector import Detection


@dataclass
class Obstacle:
    cls: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    z_m: float                  # forward distance
    id: int = 0
    x_m: float = 0.0            # lateral offset (+ right)
    dist_m: float = 0.0         # straight-line distance
    width_m: float = 0.0
    height_m: float = 0.0
    bearing_deg: float = 0.0
    truncated: bool = False     # bbox touches the bottom edge: distance is an upper bound
    threat: str = "green"

    @property
    def cx(self):
        return (self.x1 + self.x2) / 2

    @property
    def cy(self):
        return (self.y1 + self.y2) / 2

    def to_dict(self):
        return dict(id=self.id, cls=self.cls, conf=round(self.conf, 2),
                    bbox=[round(self.x1), round(self.y1), round(self.x2), round(self.y2)],
                    z=round(self.z_m, 2), x=round(self.x_m, 2), dist=round(self.dist_m, 2),
                    width=round(self.width_m, 2), height=round(self.height_m, 2),
                    bearing=round(float(self.bearing_deg), 1), truncated=bool(self.truncated), threat=self.threat)


def fill_metrics(o: Obstacle, cfg: Config) -> Obstacle:
    z = max(o.z_m, 0.05)
    o.x_m = (o.cx - cfg.cx) * z / cfg.fx
    o.width_m = (o.x2 - o.x1) * z / cfg.fx
    o.height_m = (o.y2 - o.y1) * z / cfg.fy
    o.dist_m = math.hypot(o.x_m, z)
    o.bearing_deg = math.degrees(math.atan2(o.x_m, z))
    return o


def estimate(dets: list[Detection], depth: np.ndarray, cfg: Config, heuristic_depth: bool) -> list[Obstacle]:
    h, w = depth.shape
    out = []
    for d in dets:
        x1, y1, x2, y2 = max(d.x1, 0), max(d.y1, 0), min(d.x2, w), min(d.y2, h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        bw, bh = x2 - x1, y2 - y1
        roi = depth[int(y1 + .25 * bh):int(y2 - .25 * bh) + 1, int(x1 + .25 * bw):int(x2 - .25 * bw) + 1]
        z = float(np.median(roi)) if roi.size else float(depth[int((y1 + y2) / 2), int((x1 + x2) / 2)])
        truncated = bool(y2 >= h - 3)
        if truncated and heuristic_depth:
            z *= cfg.truncation_factor  # floor contact is below the frame -> actually closer
        out.append(fill_metrics(Obstacle(d.cls_name, d.conf, x1, y1, x2, y2, z, truncated=truncated), cfg))
    return out


class ObstacleTracker:
    """Greedy centroid tracker: stable IDs + EMA smoothing of distance."""

    def __init__(self, max_miss: int = 5, match_px: float = 90.0, alpha: float = 0.5):
        self.tracks: dict[int, tuple[Obstacle, int]] = {}
        self.next_id = 1
        self.max_miss, self.match_px, self.alpha = max_miss, match_px, alpha

    def reset(self):
        self.tracks.clear()
        self.next_id = 1

    def update(self, obs: list[Obstacle], cfg: Config) -> list[Obstacle]:
        used, out = set(), []
        for o in sorted(obs, key=lambda o: o.z_m):
            best, bd = None, self.match_px
            for tid, (t, _) in self.tracks.items():
                if tid in used or t.cls != o.cls:
                    continue
                d = math.hypot(o.cx - t.cx, o.cy - t.cy)
                if d < bd:
                    best, bd = tid, d
            if best is None:
                best = self.next_id
                self.next_id += 1
            else:
                prev = self.tracks[best][0]
                o.z_m = self.alpha * o.z_m + (1 - self.alpha) * prev.z_m
                fill_metrics(o, cfg)
            o.id = best
            used.add(best)
            self.tracks[best] = (o, 0)
            out.append(o)
        for tid in list(self.tracks):
            if tid not in used:
                t, miss = self.tracks[tid]
                if miss + 1 > self.max_miss:
                    del self.tracks[tid]
                else:
                    self.tracks[tid] = (t, miss + 1)
        return sorted(out, key=lambda o: o.id)
