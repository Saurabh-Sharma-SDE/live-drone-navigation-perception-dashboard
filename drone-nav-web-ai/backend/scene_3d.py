"""FR-05 Back-project depth + obstacles into 3D (X right, Y up, Z forward; floor y=0)."""
from __future__ import annotations

import base64

import numpy as np

from .config import Config
from .geometry_estimator import Obstacle
from .navigator import Decision


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def build_cloud(frame_bgr: np.ndarray, depth: np.ndarray, cfg: Config) -> dict:
    """Heavy part (sent ~5x/s): back-projected point cloud with colour + near/far heat value."""
    h, w = depth.shape
    s = max(int(cfg.cloud_stride), 2)
    sv = max(s // 2, 2)                          # denser vertically: floor rows are what show structure
    v, u = np.mgrid[sv // 2:h:sv, s // 2:w:s]
    z = depth[v, u]
    keep = z < cfg.max_depth_m - 0.02          # drop saturated / far "no-data" pixels
    u, v, z = u[keep], v[keep], z[keep]
    x = (u - cfg.cx) * z / cfg.fx
    y = cfg.cam_height_m - (v - cfg.cy) * z / cfg.fy
    pts = np.stack([x, y, z], 1).astype(np.float32)
    rgb = frame_bgr[v, u][:, ::-1].astype(np.uint8)
    near = np.clip(1.0 - z / cfg.max_depth_m, 0, 1).astype(np.float32)   # 3D heat value (near = hot)
    return dict(n=int(len(pts)), pos=_b64(pts), rgb=_b64(rgb), heat=_b64(near))


def build_overlay(obstacles: list[Obstacle], decision: Decision, cfg: Config) -> dict:
    """Light part (every frame): 3D obstacle boxes, planned trajectory, goal."""
    boxes = []
    for o in obstacles:
        d = float(min(max(o.width_m, 0.3), 1.2))
        boxes.append(dict(id=o.id, cls=o.cls, threat=o.threat,
                          c=[round(o.x_m, 3), round(o.height_m / 2, 3), round(o.z_m + d / 2, 3)],
                          s=[round(o.width_m, 3), round(o.height_m, 3), round(d, 3)]))
    return dict(boxes=boxes, path=[[round(px, 2), round(pz, 2)] for px, pz in decision.path],
                goal=[cfg.goal_x_m, cfg.goal_z_m], cam_h=cfg.cam_height_m, vw=cfg.vehicle_width_m,
                max_depth=cfg.max_depth_m)
