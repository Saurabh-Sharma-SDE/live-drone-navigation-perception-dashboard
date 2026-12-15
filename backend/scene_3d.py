"""3D point cloud, obstacle boxes, planned trajectory and bird's-eye occupancy (FR-05).

Coordinates sent to the browser are *camera frame*: X right, Y down, Z forward (metres).
The frontend converts to Three.js axes. Point clouds are packed as base64 int16 (cm) +
uint8 RGB to keep the WebSocket payload small.
"""
from __future__ import annotations

import base64
import math
from typing import List

import cv2
import numpy as np

from .config import Intrinsics, Settings
from .geometry_estimator import Obstacle
from .navigator import NavDecision


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def backproject(depth: np.ndarray, intr: Intrinsics, stride: int):
    """Back-project depth pixels to (N,3) camera-frame points. Returns points and pixel idx."""
    h, w = depth.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    x = (us - intr.cx) * z / intr.fx
    y = (vs - intr.cy) * z / intr.fy
    pts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    return pts.astype(np.float32), vs.reshape(-1), us.reshape(-1)


def plan_path(decision: NavDecision, s: Settings, length: float = 4.0, step: float = 0.25) -> List[List[float]]:
    """Short look-ahead trajectory (camera frame, y=0 plane) following the chosen action."""
    if decision.failsafe or decision.action == "HOLD":
        return [[0.0, 0.0, 0.0]]
    target_yaw = math.radians(decision.steer_deg)
    x = z = 0.0
    pts = [[0.0, 0.0, 0.0]]
    n = int(length / step)
    for i in range(1, n + 1):
        yaw = target_yaw * min(1.0, i / 4.0) if decision.action.startswith("STEER") else target_yaw
        x += math.sin(yaw) * step
        z += math.cos(yaw) * step
        pts.append([round(x, 3), 0.0 if decision.action != "CLIMB_OR_CLEAR" else -0.1 * i * step * 4, round(z, 3)])
    return pts


def build_scene(frame_bgr: np.ndarray, depth: np.ndarray, obstacles: List[Obstacle],
                decision: NavDecision, s: Settings, intr: Intrinsics) -> dict:
    pts, vs, us = backproject(depth, intr, s.cloud_stride)
    valid = np.isfinite(pts[:, 2]) & (pts[:, 2] > s.min_depth) & (pts[:, 2] < s.max_depth - 0.01)

    # ---- point cloud (sub-sampled, RGB from the camera image) -------------------
    sel = np.flatnonzero(valid)
    if sel.size > s.max_cloud_points:
        sel = sel[np.linspace(0, sel.size - 1, s.max_cloud_points).astype(int)]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)[vs[sel], us[sel]]
    cloud = {
        "n": int(sel.size),
        "pos_cm": _b64((pts[sel] * 100).clip(-32000, 32000).astype("<i2")),
        "rgb": _b64(rgb.astype(np.uint8)),
    }

    # ---- bird's-eye occupancy grid (obstacles only, floor and ceiling removed) -----
    height_above_floor = s.camera_height_m - pts[:, 1]
    keep = valid & (height_above_floor > 0.15) & (height_above_floor < s.bev_max_height_m)
    half, cell = s.bev_half_width_m, s.bev_cell_m
    nx, nz = int(2 * half / cell), int(s.max_depth / cell)
    ix = ((pts[keep, 0] + half) / cell).astype(int)
    iz = (pts[keep, 2] / cell).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
    grid = np.zeros((nz, nx), np.float32)
    np.add.at(grid, (iz[ok], ix[ok]), 1.0)
    bev = {"nx": nx, "nz": nz, "cell": cell, "half": half, "max_z": s.max_depth,
           "data": _b64(np.clip(grid * 40, 0, 255).astype(np.uint8))}

    # ---- obstacle boxes ------------------------------------------------------
    boxes = []
    for o in obstacles:
        d = max(min(o.width_m, 1.5), 0.2)                       # unknown thickness -> width guess
        boxes.append({
            "id": o.id, "label": o.label,
            "center": [round(o.x_m, 3), round(o.y_m, 3), round(o.distance_m + d / 2, 3)],
            "size": [round(o.width_m, 3), round(o.height_m, 3), round(d, 3)],
            "distance_m": round(o.distance_m, 2),
            "risk": "HIGH" if o.distance_m < s.safety_distance_m
            else "MED" if o.distance_m < s.warn_distance_m else "LOW",
        })

    return {
        "cloud": cloud,
        "bev": bev,
        "boxes": boxes,
        "path": plan_path(decision, s),
        "goal": [s.goal_x, 0.0, s.goal_z],
        "camera_height_m": s.camera_height_m,
        "max_depth": s.max_depth,
    }
