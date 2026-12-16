"""Central configuration: camera intrinsics, thresholds, model & stream settings.

Every field can be overridden with an environment variable NAV_<FIELD_NAME>
(e.g. NAV_SOURCE=http://192.168.1.5:8080/video) and most fields can be changed
live from the dashboard through POST /api/config.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, fields, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


@dataclass
class Config:
    # ---- camera / ingestion (FR-01) -------------------------------------
    # "demo"     -> built-in synthetic indoor corridor (no phone / GPU needed)
    # "browser"  -> phone browser page (/phone) pushes JPEG frames over WebSocket
    # "0","1"    -> local webcam index
    # "http://..", "rtsp://.." -> IP-camera app (IP Webcam, DroidCam, ...) / file path
    source: str = "demo"
    width: int = 640
    height: int = 480
    hfov_deg: float = 65.0          # horizontal field of view of the lens
    fx_px: float = 0.0              # >0 overrides focal length (from calibration)
    cam_height_m: float = 0.6       # camera height above floor (ground-plane depth)
    stale_timeout_s: float = 1.5    # no frame for this long -> fail-safe HOLD
    target_fps: int = 15

    # ---- detection (FR-02) ----------------------------------------------
    detector_backend: str = "auto"  # auto | yolo | contour
    yolo_weights: str = "yolov8n.pt"
    imgsz: int = 640
    conf_thres: float = 0.35

    # ---- depth (FR-03) ---------------------------------------------------
    depth_backend: str = "auto"     # auto | depth_anything | heuristic
    depth_model: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    depth_every_n: int = 2          # run the neural depth model every N frames
    depth_scale: float = 1.0        # linear calibration: Z = scale * Z_raw + shift
    depth_shift: float = 0.0
    max_depth_m: float = 8.0
    truncation_factor: float = 0.75  # heuristic depth: box cut by bottom edge -> nearer

    # ---- navigation (FR-06) ---------------------------------------------
    vehicle_width_m: float = 0.5
    lateral_margin_m: float = 0.2
    side_zone_width_m: float = 1.2
    safety_dist_m: float = 1.5      # BLOCKED at/below this forward distance
    warn_dist_m: float = 3.0        # WARNING at/below this forward distance
    stop_dist_m: float = 0.8        # always HOLD when something is this close ahead
    climb_max_height_m: float = 0.5  # lower obstacles can be cleared by climbing
    goal_x_m: float = 0.0           # goal, camera frame: X right, Z forward
    goal_z_m: float = 8.0
    max_speed_mps: float = 0.8

    # ---- web transport / 3D (FR-05, FR-07) --------------------------------
    jpeg_quality: int = 70
    cloud_stride: int = 6           # pixel stride when back-projecting depth
    cloud_every_n: int = 4          # send the 3D scene every N processed frames

    # derived intrinsics ---------------------------------------------------
    @property
    def fx(self) -> float:
        if self.fx_px > 0:
            return float(self.fx_px)
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    @property
    def fy(self) -> float:
        return self.fx  # square pixels

    @property
    def cx(self) -> float:
        return self.width / 2.0

    @property
    def cy(self) -> float:
        return self.height / 2.0

    # helpers ----------------------------------------------------------------
    def update(self, values: dict) -> dict:
        """Update known fields (casting to the current type). Returns what changed."""
        changed = {}
        for f in fields(self):
            if f.name not in values:
                continue
            cur = getattr(self, f.name)
            try:
                new = type(cur)(values[f.name])
            except (TypeError, ValueError):
                continue
            if new != cur:
                setattr(self, f.name, new)
                changed[f.name] = new
        return changed

    def public(self) -> dict:
        d = asdict(self)
        d.update(fx=round(self.fx, 2), fy=round(self.fy, 2), cx=self.cx, cy=self.cy)
        return d

    @classmethod
    def load(cls) -> "Config":
        cfg = cls()
        calib = MODELS_DIR / "calibration.json"  # written by training/calibrate_depth.py
        if calib.exists():
            try:
                cfg.update(json.loads(calib.read_text()))
            except Exception:
                pass
        env = {}
        for f in fields(cfg):
            v = os.environ.get("NAV_" + f.name.upper())
            if v is not None:
                env[f.name] = v
        cfg.update(env)
        return cfg
