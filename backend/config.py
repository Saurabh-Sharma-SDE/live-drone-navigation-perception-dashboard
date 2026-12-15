"""Central configuration: camera intrinsics, thresholds, model & stream settings.

Every value can be overridden with an environment variable (see ``load_settings``).
A subset of values can be edited live from the dashboard (``EDITABLE``).
"""
from __future__ import annotations

import json
import math
import os
from collections import namedtuple
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALIB_PATH = Path(os.getenv("CALIB_PATH") or ROOT / "models" / "depth_calibration.json")

Intrinsics = namedtuple("Intrinsics", "fx fy cx cy width height")


@dataclass
class Settings:
    # ---- stream -----------------------------------------------------------
    frame_width: int = 640            # frames are resized to this width (aspect kept)
    jpeg_quality: int = 70
    default_source: str = "demo"      # demo | phone | url
    stream_url: str = ""              # RTSP / HTTP MJPEG url when source == url
    stale_timeout_s: float = 1.0      # no frame for this long -> fail-safe HOLD

    # ---- camera model -----------------------------------------------------
    hfov_deg: float = 66.0            # horizontal field of view (typical phone main lens)
    fx: float = 0.0                   # >0 overrides hfov; given for `frame_width`
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    camera_height_m: float = 1.3      # lens height above floor (ground-plane fallback)

    # ---- detector ---------------------------------------------------------
    detector_backend: str = "auto"    # auto | yolo | blob
    model_path: str = "yolov8n.pt"    # or models/best.pt after training
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    imgsz: int = 640
    device: str = ""                  # "" = auto, "cpu", "0" ...

    # ---- depth ------------------------------------------------------------
    depth_backend: str = "auto"       # auto | transformers | heuristic
    depth_model: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    depth_scale: float = 1.0          # metric = scale * raw + shift
    depth_shift: float = 0.0
    min_depth: float = 0.2
    max_depth: float = 8.0

    # ---- navigation -------------------------------------------------------
    safety_distance_m: float = 1.0    # below this a zone is BLOCKED
    warn_distance_m: float = 2.0      # below this a zone is WARNING
    max_speed_mps: float = 1.0
    climb_max_height_m: float = 0.8   # obstacles lower than this can be cleared by climbing
    goal_x: float = 0.0               # goal lateral offset (m, +right)
    goal_z: float = 5.0               # goal forward distance (m)
    zone_edge_left: float = 0.33      # LEFT | CENTER boundary (fraction of width)
    zone_edge_right: float = 0.67     # CENTER | RIGHT boundary
    band_top: float = 0.30            # rows (fraction) used for depth clearance;
    band_bottom: float = 0.65         # keeps the floor in front of the camera out of it

    # ---- 3D scene ---------------------------------------------------------
    scene_every: int = 3              # send point cloud every N frames
    cloud_stride: int = 8             # pixel stride when back-projecting
    max_cloud_points: int = 4000
    bev_cell_m: float = 0.25
    bev_half_width_m: float = 5.0
    bev_max_height_m: float = 1.8     # ignore anything higher than this above floor (ceiling)

    def intrinsics(self, width: int, height: int) -> Intrinsics:
        if self.fx > 0:
            s = width / float(self.frame_width)
            fx = self.fx * s
            fy = (self.fy if self.fy > 0 else self.fx) * s
        else:
            fx = (width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)
            fy = fx
        cx = self.cx * width / self.frame_width if self.cx > 0 else width / 2.0
        cy = self.cy * width / self.frame_width if self.cy > 0 else height / 2.0
        return Intrinsics(fx, fy, cx, cy, width, height)

    def public_dict(self) -> dict:
        return asdict(self)


# name -> type, for values editable at runtime from the dashboard / REST API
EDITABLE = {
    "safety_distance_m": float,
    "warn_distance_m": float,
    "conf_threshold": float,
    "depth_scale": float,
    "depth_shift": float,
    "goal_x": float,
    "goal_z": float,
    "hfov_deg": float,
    "camera_height_m": float,
    "max_speed_mps": float,
    "climb_max_height_m": float,
}


def load_settings() -> Settings:
    s = Settings()
    for name, default in asdict(s).items():
        raw = os.getenv(name.upper())
        if raw is None:
            continue
        try:
            setattr(s, name, type(default)(raw))
        except ValueError:
            pass
    # persisted depth calibration (written by training/calibrate_depth.py or the API)
    if CALIB_PATH.exists():
        try:
            data = json.loads(CALIB_PATH.read_text())
            s.depth_scale = float(data.get("scale", s.depth_scale))
            s.depth_shift = float(data.get("shift", s.depth_shift))
            if data.get("fx"):
                s.fx = float(data["fx"])
                s.frame_width = int(data.get("frame_width", s.frame_width))
        except (OSError, ValueError):
            pass
    return s


def save_depth_calibration(scale: float, shift: float = 0.0, **extra) -> None:
    CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {"scale": scale, "shift": shift}
    if CALIB_PATH.exists():
        try:
            data = {**json.loads(CALIB_PATH.read_text()), **data}
        except (OSError, ValueError):
            pass
    data.update(extra)
    CALIB_PATH.write_text(json.dumps(data, indent=2))
