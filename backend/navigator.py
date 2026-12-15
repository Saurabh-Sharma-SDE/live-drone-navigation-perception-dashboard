"""Zone-based navigation decision engine (FR-06).

The forward field is split into LEFT / CENTER / RIGHT columns. For each zone the
clearance is the nearer of
  * the 10th-percentile metric depth inside a horizontal band around the horizon
    (the band keeps the floor right in front of the camera from looking like a wall), and
  * the distance of any detected obstacle whose box overlaps the zone.

Zone status:  CLEAR (> warn)  |  WARNING (safety..warn)  |  BLOCKED (< safety)
Actions:      FORWARD, STEER_LEFT, STEER_RIGHT, CLIMB_OR_CLEAR, HOLD
Convention:   steer_deg < 0 = left, > 0 = right.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .config import Intrinsics, Settings
from .geometry_estimator import Obstacle

ZONES = ("LEFT", "CENTER", "RIGHT")


@dataclass
class ZoneStatus:
    name: str
    clearance_m: float
    status: str                 # CLEAR | WARNING | BLOCKED | UNKNOWN
    cause: str = "depth"        # "depth" or "obstacle #id"


@dataclass
class NavDecision:
    action: str
    steer_deg: float
    speed_mps: float
    risk: str                   # LOW | MODERATE | HIGH
    zones: List[ZoneStatus] = field(default_factory=list)
    banner: str = ""
    message: str = ""
    failsafe: bool = False


class Navigator:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self._prev_action = "FORWARD"

    # ------------------------------------------------------------------ helpers
    def _status(self, clearance: float) -> str:
        if clearance < self.s.safety_distance_m:
            return "BLOCKED"
        if clearance < self.s.warn_distance_m:
            return "WARNING"
        return "CLEAR"

    def _edges(self, w: int):
        return 0, int(w * self.s.zone_edge_left), int(w * self.s.zone_edge_right), w

    def assign_zones(self, obstacles: List[Obstacle], width: int) -> None:
        e = self._edges(width)
        for o in obstacles:
            o.zones = []
            ow = max(o.box[2] - o.box[0], 1)
            for i, name in enumerate(ZONES):
                overlap = min(o.box[2], e[i + 1]) - max(o.box[0], e[i])
                if overlap > 0.1 * min(ow, e[i + 1] - e[i]):
                    o.zones.append(name)

    @staticmethod
    def failsafe(reason: str) -> NavDecision:
        zones = [ZoneStatus(n, float("nan"), "UNKNOWN", "failsafe") for n in ZONES]
        return NavDecision("HOLD", 0.0, 0.0, "HIGH", zones,
                           banner=f"FAIL-SAFE: HOLD / STOP - {reason}", message=reason, failsafe=True)

    # ------------------------------------------------------------------ main
    def evaluate(self, depth: np.ndarray, obstacles: List[Obstacle], intr: Intrinsics) -> NavDecision:
        s = self.s
        h, w = depth.shape
        self.assign_zones(obstacles, w)
        edges = self._edges(w)
        r0, r1 = int(h * s.band_top), int(h * s.band_bottom)

        zones: List[ZoneStatus] = []
        for i, name in enumerate(ZONES):
            band = depth[r0:r1, edges[i]:edges[i + 1]]
            band = band[np.isfinite(band)]
            clearance = float(np.percentile(band, 10)) if band.size else s.max_depth
            cause = "depth"
            for o in obstacles:                       # obstacles are sorted nearest-first
                if name in o.zones and o.distance_m < clearance:
                    clearance, cause = o.distance_m, f"obstacle #{o.id:02d}"
            zones.append(ZoneStatus(name, clearance, self._status(clearance), cause))
        left, center, right = zones

        steer_mag = 25.0
        action, steer, speed = "FORWARD", 0.0, s.max_speed_mps
        msg = "Path clear"

        if center.status == "CLEAR":
            bearing = math.degrees(math.atan2(s.goal_x, max(s.goal_z, 0.1)))
            side = left if bearing < 0 else right
            steer = float(np.clip(bearing, -10, 10)) if side.status == "CLEAR" else 0.0
        elif center.status == "WARNING":
            speed = 0.5 * s.max_speed_mps
            msg = f"Obstacle ahead ({center.clearance_m:.1f} m) - slowing"
            better = max((left, right), key=lambda z: z.clearance_m)
            if better.status == "CLEAR" and better.clearance_m > center.clearance_m + 0.5:
                action = "STEER_LEFT" if better.name == "LEFT" else "STEER_RIGHT"
                steer = -steer_mag * 0.6 if better.name == "LEFT" else steer_mag * 0.6
                msg = f"Obstacle ahead ({center.clearance_m:.1f} m) - early steer {better.name.lower()}"
        else:  # CENTER BLOCKED
            open_sides = [z for z in (left, right) if z.status != "BLOCKED"]
            if open_sides:
                pick = max(open_sides, key=lambda z: z.clearance_m)
                prev_side = {"STEER_LEFT": "LEFT", "STEER_RIGHT": "RIGHT"}.get(self._prev_action)
                for z in open_sides:                  # hysteresis: do not flip-flop
                    if z.name == prev_side and z.clearance_m >= pick.clearance_m - 0.3:
                        pick = z
                action = "STEER_LEFT" if pick.name == "LEFT" else "STEER_RIGHT"
                steer = -steer_mag if pick.name == "LEFT" else steer_mag
                speed = 0.4 * s.max_speed_mps
                msg = f"Centre blocked by {center.cause} - steering {pick.name.lower()}"
            else:
                blockers = [o for o in obstacles
                            if o.distance_m < s.safety_distance_m and any(z in o.zones for z in ZONES)]
                if blockers and max(o.height_m for o in blockers) <= s.climb_max_height_m:
                    action, speed = "CLIMB_OR_CLEAR", 0.2 * s.max_speed_mps
                    msg = f"All zones blocked by low obstacle (<= {s.climb_max_height_m:.1f} m) - climb over"
                else:
                    action, speed = "HOLD", 0.0
                    msg = "All forward zones obstructed - holding position"

        risk = "HIGH" if (center.status == "BLOCKED" and action == "HOLD") or center.clearance_m < s.safety_distance_m \
            else "MODERATE" if center.status == "WARNING" or left.status == "BLOCKED" or right.status == "BLOCKED" \
            else "LOW"

        self._prev_action = action
        label = action.replace("_", " ")
        banner = f"NAV PATH: {label}" + (f" ({steer:+.0f}°)" if action.startswith("STEER") else "")
        return NavDecision(action, steer, speed, risk, zones, banner, msg)
