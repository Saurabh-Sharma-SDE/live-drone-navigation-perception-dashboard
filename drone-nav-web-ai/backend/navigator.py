"""FR-06 Navigation decision engine.

Frame: X right, Z forward (metres, camera at origin, floor y = 0).
The forward field is split into three zones:

    LEFT   : -(c + side) <= x < -c        c = vehicle_width/2 + lateral_margin
    CENTER : -c          <= x <=  c       (the vehicle's own swept corridor)
    RIGHT  :  c          <  x <=  c + side

Zone status:  CLEAR (> warn_dist) | WARNING (<= warn_dist) | BLOCKED (<= safety_dist)
Actions    :  FORWARD | STEER_LEFT | STEER_RIGHT | CLIMB_OR_CLEAR | HOLD
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import Config
from .geometry_estimator import Obstacle

ZONES = ("left", "center", "right")


@dataclass
class Decision:
    action: str = "HOLD"
    reason: str = ""
    steer_deg: float = 0.0           # +right / -left
    speed_mps: float = 0.0
    risk: str = "LOW"
    zones: dict = field(default_factory=dict)
    path: list = field(default_factory=list)   # [[x, z], ...] planned trajectory
    banner: str = ""                 # fail-safe warning text ("" = none)

    def to_dict(self):
        return dict(action=self.action, reason=self.reason, steer_deg=round(self.steer_deg, 1),
                    speed=round(self.speed_mps, 2), risk=self.risk, zones=self.zones,
                    path=[[round(x, 2), round(z, 2)] for x, z in self.path], banner=self.banner)


class Navigator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._last_action = "HOLD"

    # -- geometry helpers -------------------------------------------------
    def bounds(self):
        c = self.cfg
        half = c.vehicle_width_m / 2 + c.lateral_margin_m
        return {"left": (-(half + c.side_zone_width_m), -half), "center": (-half, half),
                "right": (half, half + c.side_zone_width_m)}, half

    @staticmethod
    def _overlaps(o: Obstacle, lo: float, hi: float) -> bool:
        return (o.x_m + o.width_m / 2) > lo and (o.x_m - o.width_m / 2) < hi

    # -- main -------------------------------------------------------------
    def decide(self, obstacles: list[Obstacle], stream_ok: bool, inference_ok: bool = True) -> Decision:
        c = self.cfg
        zb, half = self.bounds()
        d = Decision()

        # ---- zone evaluation ----
        for name in ZONES:
            lo, hi = zb[name]
            inside = [o for o in obstacles if self._overlaps(o, lo, hi) and o.z_m > 0.05]
            nearest = min(inside, key=lambda o: o.z_m) if inside else None
            dist = nearest.z_m if nearest else None
            if dist is None or dist > c.warn_dist_m:
                st = "CLEAR"
            elif dist > c.safety_dist_m:
                st = "WARNING"
            else:
                st = "BLOCKED"
            d.zones[name] = dict(status=st, dist=None if dist is None else round(dist, 2),
                                 obstacle=None if nearest is None else nearest.id,
                                 climbable=bool(nearest and nearest.height_m <= c.climb_max_height_m))

        # threat colours
        for o in obstacles:
            worst = "CLEAR"
            for name in ZONES:
                lo, hi = zb[name]
                if self._overlaps(o, lo, hi):
                    z = d.zones[name]
                    if z["obstacle"] == o.id:
                        worst = z["status"] if (worst == "CLEAR" or z["status"] == "BLOCKED") else worst
            o.threat = {"CLEAR": "green", "WARNING": "amber", "BLOCKED": "red"}[worst]

        zc, zl, zr = d.zones["center"], d.zones["left"], d.zones["right"]
        d.risk = {"CLEAR": "LOW", "WARNING": "MODERATE", "BLOCKED": "HIGH"}[zc["status"]]

        # ---- fail-safe (NFR Safety) ----
        if not stream_ok:
            d.action, d.reason, d.risk = "HOLD", "video stream lost", "HIGH"
            d.banner = "VIDEO STREAM LOST - HOLD / STOP"
            return self._finish(d, obstacles)
        if not inference_ok:
            d.action, d.reason, d.risk = "HOLD", "inference failure", "HIGH"
            d.banner = "INFERENCE FAILED - HOLD / STOP"
            return self._finish(d, obstacles)

        # emergency stop: anything inside the stop distance in the swept corridor
        if zc["dist"] is not None and zc["dist"] <= c.stop_dist_m:
            d.action, d.reason, d.risk = "HOLD", f"obstacle {zc['dist']:.1f} m ahead (<= stop distance)", "HIGH"
            d.banner = "OBSTACLE TOO CLOSE - HOLD / STOP"
            return self._finish(d, obstacles)

        if zc["status"] != "BLOCKED":
            d.action = "FORWARD"
            d.reason = "centre corridor clear" if zc["status"] == "CLEAR" else "centre corridor: caution"
            d.speed_mps = c.max_speed_mps * self._speed_factor(zc["dist"])
            d.steer_deg = self._goal_bias(obstacles, half)
            return self._finish(d, obstacles)

        # ---- centre is BLOCKED ----
        blockers = [o for o in obstacles if self._overlaps(o, *zb["center"]) and o.z_m <= c.safety_dist_m]
        all_low = bool(blockers) and all(o.height_m <= c.climb_max_height_m for o in blockers)
        if all_low:
            d.action, d.reason = "CLIMB_OR_CLEAR", f"low obstacle ({max(o.height_m for o in blockers):.2f} m) - climb over"
            d.speed_mps = c.max_speed_mps * 0.4
            return self._finish(d, obstacles)

        # choose a side: must not be BLOCKED; prefer the more open one, tie-break to the goal side
        def room(z):
            return 99.0 if z["dist"] is None else z["dist"]

        cand = [(n, room(d.zones[n])) for n in ("left", "right") if d.zones[n]["status"] != "BLOCKED"]
        if not cand:
            d.action, d.reason, d.risk = "HOLD", "all forward zones obstructed", "HIGH"
            d.banner = "ALL ZONES OBSTRUCTED - HOLD / STOP"
            return self._finish(d, obstacles)
        goal_side = "right" if c.goal_x_m > 0 else "left"
        cand.sort(key=lambda t: (-round(t[1], 1), 0 if t[0] == goal_side else 1))
        side = cand[0][0]
        d.action = "STEER_LEFT" if side == "left" else "STEER_RIGHT"
        d.steer_deg = self._steer_angle(blockers, side, half)
        d.speed_mps = c.max_speed_mps * 0.5
        d.reason = f"centre blocked at {zc['dist']:.1f} m - {side} zone {d.zones[side]['status'].lower()}"
        return self._finish(d, obstacles)

    # -- helpers --------------------------------------------------------
    def _speed_factor(self, dist):
        c = self.cfg
        if dist is None:
            return 1.0
        return float(min(1.0, max(0.25, (dist - c.stop_dist_m) / max(c.warn_dist_m - c.stop_dist_m, 0.1))))

    def _steer_angle(self, blockers, side, half):
        """Angle that puts the swept corridor just past the blocking obstacle edge."""
        sgn = -1.0 if side == "left" else 1.0
        if not blockers:
            return sgn * 20.0
        o = min(blockers, key=lambda b: b.z_m)
        edge = (o.x_m - o.width_m / 2) if side == "left" else (o.x_m + o.width_m / 2)
        tx = edge + sgn * half
        ang = math.degrees(math.atan2(tx, max(o.z_m, 0.3)))
        return float(max(min(abs(ang), 45.0), 12.0) * sgn)

    def _goal_bias(self, obstacles, half):
        c = self.cfg
        ang = math.degrees(math.atan2(c.goal_x_m, max(c.goal_z_m, 0.1)))
        return float(max(-15.0, min(15.0, ang)))

    def _finish(self, d: Decision, obstacles):
        if d.action == "STEER_LEFT":
            prefer = "L"
        elif d.action == "STEER_RIGHT":
            prefer = "R"
        else:   # default: pass on the more open side (goal side as tie-break)
            lr = d.zones.get("left", {}).get("dist"), d.zones.get("right", {}).get("dist")
            l, r = (99.0 if v is None else v for v in lr)
            prefer = "L" if l > r + 0.3 else "R" if r > l + 0.3 else ("R" if self.cfg.goal_x_m >= 0 else "L")
        d.path = self.plan_path(obstacles, prefer)
        self._last_action = d.action
        return d

    # -- trajectory toward the goal ------------------------------------------
    def plan_path(self, obstacles: list[Obstacle], prefer: str = "R"):
        """Straight line to the goal, deflected around inflated obstacle footprints."""
        c = self.cfg
        gx, gz = c.goal_x_m, max(c.goal_z_m, 1.0)
        inflate = c.vehicle_width_m / 2 + c.lateral_margin_m
        step = 0.25
        n = int(gz / step) + 1
        xs = []
        side_for = {}
        for i in range(n + 1):
            z = min(i * step, gz)
            x = gx * z / gz
            for o in sorted(obstacles, key=lambda o: o.z_m):
                if o.height_m <= c.climb_max_height_m:
                    continue
                depth_m = max(o.width_m, 0.4)
                if not (o.z_m - 0.5 <= z <= o.z_m + depth_m + 0.5):
                    continue
                lo, hi = o.x_m - o.width_m / 2 - inflate, o.x_m + o.width_m / 2 + inflate
                if lo <= x <= hi:
                    s = side_for.setdefault(o.id, prefer if abs(x - o.x_m) < 0.25 else ("R" if x > o.x_m else "L"))
                    x = hi if s == "R" else lo
            xs.append((x, z))
        # smooth (moving average) so the trajectory is flyable
        sm = []
        for i, (x, z) in enumerate(xs):
            a, b = max(0, i - 2), min(len(xs), i + 3)
            sm.append((sum(p[0] for p in xs[a:b]) / (b - a), z))
        sm[0] = (0.0, 0.0)
        return sm[::2] + ([sm[-1]] if len(sm) % 2 == 0 else [])
