"""Kinematic bicycle model (pure NumPy/Python, no physics engine).

Simplification: the reference point is the car CENTER (not the rear axle).
Action: steer in [-1, 1], throttle in [-1, 1] (negative = brake, then reverse).
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class VehicleParams:
    length: float = 4.0
    width: float = 1.8
    wheelbase: float = 2.6
    max_steer: float = 0.6      # rad (~34 deg)
    max_acc: float = 4.0        # m/s^2
    drag: float = 0.5           # 1/s, velocity-proportional damping (coasts to stop)
    v_max: float = 5.0          # m/s forward
    v_rev_max: float = 2.0      # m/s reverse
    dt: float = 0.1             # s per env step


class BicycleModel:
    def __init__(self, params: VehicleParams | None = None):
        self.p = params or VehicleParams()
        self.x = self.y = self.yaw = self.v = 0.0

    def reset(self, x, y, yaw, v=0.0):
        self.x, self.y, self.yaw, self.v = float(x), float(y), float(yaw), float(v)

    def step(self, steer: float, throttle: float):
        p = self.p
        delta = max(-1.0, min(1.0, steer)) * p.max_steer
        acc = max(-1.0, min(1.0, throttle)) * p.max_acc - p.drag * self.v
        self.v = max(-p.v_rev_max, min(p.v_max, self.v + acc * p.dt))
        dyaw = self.v / p.wheelbase * math.tan(delta) * p.dt
        mid = self.yaw + 0.5 * dyaw                 # midpoint integration
        self.x += self.v * math.cos(mid) * p.dt
        self.y += self.v * math.sin(mid) * p.dt
        self.yaw = (self.yaw + dyaw + math.pi) % (2 * math.pi) - math.pi
