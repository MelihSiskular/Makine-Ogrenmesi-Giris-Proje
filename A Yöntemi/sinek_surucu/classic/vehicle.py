from dataclasses import dataclass
import math

import numpy as np

L = 5.0
LR = L / 2
WIDTH = 2.0
DELTA_MAX = math.pi / 4
A_MAX = 5.0
V_MAX = 40.0
SIM_DT = 1 / 15
POLICY_DT = 1 / 5
R_MIN = L / math.tan(DELTA_MAX)


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def slip_angle(delta: float) -> float:
    return math.atan(0.5 * math.tan(delta))


@dataclass
class State:
    x: float
    y: float
    yaw: float
    v: float = 0.0

    def v_r(self, delta: float) -> float:
        return self.v * math.cos(slip_angle(delta))

    @classmethod
    def from_center(cls, x_c: float, y_c: float, yaw: float, v: float = 0.0) -> "State":
        return cls(x_c - LR * math.cos(yaw), y_c - LR * math.sin(yaw), yaw, v)

    def center(self) -> tuple[float, float]:
        return (self.x + LR * math.cos(self.yaw), self.y + LR * math.sin(self.yaw))

    @classmethod
    def from_env_vehicle(cls, vehicle) -> "State":
        x_c, y_c = vehicle.position
        return cls.from_center(float(x_c), float(y_c), float(vehicle.heading), float(vehicle.speed))

    @classmethod
    def goal_from_env(cls, goal) -> "State":
        x_c, y_c = goal.position
        return cls.from_center(float(x_c), float(y_c), float(goal.heading), 0.0)

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw, self.v])


def step(s: State, accel: float, delta: float, dt: float = SIM_DT) -> State:
    accel = float(np.clip(accel, -A_MAX, A_MAX))
    delta = float(np.clip(delta, -DELTA_MAX, DELTA_MAX))
    if s.v > V_MAX:
        accel = min(accel, V_MAX - s.v)
    elif s.v < -V_MAX:
        accel = max(accel, -V_MAX - s.v)

    v_r = s.v_r(delta)
    return State(
        x=s.x + v_r * math.cos(s.yaw) * dt,
        y=s.y + v_r * math.sin(s.yaw) * dt,
        yaw=s.yaw + v_r * math.tan(delta) / L * dt,
        v=s.v + accel * dt,
    )


def step_policy(s: State, accel: float, delta: float) -> State:
    n = round(POLICY_DT / SIM_DT)
    for _ in range(n):
        s = step(s, accel, delta, SIM_DT)
    return s


def to_action(accel: float, delta: float) -> np.ndarray:
    return np.clip(np.array([accel / A_MAX, delta / DELTA_MAX], dtype=np.float32), -1.0, 1.0)


def from_action(action) -> tuple[float, float]:
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    return a[0] * A_MAX, a[1] * DELTA_MAX
