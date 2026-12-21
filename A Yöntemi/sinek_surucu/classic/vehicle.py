"""Araç modeli ve ortak ortamla (Ortak/ortam_v3) arayüz.

Ortam aracı merkez referanslı kinematik bisiklet modeliyle sürüyor; merkez kaymadan
baktığı yönde ilerlediği için RS yolu doğrudan merkez üzerinde planlanıyor.
"""
from dataclasses import dataclass
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # repo kökü
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Ortak.ortam_v3.scene import (CAR_L, CAR_W, LOT_HALF_X, LOT_HALF_Y,  # noqa: E402
                                  SLOT_D, SLOT_W, SLOTS)
from Ortak.ortam_v3.vehicle import BicycleModel, VehicleParams  # noqa: E402

P = VehicleParams()
L = P.wheelbase            # 2.6 m
LENGTH, WIDTH = CAR_L, CAR_W
DELTA_MAX = P.max_steer    # 0.6 rad (~34°)
A_MAX = P.max_acc          # 4 m/s²
DRAG = P.drag              # 0.5 1/s: ivme = gaz*A_MAX - DRAG*v
V_MAX, V_REV_MAX = P.v_max, P.v_rev_max
DT = P.dt                  # 0.1 s, bir env.step()
R_MIN = L / math.tan(DELTA_MAX)   # ~3.80 m


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class State:
    """x, y: araç merkezi; yaw: yön; v: işaretli boylamsal hız (ileri +)."""
    x: float
    y: float
    yaw: float
    v: float = 0.0

    @classmethod
    def from_env(cls, env) -> "State":
        """Aracın durumu (ortamdan)."""
        veh = env.unwrapped.veh
        return cls(veh.x, veh.y, veh.yaw, veh.v)

    @classmethod
    def measured(cls, env) -> "State":
        """A'nın algıladığı durum. S5'te (pos_noise_std > 0) konum ve yön gürültülü: ortamın
        info['est_pose'] için kullandığı tahminin aynısı. Gürültü yoksa from_env ile aynı. Hız gürültüsüz."""
        u = env.unwrapped
        x, y, yaw = u._est_pose() if hasattr(u, "_est_pose") else (u.veh.x, u.veh.y, u.veh.yaw)
        return cls(float(x), float(y), float(yaw), u.veh.v)

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw, self.v])


def goal_candidates(env) -> list[State]:
    """Hedef park yerinin iki pozu: burun içeride ve burun dışarıda (ortam ikisini de kabul ediyor)."""
    gx, gy, gyaw = (float(v) for v in SLOTS[env.unwrapped.goal_slot])
    return [State(gx, gy, wrap_angle(gyaw)), State(gx, gy, wrap_angle(gyaw + math.pi))]


def step(s: State, steer: float, throttle: float) -> State:
    """Bir env.step() (0.1 s) ilerletir; girdiler [-1, 1]."""
    m = BicycleModel(P)
    m.reset(s.x, s.y, s.yaw, s.v)
    m.step(float(steer), float(throttle))   # ortam da float'a çeviriyor
    return State(m.x, m.y, m.yaw, m.v)


def to_action(delta: float, accel: float, v: float) -> np.ndarray:
    """(direksiyon açısı [rad], istenen ivme [m/s²]) -> [direksiyon, gaz]; sürtünme telafi edilir."""
    steer = delta / DELTA_MAX
    throttle = (accel + DRAG * v) / A_MAX
    return np.clip(np.array([steer, throttle], dtype=np.float32), -1.0, 1.0)


def from_action(action, v: float) -> tuple[float, float]:
    """[direksiyon, gaz] -> (direksiyon açısı [rad], ivme [m/s²])."""
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    return a[0] * DELTA_MAX, a[1] * A_MAX - DRAG * v


def footprint(s: State, margin: float = 0.0) -> np.ndarray:
    """Aracın ayak izinin 4 köşesi, her yönde margin paylı."""
    hl, hw = LENGTH / 2 + margin, WIDTH / 2 + margin
    c, si = math.cos(s.yaw), math.sin(s.yaw)
    pts = np.array([(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)])
    return np.column_stack([s.x + c * pts[:, 0] - si * pts[:, 1], s.y + si * pts[:, 0] + c * pts[:, 1]])


def collision_checker(env, every: int = 2, margin: float = 0.15):
    """is_free(path): aracı yol üzerindeki pozlara (ve takip hatası için yanlara `margin` kaydırılmış
    hallerine) koyup ortamın çarpışma kontrolünü sorar, sonra gerçek pozu geri yükler."""
    scene = env.unwrapped.scene
    offsets = (0.0, margin, -margin) if margin > 0 else (0.0,)

    def is_free(path) -> bool:
        veh = env.unwrapped.veh
        try:
            for i in list(range(0, len(path.x), every)) + [len(path.x) - 1]:
                nx, ny = -math.sin(path.yaw[i]), math.cos(path.yaw[i])
                for o in offsets:
                    scene.set_ego_pose(path.x[i] + o * nx, path.y[i] + o * ny, path.yaw[i])
                    if scene.in_collision():
                        return False
            return True
        finally:
            scene.set_ego_pose(veh.x, veh.y, veh.yaw)
    return is_free


def aisle_waypoints() -> list[State]:
    """Koridorun ortasında (y = 0) ara pozlar, iki yöne de bakan. Doğrudan RS yolu bulunamazsa kullanılır."""
    xs = np.arange(LOT_HALF_X - 3.0, -LOT_HALF_X + 2.9, -1.5)
    return [State(float(x), 0.0, yaw) for x in xs for yaw in (math.pi, 0.0)]
