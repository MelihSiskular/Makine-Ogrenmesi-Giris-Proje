"""Arka aks referanslı kinematik bisiklet modeli (PyBullet park ortamı için).

Ortam (park_ortami) aracın GÖVDE MERKEZİNİ veriyor; planlama ve takip arka aks üzerinden
yapılıyor. Bu dosya ikisi arasındaki dönüşümleri ve planlamada kullanılan modeli içerir.
Tüm sabitler park_ortami/config.py'den gelir.
"""
from dataclasses import dataclass
import math

import numpy as np

from park_ortami import config as C

L = C.WHEELBASE           # aks açıklığı
LR = C.LR                 # gövde merkezi -> arka aks
WIDTH = C.CAR_WIDTH
LENGTH = C.CAR_LENGTH
DELTA_MAX = C.DELTA_MAX
A_MAX = C.A_MAX
V_MAX = C.V_MAX
POLICY_DT = C.POLICY_DT
MODEL_DT = POLICY_DT / 12  # modelin entegrasyon adımı (1/60 s)
R_MIN = C.R_MIN            # arka aksın en küçük dönüş yarıçapı


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class State:
    """x, y: arka aks konumu; yaw: yön açısı; v: işaretli boylamsal hız (ileri +).
    Rijit gövdede boylamsal hız her noktada aynıdır, yani v arka aksın hızıdır."""
    x: float
    y: float
    yaw: float
    v: float = 0.0

    @classmethod
    def from_center(cls, x_c: float, y_c: float, yaw: float, v: float = 0.0) -> "State":
        return cls(x_c - LR * math.cos(yaw), y_c - LR * math.sin(yaw), yaw, v)

    def center(self) -> tuple[float, float]:
        return (self.x + LR * math.cos(self.yaw), self.y + LR * math.sin(self.yaw))

    # --- ortamdan okuma -----------------------------------------------------
    # Gözlemden okumak RL yöntemleriyle aynı bilgiyi kullanmak demek (bkz. KARSILASTIRMA_NOTLARI.md §4).
    @classmethod
    def from_obs(cls, obs: dict, scales=None) -> "State":
        """Gözlem sözlüğünden aracın arka aks durumu."""
        x_c, y_c, vx, vy, c, s = _unscale(obs["observation"], scales)
        yaw = math.atan2(s, c)
        v = vx * c + vy * s  # boylamsal hız
        return cls.from_center(x_c, y_c, yaw, v)

    @classmethod
    def goal_from_obs(cls, obs: dict, scales=None) -> "State":
        """Gözlem sözlüğünden hedefin arka aks durumu."""
        x_c, y_c, _, _, c, s = _unscale(obs["desired_goal"], scales)
        return cls.from_center(x_c, y_c, math.atan2(s, c), 0.0)

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw, self.v])


def _unscale(vec, scales=None):
    scales = np.asarray(scales if scales is not None else C.DEFAULT_CONFIG["scales"], dtype=float)
    return [float(v) for v in np.asarray(vec, dtype=float) * scales]


# --- model --------------------------------------------------------------------
def step(s: State, accel: float, delta: float, dt: float = MODEL_DT) -> State:
    accel = float(np.clip(accel, -A_MAX, A_MAX))
    delta = float(np.clip(delta, -DELTA_MAX, DELTA_MAX))
    v_next = float(np.clip(s.v + accel * dt, -V_MAX, V_MAX))
    return State(
        x=s.x + s.v * math.cos(s.yaw) * dt,
        y=s.y + s.v * math.sin(s.yaw) * dt,
        yaw=s.yaw + s.v * math.tan(delta) / L * dt,
        v=v_next,
    )


def step_policy(s: State, accel: float, delta: float) -> State:
    """Bir env.step() süresi (0.2 s) boyunca sabit komutla ilerletir."""
    for _ in range(round(POLICY_DT / MODEL_DT)):
        s = step(s, accel, delta, MODEL_DT)
    return s


def to_action(accel: float, delta: float) -> np.ndarray:
    return np.clip(np.array([accel / A_MAX, delta / DELTA_MAX], dtype=np.float32), -1.0, 1.0)


def from_action(action) -> tuple[float, float]:
    a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
    return a[0] * A_MAX, a[1] * DELTA_MAX
