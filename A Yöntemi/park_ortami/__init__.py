"""PyBullet park ortamı. Kullanım:

    from park_ortami import make_env
    env = make_env()                      # ya da make_env(render_mode="human") ile 3B pencere
    obs, info = env.reset(seed=1000)

veya Gymnasium kaydıyla:  gym.make("ParkBullet-v0")
"""
import gymnasium as gym

from . import config
from .env import ParkingBulletEnv, parking_spots, wrap_angle

ENV_ID = "ParkBullet-v0"

if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point="park_ortami.env:ParkingBulletEnv")


def make_env(render_mode=None, **config_overrides) -> ParkingBulletEnv:
    """Ortak ortamı oluşturur. Değerlendirmede config_overrides KULLANILMAZ (bkz. KARSILASTIRMA_NOTLARI.md)."""
    return ParkingBulletEnv(config=config_overrides or None, render_mode=render_mode)


__all__ = ["ParkingBulletEnv", "make_env", "parking_spots", "wrap_angle", "config", "ENV_ID"]
