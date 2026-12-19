"""vehicle.py testi: model ile ortamın aynı aksiyonlarla aynı sonucu verdiği ve
to_action ile istenen ivmenin oluştuğu kontrol edilir.

Kullanım:  python test_vehicle.py
"""
import math

import numpy as np

from sinek_surucu.classic import vehicle as vh
from Ortak.ortam_v3 import ParkingEnv


def main() -> bool:
    env = ParkingEnv(level=3)
    rng = np.random.default_rng(0)
    max_pos = max_yaw = max_v = 0.0
    n = 0
    for seed in range(10):
        env.reset(seed=seed)
        s = vh.State.from_env(env)
        for _ in range(100):
            a = rng.uniform(-1, 1, 2).astype(np.float32)
            s = vh.step(s, a[0], a[1])
            _, _, term, trunc, _ = env.step(a)
            e = vh.State.from_env(env)
            max_pos = max(max_pos, math.hypot(s.x - e.x, s.y - e.y))
            max_yaw = max(max_yaw, abs(vh.wrap_angle(s.yaw - e.yaw)))
            max_v = max(max_v, abs(s.v - e.v))
            n += 1
            if term or trunc:
                break
    print(f"1) Model ile ortam ({n} adım, 10 bölüm): maks. konum farkı={max_pos:.2e} m, "
          f"yön farkı={max_yaw:.2e} rad, hız farkı={max_v:.2e} m/s")

    # to_action ile istenen ivme
    env.reset(seed=0)
    worst = 0.0
    for accel in (1.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0, 0.5):
        v0 = vh.State.from_env(env).v
        env.step(vh.to_action(0.2, accel, v0))
        v1 = vh.State.from_env(env).v
        worst = max(worst, abs((v1 - v0) / vh.DT - accel))
    print(f"2) to_action: istenen ile gerçekleşen ivme arasındaki en büyük fark={worst:.2e} m/s²")
    print(f"   Araç: L={vh.L} m, δ_max={math.degrees(vh.DELTA_MAX):.1f}°, R_min={vh.R_MIN:.2f} m, "
          f"hız +{vh.V_MAX}/-{vh.V_REV_MAX} m/s, dt={vh.DT} s")
    env.close()
    return max_pos < 1e-9 and max_yaw < 1e-9 and worst < 1e-6


if __name__ == "__main__":
    ok = main()
    print("\nSONUÇ:", "BAŞARILI" if ok else "HATA")
    raise SystemExit(0 if ok else 1)
