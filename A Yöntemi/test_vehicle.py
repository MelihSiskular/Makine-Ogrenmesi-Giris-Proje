"""vehicle.py testi: aynı aksiyon dizisini hem PyBullet ortamına hem kinematik modele verir,
arka aks konum/yön/hız farkını raporlar.

Kullanım:  python test_vehicle.py
"""
import math

import numpy as np

from park_ortami import make_env
from sinek_surucu.classic import vehicle as vh


def main():
    env = make_env(add_walls=False)  # sadece model testi için duvarlar kapalı
    obs, _ = env.reset(seed=0)

    s0 = vh.State.from_obs(obs)
    g = vh.State.goal_from_obs(obs)
    print(f"Başlangıç (arka aks): x={s0.x:.2f} y={s0.y:.2f} yaw={s0.yaw:.3f}")
    print(f"Hedef     (arka aks): x={g.x:.2f} y={g.y:.2f} yaw={g.yaw:.3f}")
    cx, cy = s0.center()
    print(f"Geri dönüşüm kontrolü (merkez): ({cx:.3f}, {cy:.3f}) == {env.car_pose()[:2]}")

    # Park hızlarında (en fazla 2 m/s): ileri + sola, durup geri + tam sağ, yeniden ileri.
    # Not: 4-5 m/s'de tam direksiyonla lastikler kaymaya başlıyor, model o bölgede geçerli değil.
    plan = ([(0.2, 0.0)] * 10 +              # 2 s: 0 -> 2 m/s, düz
            [(0.0, 0.8)] * 15 +              # 3 s: 2 m/s, sola
            [(-0.4, 0.0)] * 5 +              # 1 s: 2 -> 0 m/s
            [(-0.3, -1.0)] * 5 +             # 1 s: 0 -> -1.5 m/s, tam sağ
            [(0.0, -1.0)] * 15 +             # 3 s: -1.5 m/s, tam sağ
            [(0.3, 0.0)] * 5 +               # 1 s: -1.5 -> 0 m/s
            [(0.2, 0.3)] * 10 + [(0.0, 0.3)] * 5)  # yeniden ileri, hafif sol

    s_model = s0
    max_err = max_yaw = 0.0
    for k, act in enumerate(plan, 1):
        obs, *_ = env.step(np.array(act, dtype=np.float32))
        accel, delta = vh.from_action(act)
        s_model = vh.step_policy(s_model, accel, delta)

        s_env = vh.State.from_obs(obs)
        pos_err = math.hypot(s_model.x - s_env.x, s_model.y - s_env.y)
        yaw_err = abs(vh.wrap_angle(s_model.yaw - s_env.yaw))
        max_err, max_yaw = max(max_err, pos_err), max(max_yaw, yaw_err)
        if k % 10 == 0:
            print(f"adım {k:3d}: konum hatası={pos_err:.3f} m  yön hatası={math.degrees(yaw_err):.2f}°  "
                  f"v_model={s_model.v:.3f} v_env={s_env.v:.3f}")

    print(f"\nAçık çevrim ({len(plan)} adım, {len(plan) * vh.POLICY_DT:.0f} s): "
          f"maks. konum hatası={max_err:.3f} m, maks. yön hatası={math.degrees(max_yaw):.2f}°")

    # Tek adımlık tahmin hatası (takipçi her adımda gerçek durumu okuduğu için asıl önemli olan bu)
    obs, _ = env.reset(seed=0)
    one = []
    for act in plan:
        s = vh.State.from_obs(obs)
        pred = vh.step_policy(s, *vh.from_action(act))
        obs, *_ = env.step(np.array(act, dtype=np.float32))
        real = vh.State.from_obs(obs)
        one.append(math.hypot(pred.x - real.x, pred.y - real.y))
    print(f"Tek adım (0.2 s) tahmin hatası: ortalama={np.mean(one) * 100:.1f} cm, maks.={np.max(one) * 100:.1f} cm")
    env.close()


if __name__ == "__main__":
    main()
