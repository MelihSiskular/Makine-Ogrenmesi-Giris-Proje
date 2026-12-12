import math

import gymnasium as gym
import highway_env
import numpy as np

from sinek_surucu.classic import vehicle as vh


def main():
    env = gym.make("parking-v0", render_mode="rgb_array")
    env.reset(seed=0)
    env.unwrapped.config["add_walls"] = False
    env.reset(seed=0)
    car = env.unwrapped.vehicle

    s0 = vh.State.from_env_vehicle(car)
    g = vh.State.goal_from_env(car.goal)
    print(f"Başlangıç (arka aks): x={s0.x:.2f} y={s0.y:.2f} yaw={s0.yaw:.3f}")
    print(f"Hedef     (arka aks): x={g.x:.2f} y={g.y:.2f} yaw={g.yaw:.3f}")
    cx, cy = s0.center()
    print(f"Geri dönüşüm kontrolü (merkez): ({cx:.3f}, {cy:.3f}) == {car.position}")

    plan = [(0.4, 0.8)] * 15 + [(0.0, 0.0)] * 10 + [(-0.6, -1.0)] * 20 + [(0.5, 0.3)] * 15

    s_model = s0
    max_err = 0.0
    for k, act in enumerate(plan, 1):
        env.step(np.array(act, dtype=np.float32))
        accel, delta = vh.from_action(act)
        s_model = vh.step_policy(s_model, accel, delta)

        s_env = vh.State.from_env_vehicle(env.unwrapped.vehicle)
        pos_err = math.hypot(s_model.x - s_env.x, s_model.y - s_env.y)
        yaw_err = abs(vh.wrap_angle(s_model.yaw - s_env.yaw))
        max_err = max(max_err, pos_err)
        if k % 10 == 0:
            print(f"adım {k:3d}: konum hatası={pos_err:.4f} m  yön hatası={math.degrees(yaw_err):.3f}°  "
                  f"v_model={s_model.v:.3f} v_env={s_env.v:.3f}")

    print(f"\nMaksimum konum hatası ({len(plan)} adım, {len(plan) * vh.POLICY_DT:.0f} s): {max_err:.4f} m")
    env.close()


if __name__ == "__main__":
    main()
