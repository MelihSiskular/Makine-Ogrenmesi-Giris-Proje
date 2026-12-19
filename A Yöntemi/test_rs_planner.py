"""rs_planner.py testi.

1. Sabit park yerine rastgele başlangıçlardan planlanan yollar -> rs_yollar.png (ileri mavi, geri kırmızı)
2. Seçilen seviyede uç nokta doğruluğu, vites değişimi ve yolların çarpışmasız olup olmadığı.

Kullanım:  python test_rs_planner.py [seviye] [seed sayısı]     (varsayılan: 3 100)
"""
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sinek_surucu.classic import rs_planner as rs
from sinek_surucu.classic import vehicle as vh
from Ortak.ortam_v3 import ParkingEnv
from Ortak.ortam_v3.curriculum import FIXED_SLOT

PLOT_SEEDS = range(100, 140)


def collision_checker(env, every: int = 3):
    """Aracı yol üzerindeki pozlara koyup ortamın çarpışma kontrolünü sorar; sonra pozu geri yükler."""
    scene = env.unwrapped.scene

    def is_free(path: rs.RSPath) -> bool:
        veh = env.unwrapped.veh
        try:
            for i in list(range(0, len(path.x), every)) + [len(path.x) - 1]:
                scene.set_ego_pose(path.x[i], path.y[i], path.yaw[i])
                if scene.in_collision():
                    return False
            return True
        finally:
            scene.set_ego_pose(veh.x, veh.y, veh.yaw)
    return is_free


def draw_lot(ax):
    hx, hy = vh.LOT_HALF_X, vh.LOT_HALF_Y
    ax.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy], "k-", lw=2)
    for sx, sy, _ in vh.SLOTS:
        hw, hd = vh.SLOT_W / 2, vh.SLOT_D / 2
        ax.plot([sx - hw, sx - hw, sx + hw, sx + hw, sx - hw],
                [sy - hd, sy + hd, sy + hd, sy - hd, sy - hd], color="0.8", lw=0.8)


def plot_fixed_slot(env):
    fig, ax = plt.subplots(figsize=(10, 7))
    draw_lot(ax)
    for seed in PLOT_SEEDS:
        env.reset(seed=seed, options={"slot": FIXED_SLOT})
        start = vh.State.from_env(env)
        best = rs.plan_best(start, vh.goal_candidates(env))
        assert best is not None, f"seed {seed}: yol bulunamadı"
        for piece in best.split_by_direction():
            fwd = piece.directions[0] > 0
            ax.plot(piece.x, piece.y, color="tab:blue" if fwd else "tab:red", lw=0.9, alpha=0.7)
        ax.plot(start.x, start.y, "o", color="tab:green", ms=3)
    gx, gy, _ = vh.SLOTS[FIXED_SLOT]
    ax.plot(gx, gy, "*", color="tab:orange", ms=14)
    ax.set_title(f"Sabit park yeri ({FIXED_SLOT}), {len(PLOT_SEEDS)} rastgele başlangıç  "
                 f"(mavi: ileri, kırmızı: geri, R={rs.TURN_RADIUS:.2f} m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.savefig("rs_yollar.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("Çizim: rs_yollar.png")


def stats(env, level: int, n: int) -> bool:
    env.unwrapped.set_level(level)
    is_free = collision_checker(env)
    end_ok = shortest_free = any_free = 0
    cusps, lengths = [], []
    for seed in range(100, 100 + n):
        env.reset(seed=seed)
        start, goals = vh.State.from_env(env), vh.goal_candidates(env)
        best = rs.plan_best(start, goals)
        assert best is not None, f"seed {seed}: yol bulunamadı"
        e = min(math.hypot(best.x[-1] - g.x, best.y[-1] - g.y) +
                abs(vh.wrap_angle(best.yaw[-1] - g.yaw)) for g in goals)
        end_ok += e < 1e-6
        cusps.append(best.n_cusps)
        lengths.append(best.L)
        shortest_free += is_free(best)
        any_free += rs.plan_best(start, goals, is_free=is_free) is not None
    print(f"\nSeviye {level}, {n} bölüm (seed 100–{99 + n}):")
    print(f"  uç nokta doğru: {end_ok}/{n}")
    print(f"  en kısa yol: ortalama uzunluk {np.mean(lengths):.1f} m, "
          f"ortalama vites değişimi {np.mean(cusps):.2f} (en fazla {max(cusps)})")
    print(f"  en kısa yol çarpışmasız: {shortest_free}/{n}")
    print(f"  çarpışmasız aday var:    {any_free}/{n}")
    return end_ok == n


if __name__ == "__main__":
    level = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    env = ParkingEnv(level=1)
    plot_fixed_slot(env)
    ok = stats(env, level, n)
    env.close()
    print("\nSONUÇ:", "BAŞARILI" if ok else "HATA")
    raise SystemExit(0 if ok else 1)
