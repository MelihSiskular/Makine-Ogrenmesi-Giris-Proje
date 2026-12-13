"""rs_planner.py testi: PyBullet park ortamından başlangıç/hedefi alır, Reeds-Shepp yolunu planlar,
uç nokta doğruluğunu kontrol eder ve yolu rs_yol_seed<N>.png olarak çizer.

Kullanım:  python test_rs_planner.py [seed ...]     (varsayılan: 0)
"""
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from park_ortami import config as C
from park_ortami import make_env, parking_spots
from sinek_surucu.classic import rs_planner as rs
from sinek_surucu.classic import vehicle as vh

WALL_X, WALL_Y = C.LOT_WIDTH / 2, C.LOT_HEIGHT / 2


def car_outline(s: vh.State):
    """Arka aks durumundan aracın dikdörtgen köşeleri (merkez = arka aks + LR)."""
    cx, cy = s.center()
    c, si = math.cos(s.yaw), math.sin(s.yaw)
    hl, hw = vh.LENGTH / 2, vh.WIDTH / 2
    pts = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw), (hl, hw)]
    return [cx + c * a - si * b for a, b in pts], [cy + si * a + c * b for a, b in pts]


def run(seed: int) -> bool:
    env = make_env()
    obs, _ = env.reset(seed=seed)
    start = vh.State.from_obs(obs)
    goal = vh.State.goal_from_obs(obs)
    env.close()

    paths = rs.plan_all(start, goal)
    best = paths[0]
    end_err = math.hypot(best.x[-1] - goal.x, best.y[-1] - goal.y)
    yaw_err = abs(vh.wrap_angle(best.yaw[-1] - goal.yaw))
    inside = (abs(best.x).max() < WALL_X - 1.0) and (abs(best.y).max() < WALL_Y - 1.0)

    print(f"[seed {seed}] başlangıç (arka aks)=({start.x:.2f}, {start.y:.2f}, {start.yaw:.3f})  "
          f"hedef=({goal.x:.2f}, {goal.y:.2f}, {goal.yaw:.3f})")
    print(f"  aday yol sayısı={len(paths)}, en kısa: tipler={best.ctypes} "
          f"parçalar={[round(l, 2) for l in best.lengths]} m")
    print(f"  uzunluk={best.L:.2f} m, vites değişimi={best.n_cusps}, nokta={len(best.x)}")
    print(f"  uç nokta hatası={end_err:.2e} m, yön hatası={yaw_err:.2e} rad, "
          f"arka aks duvarlardan >1 m içeride={inside}")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot([-WALL_X, WALL_X, WALL_X, -WALL_X, -WALL_X],
            [-WALL_Y, -WALL_Y, WALL_Y, WALL_Y, -WALL_Y], "k-", lw=2, label="duvarlar")
    for sx, sy, _ in parking_spots():  # park yerleri
        hw, hl = C.SPOT_WIDTH / 2, C.SPOT_LENGTH / 2
        ax.plot([sx - hw, sx - hw, sx + hw, sx + hw], [sy - hl, sy + hl, sy + hl, sy - hl], color="0.85", lw=0.8)
    for p in paths[1:6]:
        ax.plot(p.x, p.y, color="0.75", lw=1)
    for piece in best.split_by_direction():
        fwd = piece.directions[0] > 0
        ax.plot(piece.x, piece.y, "-" if fwd else "--", color="tab:blue" if fwd else "tab:red",
                lw=2, label="ileri" if fwd else "geri")
    for s, col in ((start, "tab:green"), (goal, "tab:orange")):
        ax.plot(*car_outline(s), color=col)
        ax.arrow(s.x, s.y, 2 * math.cos(s.yaw), 2 * math.sin(s.yaw), color=col, head_width=0.6)
    h, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    ax.legend(uniq.values(), uniq.keys(), loc="upper left")
    ax.set_title(f"seed={seed}  {''.join(best.ctypes)}  L={best.L:.1f} m  cusp={best.n_cusps}  "
                 f"(gri: diğer adaylar)")
    ax.set_aspect("equal")
    ax.grid(True)
    out = f"rs_yol_seed{seed}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  çizim: {out}")
    return end_err < 1e-6 and yaw_err < 1e-6


if __name__ == "__main__":
    seeds = [int(a) for a in sys.argv[1:]] or [0]
    ok = all([run(s) for s in seeds])
    print("\nSONUÇ:", "BAŞARILI" if ok else "HATA")
    sys.exit(0 if ok else 1)
