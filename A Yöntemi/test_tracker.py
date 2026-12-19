"""tracker.py testi: RS yolu planlanır, Stanley + PID ile ortamda takip edilir.

Kullanım:  python test_tracker.py [seviye] [bölüm sayısı] [çizilecek bölüm sayısı]   (varsayılan: 3 50 4)
Çizim: takip_seviye<N>.png (planlanan yol ve aracın gerçek izi)
"""
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sinek_surucu.classic import rs_planner as rs
from sinek_surucu.classic import tracker as tr
from sinek_surucu.classic import vehicle as vh
from Ortak.ortam_v3 import ParkingEnv


def run_episode(env, seed, params=None):
    env.reset(seed=seed)
    start = vh.State.from_env(env)
    goals = vh.goal_candidates(env)
    path = None
    for margin in (0.15, 0.0):   # önce güvenlik paylı, yol yoksa paysız
        path = rs.plan_best(start, goals, is_free=vh.collision_checker(env, margin=margin))
        if path is not None:
            break
    if path is None:
        return {"seed": seed, "result": "yol yok"}, None, None
    trk = tr.SegmentTracker(path, params)
    trace, max_e = [(start.x, start.y)], 0.0
    while True:
        s = vh.State.from_env(env)
        delta, accel = trk.step(s)
        _, _, term, trunc, info = env.step(vh.to_action(delta, accel, s.v))
        s = vh.State.from_env(env)
        trace.append((s.x, s.y))
        max_e = max(max_e, abs(trk.last_e))
        if term or trunc or (trk.done() and abs(s.v) < 0.05):
            break
    result = ("başarı" if info["is_success"] else "çarpışma" if info["collision"]
              else "süre" if info["timeout"] else "hedefte değil")
    return ({"seed": seed, "result": result, "steps": info["steps"], "dist": info["dist_err"],
             "angle": math.degrees(info["angle_err"]), "speed": info["speed"],
             "gear": trk.n_gear_changes, "cusps": path.n_cusps, "max_e": max_e},
            path, np.array(trace))


def main(level, n, n_plot):
    env = ParkingEnv(level=level)
    rows, plots = [], []
    for seed in range(100, 100 + n):
        r, path, trace = run_episode(env, seed)
        rows.append(r)
        if len(plots) < n_plot and path is not None:
            plots.append((r, path, trace))
    env.close()

    res = [r["result"] for r in rows]
    ok = [r for r in rows if r["result"] == "başarı"]
    print(f"Seviye {level}, {n} bölüm (seed 100–{99 + n}):")
    for k in ("başarı", "çarpışma", "süre", "hedefte değil", "yol yok"):
        if res.count(k):
            print(f"  {k}: {res.count(k)}")
    if ok:
        print(f"  başarılılarda ortalama: süre {np.mean([r['steps'] for r in ok]) * vh.DT:.1f} s, "
              f"konum hatası {np.mean([r['dist'] for r in ok]):.2f} m, açı hatası {np.mean([r['angle'] for r in ok]):.1f}°, "
              f"vites değişimi {np.mean([r['gear'] for r in ok]):.2f}, maks. yanal hata {np.mean([r['max_e'] for r in ok]):.2f} m")
    for r in rows:
        if r["result"] != "başarı":
            extra = "" if r["result"] == "yol yok" else \
                f" konum={r['dist']:.2f} m açı={r['angle']:.1f}° hız={r['speed']:.2f} maks.e={r['max_e']:.2f}"
            print(f"  seed {r['seed']}: {r['result']}{extra}")

    if plots:
        fig, axes = plt.subplots(1, len(plots), figsize=(5 * len(plots), 4), squeeze=False)
        for ax, (r, path, trace) in zip(axes[0], plots):
            hx, hy = vh.LOT_HALF_X, vh.LOT_HALF_Y
            ax.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy], "k-", lw=1.5)
            for sx, sy, _ in vh.SLOTS:
                ax.add_patch(plt.Rectangle((sx - vh.SLOT_W / 2, sy - vh.SLOT_D / 2), vh.SLOT_W, vh.SLOT_D,
                                           fill=False, color="0.8", lw=0.6))
            for piece in path.split_by_direction():
                ax.plot(piece.x, piece.y, "--", color="tab:blue" if piece.directions[0] > 0 else "tab:red", lw=1.2)
            ax.plot(trace[:, 0], trace[:, 1], "k-", lw=1)
            ax.set_title(f"seed {r['seed']}: {r['result']}, vites {r['gear']}", fontsize=9)
            ax.set_aspect("equal")
        fig.suptitle("kesikli: plan (mavi ileri, kırmızı geri), siyah: aracın izi")
        out = f"takip_seviye{level}.png"
        fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"Çizim: {out}")
    return len(ok) / n


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 3, int(a[1]) if len(a) > 1 else 50, int(a[2]) if len(a) > 2 else 4)
