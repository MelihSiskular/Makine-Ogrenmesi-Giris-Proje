"""Kaydedilmis bir modelin kusbakisi park cizimi (A yontemindeki PNG ile ayni gorunum). Egitim reposunun kokunden calistirin.
Ornek:
  python cizim_modeli.py --algo sac --model runs/k_sac_s0/best_model.zip --level 4 --episodes 6 --out cizim_sac_s0_S3.png
Test seed'leri 100000+ ; her kutu: seed, sonuc, sure, vites sayisi (manevra)."""
import argparse, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.env_util import make_vec_env

from env.parking_env import ParkingEnv
from env.scene import CAR_L, CAR_W, LOT_HALF_X, LOT_HALF_Y, SLOT_D, SLOT_W, SLOTS, GATE_HALF, ROAD_LEN

C_GOAL, C_TEXT, C_MUTED, C_PARKED = "#00b894", "#191919", "#666666", "#c8c8c8"


def foot(x, y, yaw):
    hl, hw = CAR_L / 2, CAR_W / 2
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.array([(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)])
    return np.column_stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1]])


def draw(ax, ep):
    hx, hy = LOT_HALF_X, LOT_HALF_Y
    ax.plot([hx, hx, -hx, -hx, hx], [GATE_HALF, hy, hy, -hy, -hy], color=C_TEXT, lw=1.5)
    ax.plot([hx, hx], [-hy, -GATE_HALF], color=C_TEXT, lw=1.5)
    for yy in (GATE_HALF, -GATE_HALF):
        ax.plot([hx, hx + ROAD_LEN], [yy, yy], color=C_MUTED, lw=1)
    for i, (sx, sy, syaw) in enumerate(SLOTS):
        g = i == ep["goal"]
        ax.add_patch(Rectangle((sx - SLOT_W / 2, sy - SLOT_D / 2), SLOT_W, SLOT_D, fill=g, facecolor=C_GOAL if g else "none",
                               alpha=0.25 if g else 1, edgecolor=C_GOAL if g else "0.85", lw=1.2 if g else 0.6))
        if i in ep["occ"]:
            ax.add_patch(Polygon(foot(sx, sy, syaw), closed=True, facecolor=C_PARKED, edgecolor="none"))
    tr = np.array(ep["trace"])
    ax.plot(tr[:, 0], tr[:, 1], "-", color="#257de0", lw=1.5)
    ax.add_patch(Polygon(foot(*ep["start"]), closed=True, facecolor="none", edgecolor=C_TEXT, lw=1.2, ls=":"))
    ax.add_patch(Polygon(foot(*ep["end"]), closed=True, facecolor="none", edgecolor=C_TEXT, lw=1.5))
    ax.set_title(f"seed {ep['seed']}: {ep['res']}, {ep['t']:.1f} s, vites {ep['man']}", fontsize=9, color=C_TEXT)
    ax.set_xlim(-hx - 1, hx + (ROAD_LEN if ep["level"] == 8 else 1)); ax.set_ylim(-hy - 1, hy + 1)
    ax.set_aspect("equal"); ax.tick_params(labelsize=7, colors=C_MUTED)
    for sp in ax.spines.values():
        sp.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["sac", "ppo"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--first-seed", type=int, default=100000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    goal = a.algo == "sac"
    if goal:
        m = SAC.load(a.model, env=make_vec_env(lambda: ParkingEnv(level=0, goal_env=True), n_envs=1), device="cpu")
    else:
        m = PPO.load(a.model, device="cpu")
    e = ParkingEnv(level=a.level, goal_env=goal)
    eps = []
    for i in range(a.episodes):
        sd = a.first_seed + i
        o, _ = e.reset(seed=sd); u = e.unwrapped
        st = (u.veh.x, u.veh.y, u.veh.yaw); trace = [st[:2]]; done = False
        while not done:
            act, _ = m.predict(o, deterministic=True)
            o, r, te, tr, inf = e.step(act); done = te or tr
            trace.append((u.veh.x, u.veh.y))
        res = "başarı" if inf["is_success"] else "çarpışma" if inf["collision"] else "süre aşımı"
        eps.append(dict(seed=sd, level=a.level, goal=u.goal_slot, occ=set(u.occupied), start=st, end=(u.veh.x, u.veh.y, u.veh.yaw),
                        trace=trace, res=res, t=inf["steps"] * 0.1, man=inf["n_maneuvers"]))
    k = len(eps); cols = min(k, 3); nr = math.ceil(k / cols)
    fig, axes = plt.subplots(nr, cols, figsize=((7.5 if a.level == 8 else 5.5) * cols, 4.6 * nr), squeeze=False)
    for ax in axes.flat[k:]:
        ax.axis("off")
    for ax, ep in zip(axes.flat, eps):
        draw(ax, ep)
    fig.suptitle(f"{a.algo.upper()}, seviye {a.level}", color=C_TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.5)
    fig.savefig(a.out, dpi=110, facecolor="white"); print("->", a.out)


if __name__ == "__main__":
    main()
