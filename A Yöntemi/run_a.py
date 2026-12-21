"""A yöntemini (ClassicAgent) değerlendirir. Döngü ve özet metrikler Emircan'ın evaluate.py'si ile aynı.
Senaryo eşlemesi, test seed'leri, bölüm sayısı ve gürültü seviyeleri Ortak/ortak_ayarlar.yaml'dan okunur.

  python run_a.py --scenario S1                       # test: 100000'den 200 bölüm (yaml)
  python run_a.py --scenario S3 --noise-level 2       # S5: S3 üzerinde yaml'daki 3. gürültü seviyesi
  python run_a.py --scenario S2 --seed-start 100 --episodes 100 --tag ayar   # ayar kümesi
  python run_a.py --level 8 --tag demo                # yaml'da olmayan seviye (ör. dışarıdan geliş)

Çıktılar sonuclar/ altında:
  A_<senaryo>[_g<gürültü>]_<etiket>.csv   bölüm başına bir satır
  A_<senaryo>[_g<gürültü>]_<etiket>.json  özet (evaluate.py ile aynı adlar + A yöntemine özel ekler)
  A_<senaryo>[_g<gürültü>]_<etiket>.png   ilk birkaç bölümün kuşbakışı çizimi
  A_<senaryo>[_g<gürültü>]_<etiket>.mp4   --video ile: ilk bölümlerin PyBullet videosu (evaluate.py ile aynı biçim)
"""
import argparse
import csv
import json
import math
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import yaml

from sinek_surucu.classic import vehicle as vh
from sinek_surucu.classic.agent import ClassicAgent
from Ortak.ortam_v3 import ParkingEnv
from Ortak.ortam_v3 import rewards
from Ortak.ortam_v3.curriculum import LEVELS
from Ortak.ortam_v3.scene import GATE_HALF, ROAD_LEN

C_FWD, C_REV, C_GOAL = "#257de0", "#f47230", "#00b894"
C_TEXT, C_MUTED, C_PARKED = "#191919", "#666666", "#c8c8c8"

AYARLAR = vh.ROOT / "Ortak" / "ortak_ayarlar.yaml"

CSV_COLS = ["method", "scenario", "level", "seed", "success", "crashed", "truncated", "planned", "steps", "park_time_s",
            "path_length_m", "gear_changes", "n_maneuvers", "final_pos_err_m", "final_yaw_err_deg", "final_speed",
            "return", "plan_ms", "step_time_ms"]


def overlay(frame, top, bottom=""):
    """Video karesine üst/alt yazı bandı (evaluate.py ile aynı görünüm)."""
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 22], fill=(0, 0, 0))
    d.text((8, 5), top, fill=(255, 255, 255))
    if bottom:
        d.rectangle([0, img.height - 30, img.width, img.height], fill=(0, 0, 0))
        d.text((8, img.height - 22), bottom, fill=(255, 255, 0))
    return np.array(img)


def run_episode(env, agent, seed, scenario, record=False, frames=None, title=""):
    obs, _ = env.reset(seed=seed)
    ret, done, info, n, t_act = 0.0, False, {}, 0, 0.0
    s = vh.State.from_env(env)
    start, trace, length = s, [(s.x, s.y)], 0.0
    while not done:
        t0 = time.perf_counter()
        action, _ = agent.predict(obs, deterministic=True)
        t_act += time.perf_counter() - t0
        obs, r, te, tr, info = env.step(action)
        ret += r
        n += 1
        done = te or tr
        s2 = vh.State.from_env(env)
        length += math.hypot(s2.x - s.x, s2.y - s.y)
        s = s2
        trace.append((s.x, s.y))
        if frames is not None:
            frames.append(overlay(env.render(), f"{title}  t={info['steps']}  v={s.v:4.1f}  dist={info['dist_err']:4.1f}m"))
    if frames is not None:
        res = "BASARILI PARK" if info["is_success"] else "CARPISMA" if info["collision"] else "ZAMAN ASIMI"
        frames.extend([overlay(frames[-1], title, f"Sonuc: {res}")] * 10)
    t_act -= agent.plan_time_ms / 1000   # planlama ayrı yazılıyor
    row = {
        "method": "A", "scenario": scenario, "level": env.unwrapped.level, "seed": seed,
        "success": int(info["is_success"]), "crashed": int(info["collision"]), "truncated": int(info["timeout"]),
        "planned": int(agent.path is not None), "steps": info["steps"],
        "park_time_s": round(info["steps"] * vh.DT, 2), "path_length_m": round(length, 3),
        "gear_changes": agent.n_gear_changes, "n_maneuvers": info["n_maneuvers"], "final_pos_err_m": round(float(info["dist_err"]), 4),
        "final_yaw_err_deg": round(math.degrees(info["angle_err"]), 3), "final_speed": round(float(info["speed"]), 4),
        "return": round(ret, 3), "plan_ms": round(agent.plan_time_ms, 2),
        "step_time_ms": round(t_act * 1000 / max(n, 1), 4),
    }
    extra = None
    if record:
        extra = {"start": start, "end": s, "trace": np.array(trace), "path": agent.path,
                 "goal_slot": env.unwrapped.goal_slot, "occupied": set(env.unwrapped.occupied)}
    return row, extra


def summarize(rows, level, seed_start, meta):
    A = lambda k: np.array([r[k] for r in rows], dtype=float)
    succ = A("success").astype(bool)
    on_succ = lambda k: float(A(k)[succ].mean()) if succ.any() else None
    return {
        "method": "A (Reeds-Shepp + Stanley/PID)", **meta,
        "level": level, "level_name": LEVELS[level].name, "episodes": len(rows), "seed_start": seed_start,
        "success_rate": float(succ.mean()), "collision_rate": float(A("crashed").mean()),
        "timeout_rate": float(A("truncated").mean()),
        "mean_park_time_s": on_succ("park_time_s"),
        "mean_final_dist_m": float(A("final_pos_err_m").mean()),
        "mean_final_angle_deg": float(A("final_yaw_err_deg").mean()),
        "mean_return": float(A("return").mean()), "std_return": float(A("return").std()),
        # A yöntemine özel
        "no_path_rate": float(1 - A("planned").mean()),
        "mean_path_length_m": on_succ("path_length_m"),
        "mean_gear_changes": on_succ("gear_changes"),
        "mean_n_maneuvers": float(A("n_maneuvers").mean()),
        "mean_plan_ms": float(A("plan_ms").mean()),
        "mean_step_time_ms": float(A("step_time_ms").mean()),
    }


def car_patch(s, **kw):
    return Polygon(vh.footprint(s), closed=True, **kw)


def draw_episode(ax, row, ep):
    hx, hy = vh.LOT_HALF_X, vh.LOT_HALF_Y
    wall = dict(color=C_TEXT, lw=1.5)
    ax.plot([hx, hx, -hx, -hx, hx], [GATE_HALF, hy, hy, -hy, -hy], **wall)
    ax.plot([hx, hx], [-hy, -GATE_HALF], **wall)
    ax.plot([hx, hx + ROAD_LEN], [GATE_HALF, GATE_HALF], color=C_MUTED, lw=1)
    ax.plot([hx, hx + ROAD_LEN], [-GATE_HALF, -GATE_HALF], color=C_MUTED, lw=1)
    for i, (sx, sy, syaw) in enumerate(vh.SLOTS):
        goal = i == ep["goal_slot"]
        ax.add_patch(Rectangle((sx - vh.SLOT_W / 2, sy - vh.SLOT_D / 2), vh.SLOT_W, vh.SLOT_D,
                               fill=goal, facecolor=C_GOAL if goal else "none", alpha=0.25 if goal else 1,
                               edgecolor=C_GOAL if goal else "0.85", lw=1.2 if goal else 0.6))
        if i in ep["occupied"]:
            ax.add_patch(car_patch(vh.State(sx, sy, syaw), facecolor=C_PARKED, edgecolor="none"))
    if ep["path"] is not None:
        for piece in ep["path"].split_by_direction():
            ax.plot(piece.x, piece.y, "--", color=C_FWD if piece.directions[0] > 0 else C_REV, lw=2)
    tr = ep["trace"]
    ax.plot(tr[:, 0], tr[:, 1], "-", color=C_TEXT, lw=1)
    ax.add_patch(car_patch(ep["start"], facecolor="none", edgecolor=C_TEXT, lw=1.2, ls=":"))
    ax.add_patch(car_patch(ep["end"], facecolor="none", edgecolor=C_TEXT, lw=1.5))
    res = "başarı" if row["success"] else "çarpışma" if row["crashed"] else "yol yok" if not row["planned"] else "süre aşımı"
    ax.set_title(f"seed {row['seed']}: {res}, {row['park_time_s']:.1f} s, vites {row['gear_changes']}",
                 fontsize=9, color=C_TEXT)
    ax.set_xlim(-hx - 1, hx + (ROAD_LEN if row["level"] == 8 else 1))
    ax.set_ylim(-hy - 1, hy + 1)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7, colors=C_MUTED)
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot(rows, eps, out, level, title):
    k = len(eps)
    cols = min(k, 3)
    nr = math.ceil(k / cols)
    w = 5.5 if level != 8 else 7.5
    fig, axes = plt.subplots(nr, cols, figsize=(w * cols, 4.6 * nr), squeeze=False)
    for ax in axes.flat[k:]:
        ax.axis("off")
    for ax, (row, ep) in zip(axes.flat, zip(rows, eps)):
        draw_episode(ax, row, ep)
    handles = [plt.Line2D([], [], color=C_FWD, ls="--", lw=2, label="plan: ileri"),
               plt.Line2D([], [], color=C_REV, ls="--", lw=2, label="plan: geri"),
               plt.Line2D([], [], color=C_TEXT, lw=1, label="aracın izi"),
               Polygon([[0, 0]], facecolor="none", edgecolor=C_TEXT, ls=":", label="başlangıç"),
               Polygon([[0, 0]], facecolor="none", edgecolor=C_TEXT, label="bitiş"),
               Rectangle((0, 0), 1, 1, facecolor=C_GOAL, alpha=0.25, edgecolor=C_GOAL, label="hedef park yeri"),
               Rectangle((0, 0), 1, 1, facecolor=C_PARKED, label="park etmiş araç")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    fig.suptitle(title, color=C_TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97), h_pad=2.5)
    fig.savefig(out, dpi=110, facecolor="white")
    plt.close(fig)


def main():
    cfg = yaml.safe_load(AYARLAR.read_text(encoding="utf-8"))
    scen, test, noise = cfg["scenarios"], cfg["test"], cfg["noise_levels"]
    choices = [k for k, v in scen.items() if isinstance(v, int)]

    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--scenario", choices=choices, help="ortak_ayarlar.yaml'daki senaryo")
    g.add_argument("--level", type=int, help="seviye indeksi (yaml'da olmayanlar için)")
    ap.add_argument("--noise-level", type=int, default=0,
                    help=f"S5: yaml'daki gürültü seviyesi indeksi (0 = gürültüsüz, en fazla {len(noise['obs_noise_std']) - 1})")
    ap.add_argument("--reward", default="shaped")
    ap.add_argument("--episodes", type=int, default=test["episodes"])
    ap.add_argument("--seed-start", type=int, default=test["first_seed"])
    ap.add_argument("--plot", type=int, default=6, help="çizilecek bölüm sayısı (0: çizme)")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--video", action="store_true", help="ilk bölümlerin videosu (mp4, evaluate.py ile aynı biçim)")
    ap.add_argument("--video-episodes", type=int, default=3)
    ap.add_argument("--out-dir", default="sonuclar")
    args = ap.parse_args()

    level = scen[args.scenario] if args.scenario else args.level
    name = args.scenario or f"L{level}"
    obs_noise = float(noise["obs_noise_std"][args.noise_level])
    pos_noise = float(noise["pos_noise_std_m"][args.noise_level])
    if args.noise_level:
        name += f"_g{args.noise_level}"
        print(f"Not: A gözlemi kullanmıyor, obs_noise_std={obs_noise} A'yı etkilemez. "
              f"A'yı etkileyen konum belirsizliği: pos_noise_std={pos_noise} m.", file=sys.stderr)

    env = ParkingEnv(level=level, reward_variant=args.reward, obs_noise_std=obs_noise, pos_noise_std=pos_noise)
    agent = ClassicAgent(env)
    rows, eps = [], []
    for i in range(args.episodes):
        row, ep = run_episode(env, agent, args.seed_start + i, args.scenario or "", record=i < args.plot)
        rows.append(row)
        if ep:
            eps.append(ep)
    env.close()

    out = pathlib.Path(args.out_dir)
    out.mkdir(exist_ok=True)
    base = out / f"A_{name}_{args.tag}"
    with open(base.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)
    meta = {"scenario": args.scenario, "reward_version": rewards.REWARD_VERSION, "env_version": cfg["env_version"],
            "reward_variant": args.reward, "jerk_penalty": env.unwrapped.jerk_penalty,
            "noise_level": args.noise_level, "obs_noise_std": obs_noise, "pos_noise_std": pos_noise}
    if cfg["reward_version"] != rewards.REWARD_VERSION:
        print(f"UYARI: yaml ödül sürümü {cfg['reward_version']}, rewards.py {rewards.REWARD_VERSION}", file=sys.stderr)
    m = summarize(rows, level, args.seed_start, meta)
    base.with_suffix(".json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(m, indent=2, ensure_ascii=False))
    if eps:
        title = f"A yöntemi, {args.scenario + ', ' if args.scenario else ''}seviye {level} ({LEVELS[level].name})"
        if args.noise_level:
            title += f", gürültü {obs_noise} / {pos_noise} m"
        plot(rows, eps, base.with_suffix(".png"), level, title)
    print("->", base.with_suffix(".csv"), base.with_suffix(".json"), base.with_suffix(".png") if eps else "")

    if args.video:
        import imageio
        venv = ParkingEnv(level=level, reward_variant=args.reward, obs_noise_std=obs_noise, pos_noise_std=pos_noise,
                          render_mode="rgb_array")
        vagent = ClassicAgent(venv)
        frames = []
        for i in range(args.video_episodes):
            run_episode(venv, vagent, args.seed_start + i, args.scenario or "", frames=frames,
                        title=f"Yontem A - {name}  seed {args.seed_start + i}")
        venv.close()
        mp4 = base.with_suffix(".mp4")
        imageio.mimsave(mp4, frames, fps=10, macro_block_size=1)
        print("video ->", mp4)


if __name__ == "__main__":
    main()
