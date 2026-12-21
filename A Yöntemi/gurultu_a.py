"""S5 gürültü dayanıklılığı (künye 6.3): A yöntemini S5 senaryolarında (yaml: S2, S3) yaml'daki her gürültü
seviyesinde çalıştırır, başarı oranını %95 güven aralığıyla çizer.

  python gurultu_a.py                                         # test seed'leri (yaml: 100000'den 200 bölüm)
  python gurultu_a.py --seed-start 100 --episodes 100 --tag ayar

Çıktılar sonuclar/ altında: her seviye için run_a.py ile aynı CSV/JSON (A_<senaryo>_g<k>_<etiket>),
özet tablo A_gurultu_<etiket>.csv ve grafik A_gurultu_<etiket>.png
"""
import argparse
import csv
import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from run_a import AYARLAR, CSV_COLS, run_episode, summarize
from sinek_surucu.classic.agent import ClassicAgent
from Ortak.ortam_v3 import ParkingEnv
from Ortak.ortam_v3 import rewards
from Ortak.ortam_v3.parking_env import POS_TOL

COLORS = ["#257de0", "#f47230"]          # senaryo sırasıyla
C_TEXT, C_MUTED, C_GRID = "#191919", "#666666", "#e6e6e6"


def wilson(k, n, z=1.96):
    """Başarı oranı için %95 Wilson güven aralığı."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def run_level(scenario, level, k, obs_noise, pos_noise, args, cfg, out):
    env = ParkingEnv(level=level, reward_variant=args.reward, obs_noise_std=obs_noise, pos_noise_std=pos_noise)
    agent = ClassicAgent(env)
    rows = [run_episode(env, agent, args.seed_start + i, scenario)[0] for i in range(args.episodes)]
    env.close()
    base = out / f"A_{scenario}_g{k}_{args.tag}"
    with open(base.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)
    meta = {"scenario": scenario, "reward_version": rewards.REWARD_VERSION, "env_version": cfg["env_version"],
            "reward_variant": args.reward, "jerk_penalty": env.jerk_penalty,
            "noise_level": k, "obs_noise_std": obs_noise, "pos_noise_std": pos_noise}
    m = summarize(rows, level, args.seed_start, meta)
    base.with_suffix(".json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return m, sum(r["success"] for r in rows)


def end_labels(ax, ends, span):
    """Çizgi sonlarına senaryo adı; birbirine yakın etiketler dikeyde ayrılır."""
    ends = sorted(ends)
    close = len(ends) == 2 and abs(ends[1][0] - ends[0][0]) < 0.06 * span
    for i, (y, sc, x) in enumerate(ends):
        dy = (-7 if i == 0 else 7) if close else 0
        ax.annotate(sc, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color=C_TEXT)


def plot(results, scenarios, cfg, noise, out_png, n):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = noise["pos_noise_std_m"]
    ends1, ends2 = [], []
    for j, sc in enumerate(scenarios):
        rs = [r for r in results if r["scenario"] == sc]
        x = [r["pos_noise_std"] for r in rs]
        p = [100 * r["success_rate"] for r in rs]
        lo = [100 * r["ci_low"] for r in rs]
        hi = [100 * r["ci_high"] for r in rs]
        e = [100 * r["mean_final_dist_m"] for r in rs]
        label = f"{sc} (seviye {cfg['scenarios'][sc]})"
        ax1.fill_between(x, lo, hi, color=COLORS[j], alpha=0.15, lw=0)
        ax1.plot(x, p, "-o", color=COLORS[j], lw=2, ms=6, label=label)
        ax2.plot(x, e, "-o", color=COLORS[j], lw=2, ms=6, label=label)
        ends1.append((p[-1], sc, x[-1]))
        ends2.append((e[-1], sc, x[-1]))
    for ax, ends, span in ((ax1, ends1, 100), (ax2, ends2, 100 * POS_TOL)):
        end_labels(ax, ends, span)
    ticks = [f"{p}\n({o})" for p, o in zip(xs, noise["obs_noise_std"])]
    for ax in (ax1, ax2):
        ax.set_xticks(xs, ticks)
        ax.set_xlabel("konum gürültüsü σ [m]\n(gözlem gürültüsü σ, A'yı etkilemez)", color=C_MUTED, fontsize=9)
        ax.grid(axis="y", color=C_GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=C_MUTED, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(C_MUTED)
        ax.set_xlim(xs[0] - 0.03, xs[-1] + 0.08)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("park başarı oranı [%]", color=C_TEXT)
    ax1.set_title("Başarı oranı (gölge: %95 güven aralığı)", fontsize=10, color=C_TEXT)
    ax2.axhline(100 * POS_TOL, color=C_MUTED, lw=1, ls="--")
    ax2.annotate(f"başarı toleransı {100 * POS_TOL:.0f} cm", (xs[0], 100 * POS_TOL), xytext=(0, 4),
                 textcoords="offset points", fontsize=8, color=C_MUTED)
    ax2.set_ylim(0, 100 * POS_TOL * 1.15)
    ax2.set_ylabel("bitişte konum hatası [cm]", color=C_TEXT)
    ax2.set_title("Ortalama bitiş konum hatası (tüm bölümler)", fontsize=10, color=C_TEXT)
    ax1.legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(f"A yöntemi, S5 gürültü dayanıklılığı ({n} bölüm / nokta)", color=C_TEXT)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120, facecolor="white")
    plt.close(fig)


def main():
    cfg = yaml.safe_load(AYARLAR.read_text(encoding="utf-8"))
    test, noise = cfg["test"], cfg["noise_levels"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=test["episodes"])
    ap.add_argument("--seed-start", type=int, default=test["first_seed"])
    ap.add_argument("--reward", default="shaped")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--out-dir", default="sonuclar")
    args = ap.parse_args()

    scenarios = cfg["scenarios"]["S5"]
    out = pathlib.Path(args.out_dir)
    out.mkdir(exist_ok=True)
    results = []
    for sc in scenarios:
        for k, (o, p) in enumerate(zip(noise["obs_noise_std"], noise["pos_noise_std_m"])):
            m, n_ok = run_level(sc, cfg["scenarios"][sc], k, float(o), float(p), args, cfg, out)
            m["ci_low"], m["ci_high"] = wilson(n_ok, args.episodes)
            results.append(m)
            print(f"{sc} g{k} (obs {o}, konum {p} m): başarı %{100 * m['success_rate']:.0f} "
                  f"[%{100 * m['ci_low']:.0f}–%{100 * m['ci_high']:.0f}], çarpışma %{100 * m['collision_rate']:.0f}, "
                  f"süre aşımı %{100 * m['timeout_rate']:.0f}, konum hatası {100 * m['mean_final_dist_m']:.1f} cm")

    cols = ["scenario", "level", "noise_level", "obs_noise_std", "pos_noise_std", "episodes", "success_rate",
            "ci_low", "ci_high", "collision_rate", "timeout_rate", "mean_park_time_s", "mean_final_dist_m",
            "mean_final_angle_deg", "mean_n_maneuvers", "mean_return"]
    summary = out / f"A_gurultu_{args.tag}.csv"
    with open(summary, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    png = out / f"A_gurultu_{args.tag}.png"
    plot(results, scenarios, cfg, noise, png, args.episodes)
    print("->", summary, png)


if __name__ == "__main__":
    main()
