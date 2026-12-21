"""Diagnostic-only: evaluate deterministic PPO with throttle multipliers.

Run from C Konektom RL/: 
  python sweep_throttle_gain.py \
    --model output/ppo_runs/c_flywire_L0_100k/model.zip \
    --episodes 50 --seed-start 20000 --gains 1 2 4

Does not train/modify model or shared v3 environment. A gain of 1 must
reproduce the deterministic summary from diagnose_c4.py (up to float rounding).
This is an intervention on the action at INFERENCE time, not an RL result.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO
from Ortak.ortam_v3 import ParkingEnv
from ppo_policy import FlyActorCriticPolicy  # noqa: F401 checkpoint compatibility


def run_gain(model, *, level: int, episodes: int, seed_start: int, gain: float):
    env = ParkingEnv(level=level, reward_variant="shaped")
    rows = []
    try:
        for episode in range(episodes):
            seed = seed_start + episode
            obs, _ = env.reset(seed=seed)
            start_distance, _ = env._goal_errors()  # diagnostic only
            best_distance = float(start_distance)
            throttle_magnitudes = []
            steer_magnitudes = []
            ret = 0.0
            while True:
                raw, _ = model.predict(obs, deterministic=True)
                action = np.asarray(raw, dtype=np.float32).reshape(-1).copy()
                if action.shape != (2,):
                    raise ValueError(f"Expected 2 actions, got {action.shape}")
                action[1] = np.clip(action[1] * gain, -1.0, 1.0)
                action = np.clip(action, -1.0, 1.0)
                obs, reward, terminated, truncated, info = env.step(action)
                ret += float(reward)
                throttle_magnitudes.append(abs(float(action[1])))
                steer_magnitudes.append(abs(float(action[0])))
                best_distance = min(best_distance, float(info["dist_err"]))
                if terminated or truncated:
                    break
            rows.append({
                "gain": gain,
                "seed": seed,
                "success": int(info["is_success"]),
                "collision": int(info["collision"]),
                "timeout": int(info["timeout"]),
                "steps": int(info["steps"]),
                "start_dist_m": float(start_distance),
                "best_dist_m": best_distance,
                "final_dist_m": float(info["dist_err"]),
                "final_angle_deg": float(np.degrees(info["angle_err"])),
                "mean_abs_throttle": float(np.mean(throttle_magnitudes)),
                "mean_abs_steer": float(np.mean(steer_magnitudes)),
                "return": ret,
            })
    finally:
        env.close()
    def mean(k):
        return float(np.mean([row[k] for row in rows]))
    summary = {
        "gain": gain,
        "episodes": episodes,
        "success_rate": mean("success"),
        "collision_rate": mean("collision"),
        "timeout_rate": mean("timeout"),
        "mean_best_dist_m": mean("best_dist_m"),
        "mean_final_dist_m": mean("final_dist_m"),
        "mean_final_angle_deg": mean("final_angle_deg"),
        "mean_abs_throttle": mean("mean_abs_throttle"),
        "mean_steps": mean("steps"),
        "mean_return": mean("return"),
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=20000)
    parser.add_argument("--gains", nargs="+", type=float, default=[1., 2., 4.])
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "c4_gain_sweep")
    args = parser.parse_args()
    if args.episodes <= 0 or any(g <= 0 for g in args.gains):
        parser.error("episodes must be positive and all gains must be > 0")
    if 1.0 not in args.gains:
        parser.error("Please include gain 1.0 as a baseline sanity check")
    model = PPO.load(str(args.model), device="cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    records = []
    for gain in args.gains:
        s, r = run_gain(model, level=args.level, episodes=args.episodes,
                        seed_start=args.seed_start, gain=gain)
        summary.append(s)
        records.extend(r)
        print(f"gain={gain:g} success={s['success_rate']:.1%} "
              f"collision={s['collision_rate']:.1%} "
              f"timeout={s['timeout_rate']:.1%} "
              f"best={s['mean_best_dist_m']:.2f}m "
              f"end={s['mean_final_dist_m']:.2f}m "
              f"throttle={s['mean_abs_throttle']:.3f}")
    result = {
        "model": str(args.model), "level": args.level,
        "episodes_per_gain": args.episodes, "seed_start": args.seed_start,
        "deterministic": True,
        "diagnostic_only": "Inference-time throttle scaling; not a trained policy or final research result",
        "results": summary,
    }
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.out / "episodes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print("Saved", args.out / "summary.json", "and", args.out / "episodes.csv")


if __name__ == "__main__":
    main()
