"""C7: Test how much parking success depends on the trained PPO action mean.

Runs the same checkpoint on identical environment start seeds with:
- trained_stochastic: original learned Gaussian policy (SB3 predict)
- zero_mean_gaussian: Gaussian with action mean zero and the CHECKPOINT's std
- trained_deterministic: learned Gaussian mean, no action sampling

The zero-mean baseline keeps a *learned* standard deviation; it is a diagnostic,
not an independent untrained RL control or evidence of graph superiority.

Place this file in 'C Konektom RL/' (next to evaluate_c_ppo.py).
Example:
  python c7_noise_baseline.py \
    --model output/ppo_runs/c_flywire_s44_100k/model.zip \
    --episodes 100 --seed-start 20000 \
    --out output/c7_noise/flywire_s44
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO
from Ortak.ortam_v3 import ParkingEnv
from ppo_policy import FlyActorCriticPolicy  # noqa: F401  checkpoint class import

MODES = ("trained_deterministic", "trained_stochastic", "zero_mean_gaussian")


def run_mode(model, mode: str, args, std: np.ndarray):
    # Seed both NumPy and PyTorch as needed. Every mode sees identical env seeds.
    model.set_random_seed(args.policy_seed)
    rng = np.random.default_rng(args.policy_seed)
    env = ParkingEnv(level=args.level, reward_variant="shaped")
    records = []
    try:
        for i in range(args.episodes):
            seed = args.seed_start + i
            observation, _ = env.reset(seed=seed)
            initial_dist, _ = env._goal_errors()  # Consistent with C4 diagnosis.
            min_dist = float(initial_dist)
            last_info = {}
            episode_return = 0.0
            throttle_sum = 0.0
            action_count = 0
            done = False
            while not done:
                if mode == "zero_mean_gaussian":
                    action = rng.normal(loc=0.0, scale=std, size=2).astype(np.float32)
                else:
                    action, _ = model.predict(
                        observation, deterministic=(mode == "trained_deterministic")
                    )
                    action = np.asarray(action, dtype=np.float32).reshape(2)
                action = np.clip(action, -1.0, 1.0)
                observation, reward, terminated, truncated, last_info = env.step(action)
                done = bool(terminated or truncated)
                episode_return += float(reward)
                throttle_sum += abs(float(action[1]))
                action_count += 1
                min_dist = min(min_dist, float(last_info["dist_err"]))

            records.append({
                "mode": mode,
                "seed": seed,
                "success": int(bool(last_info.get("is_success", False))),
                "collision": int(bool(last_info.get("collision", False))),
                "timeout": int(bool(last_info.get("timeout", False))),
                "steps": action_count,
                "initial_dist_m": float(initial_dist),
                "best_dist_m": min_dist,
                "final_dist_m": float(last_info["dist_err"]),
                "final_angle_deg": math.degrees(float(last_info["angle_err"])),
                "mean_abs_throttle": throttle_sum / action_count,
                "return": episode_return,
            })
    finally:
        env.close()

    def avg(key):
        return float(np.mean([r[key] for r in records]))

    return {
        "mode": mode,
        "episodes": len(records),
        "success_rate": avg("success"),
        "collision_rate": avg("collision"),
        "timeout_rate": avg("timeout"),
        "mean_final_dist_m": avg("final_dist_m"),
        "mean_final_angle_deg": avg("final_angle_deg"),
        "mean_best_dist_m": avg("best_dist_m"),
        "mean_abs_throttle": avg("mean_abs_throttle"),
        "mean_return": avg("return"),
    }, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=20000)
    parser.add_argument("--policy-seed", type=int, default=1234)
    parser.add_argument("--out", type=Path, default=Path("output/c7_noise_baseline"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if not args.model.is_file():
        parser.error(f"Checkpoint not found: {args.model}")

    model = PPO.load(str(args.model), device="cpu")
    std = model.policy.log_std.detach().cpu().exp().numpy().reshape(-1)
    if std.shape != (2,) or not np.isfinite(std).all():
        raise ValueError(f"Expected finite Gaussian action std shape (2,), got {std}")

    summaries, rows = [], []
    for mode in MODES:
        result, episodes = run_mode(model, mode, args, std)
        summaries.append(result)
        rows.extend(episodes)
        print(
            f"{mode:22} success={result['success_rate']:.1%} "
            f"collision={result['collision_rate']:.1%} "
            f"final_dist={result['mean_final_dist_m']:.3f}m",
            flush=True,
        )

    report = {
        "model": str(args.model),
        "level": args.level,
        "episodes_per_mode": args.episodes,
        "seed_start": args.seed_start,
        "policy_seed": args.policy_seed,
        "model_action_std": std.tolist(),
        "results": summaries,
        "interpretation_limit": (
            "zero_mean_gaussian uses the trained model's std. "
            "This isolates the learned action mean but is not an independently trained random policy."
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", args.out / "summary.json", "and", args.out / "episodes.csv")


if __name__ == "__main__":
    main()
