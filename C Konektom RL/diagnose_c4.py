"""C4 PPO diagnosis: compare final checkpoint deterministic/stochastic policies.

Place in 'C Konektom RL/' next to evaluate_c_ppo.py and run:
  python diagnose_c4.py --model output/ppo_runs/c_flywire_L0_100k/model.zip \
      --episodes 50 --seed-start 20000

Uses the existing shared v3 ParkingEnv without modifying it. This is a
DIAGNOSTIC, not a final model comparison or statistical significance test.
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
from ppo_policy import FlyActorCriticPolicy  # noqa: F401; needed when loading custom checkpoint


def average(values):
    return float(np.mean(values)) if values else None


def evaluate_mode(model, args, deterministic: bool):
    model.set_random_seed(args.policy_seed)
    env = ParkingEnv(level=args.level, reward_variant="shaped")
    records = []
    sampled_actions = []
    applied_actions = []
    sampled_speeds = []
    step_count = 0
    try:
        for i in range(args.episodes):
            seed = args.seed_start + i
            obs, _ = env.reset(seed=seed)
            start_distance, _ = env._goal_errors()  # diagnostics only
            best_distance = float(start_distance)
            start_x, start_y = float(env.veh.x), float(env.veh.y)
            total_reward = 0.0
            done = False
            episode_speeds = []
            episode_actions = []
            last_info = {}
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                raw_action = np.asarray(action, dtype=np.float32).reshape(2)
                actual_action = np.clip(raw_action, -1.0, 1.0)
                obs, reward, terminated, truncated, last_info = env.step(raw_action)
                step_count += 1
                done = bool(terminated or truncated)
                total_reward += float(reward)
                episode_actions.append(actual_action.copy())
                sampled_actions.append(raw_action.copy())
                applied_actions.append(actual_action.copy())
                speed = abs(float(env.veh.v))
                episode_speeds.append(speed)
                sampled_speeds.append(speed)
                best_distance = min(best_distance, float(last_info["dist_err"]))
            avg_speed = average(episode_speeds) or 0.0
            records.append({
                "mode": "deterministic" if deterministic else "stochastic",
                "seed": seed,
                "success": int(last_info.get("is_success", False)),
                "collision": int(last_info.get("collision", False)),
                "timeout": int(last_info.get("timeout", False)),
                "steps": int(last_info.get("steps", 0)),
                "start_dist_m": float(start_distance),
                "best_dist_m": float(best_distance),
                "end_dist_m": float(last_info.get("dist_err", float("nan"))),
                "end_angle_deg": float(np.rad2deg(last_info.get("angle_err", float("nan")))),
                "start_to_end_displacement_m": float(np.hypot(env.veh.x - start_x, env.veh.y - start_y)),
                "mean_abs_speed_m_s": avg_speed,
                "mean_abs_steer": average([abs(float(a[0])) for a in episode_actions]),
                "mean_abs_throttle": average([abs(float(a[1])) for a in episode_actions]),
                "return": float(total_reward),
            })
    finally:
        env.close()
    raw = np.asarray(sampled_actions, dtype=np.float32)
    actual = np.asarray(applied_actions, dtype=np.float32)
    return {
        "mode": "deterministic" if deterministic else "stochastic",
        "n_episodes": len(records),
        "total_env_steps": step_count,
        "success_rate": average([r["success"] for r in records]),
        "collision_rate": average([r["collision"] for r in records]),
        "timeout_rate": average([r["timeout"] for r in records]),
        "mean_initial_dist_m": average([r["start_dist_m"] for r in records]),
        "mean_best_dist_m": average([r["best_dist_m"] for r in records]),
        "mean_final_dist_m": average([r["end_dist_m"] for r in records]),
        "mean_final_angle_deg": average([r["end_angle_deg"] for r in records]),
        "mean_abs_speed_m_s": average(sampled_speeds),
        "fraction_episodes_mean_speed_below_0_1": average([r["mean_abs_speed_m_s"] < 0.1 for r in records]),
        "mean_action_raw_steer": float(raw[:, 0].mean()),
        "mean_action_raw_throttle": float(raw[:, 1].mean()),
        "mean_abs_action_steer": float(np.abs(actual[:, 0]).mean()),
        "mean_abs_action_throttle": float(np.abs(actual[:, 1]).mean()),
        "fraction_abs_throttle_below_0_1": float((np.abs(actual[:, 1]) < 0.1).mean()),
        "fraction_actions_clipped": float((np.abs(raw) > 1.0).any(axis=1).mean()),
        "episode_records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=20000)
    parser.add_argument("--policy-seed", type=int, default=1234)
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "c4_diagnostics")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    args.out.mkdir(parents=True, exist_ok=True)

    model = PPO.load(str(args.model), device="cpu")
    results = [evaluate_mode(model, args, deterministic=mode) for mode in (True, False)]
    summary = {
        "model": str(args.model), "level": args.level,
        "episodes_per_mode": args.episodes, "env_seed_start": args.seed_start,
        "policy_seed": args.policy_seed,
        "results": [{k: v for k, v in row.items() if k != "episode_records"} for row in results],
        "note": "Stochastic and deterministic results from the same final checkpoint. This is diagnostic, not final research evidence.",
    }
    summary_file = args.out / "summary.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = [item for mode in results for item in mode["episode_records"]]
    csv_file = args.out / "episodes.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Wrote:", summary_file, "and", csv_file)


if __name__ == "__main__":
    main()
