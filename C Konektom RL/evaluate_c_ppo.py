"""Evaluate a trained C PPO agent on deterministic shared v3 episodes."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))
from stable_baselines3 import PPO
from Ortak.ortam_v3 import ParkingEnv
from ppo_policy import FlyActorCriticPolicy  # noqa: F401 -- required for checkpoint unpickling


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--level", type=int, default=0)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=100000)
    args = p.parse_args()
    model = PPO.load(str(args.model), device="cpu")
    env = ParkingEnv(level=args.level, reward_variant="shaped")
    episodes = []
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=args.seed_start + episode)
            done = False
            reward_sum = 0.0
            last_info = {}
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, last_info = env.step(action)
                reward_sum += float(reward)
                done = terminated or truncated
            episodes.append({"success": bool(last_info.get("is_success", False)),
                             "collision": bool(last_info.get("collision", False)),
                             "timeout": bool(last_info.get("timeout", False)),
                             "dist_err": float(last_info.get("dist_err", 0)),
                             "angle_err": float(last_info.get("angle_err", 0)),
                             "steps": int(last_info.get("steps", 0)),
                             "return": reward_sum})
    finally:
        env.close()
    print(json.dumps({"level": args.level, "episodes": args.episodes,
                      "success_rate": float(np.mean([r["success"] for r in episodes])),
                      "collision_rate": float(np.mean([r["collision"] for r in episodes])),
                      "timeout_rate": float(np.mean([r["timeout"] for r in episodes])),
                      "mean_final_dist_m": float(np.mean([r["dist_err"] for r in episodes])),
                      "mean_final_angle_deg": float(np.rad2deg(np.mean([r["angle_err"] for r in episodes]))),
                      "mean_return": float(np.mean([r["return"] for r in episodes]))}, indent=2))


if __name__ == "__main__":
    main()
