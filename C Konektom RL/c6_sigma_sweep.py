"""C6 diagnostic: effect of PPO Gaussian action std on parking success.

Place beside diagnose_c4.py in 'C Konektom RL/'. Requires trained PPO model
and the shared v3 ParkingEnv. Does not save or retrain a model and restores
original log_std after testing.

Example:
    python c6_sigma_sweep.py \
      --model output/ppo_runs/c_flywire_s44_100k/model.zip \
      --episodes 50 --seed-start 20000 \
      --out output/c6_sigma/flywire_s44

The 0 scale uses deterministic action mean; the 1 scale uses the trained
Gaussian standard deviation. Other scales multiply that standard deviation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from stable_baselines3 import PPO

from diagnose_c4 import evaluate_mode  # Reuse exact same environment and metrics.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=20000)
    parser.add_argument("--policy-seed", type=int, default=1234)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    parser.add_argument("--out", type=Path, default=Path("output/c6_sigma_sweep"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if not args.model.is_file():
        parser.error(f"Model does not exist: {args.model}")
    if any(not math.isfinite(x) or x < 0 for x in args.scales):
        parser.error("All scales must be finite and >= 0")

    # Import of custom FlyActorCriticPolicy is provided by diagnose_c4.py.
    model = PPO.load(str(args.model), device="cpu")
    if not hasattr(model.policy, "log_std"):
        raise RuntimeError("This PPO policy has no Gaussian log_std to scale")
    baseline = model.policy.log_std.detach().clone()
    baseline_std = baseline.exp().cpu().tolist()

    args.out.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    episode_rows = []
    try:
        for scale in args.scales:
            with torch.no_grad():
                # Log(sigma * scale) = log(sigma) + log(scale).
                if scale > 0:
                    model.policy.log_std.copy_(baseline + math.log(scale))
                else:
                    model.policy.log_std.copy_(baseline)

            result = evaluate_mode(model, args, deterministic=(scale == 0))
            summary_rows.append({
                "std_scale": scale,
                "mode": "deterministic" if scale == 0 else "stochastic",
                "success_rate": result["success_rate"],
                "collision_rate": result["collision_rate"],
                "timeout_rate": result["timeout_rate"],
                "mean_final_dist_m": result["mean_final_dist_m"],
                "mean_final_angle_deg": result["mean_final_angle_deg"],
                "mean_abs_throttle": result["mean_abs_action_throttle"],
                "episodes": result["n_episodes"],
            })
            episode_rows.extend({"std_scale": scale, **r} for r in result["episode_records"])
            print(f"scale={scale:g} success={result['success_rate']:.1%} "
                  f"collision={result['collision_rate']:.1%} "
                  f"timeout={result['timeout_rate']:.1%} "
                  f"dist={result['mean_final_dist_m']:.3f}m "
                  f"throttle={result['mean_abs_action_throttle']:.3f}", flush=True)
    finally:
        # Never modify the source checkpoint. Restore the in-memory PPO object.
        with torch.no_grad():
            model.policy.log_std.copy_(baseline)

    report = {
        "model": str(args.model),
        "level": args.level,
        "episodes_per_scale": args.episodes,
        "seed_start": args.seed_start,
        "policy_seed": args.policy_seed,
        "original_action_std": baseline_std,
        "results": summary_rows,
        "note": "Diagnostic only: inference-time sigma scaling, no learning or model changes."
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, rows in (("summary.csv", summary_rows), ("episodes.csv", episode_rows)):
        with (args.out / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print("Wrote:", args.out / "summary.json", args.out / "summary.csv", args.out / "episodes.csv")


if __name__ == "__main__":
    main()
