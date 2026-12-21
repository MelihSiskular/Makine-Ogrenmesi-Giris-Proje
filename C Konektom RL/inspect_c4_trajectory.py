"""C4 trajectory and motor-readout diagnosis. No training, no environment changes.

Place in `C Konektom RL/`, next to train_c_ppo.py and evaluate_c_ppo.py.

python inspect_c4_trajectory.py \
  --model output/ppo_runs/c_flywire_L0_100k/model.zip \
  --episodes 50 --seed-start 20000 --trace-first 3

Outputs JSON and CSV, plus optional PNGs if matplotlib is installed.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO
from Ortak.ortam_v3 import ParkingEnv
from Ortak.ortam_v3.scene import SLOTS
from ppo_policy import FlyActorCriticPolicy  # noqa: F401, checkpoint compatibility


def motor_states(actor, obs: np.ndarray):
    """Reproduce actor.forward for diagnostics; return motor population activities.

    Must match the checked-in ppo_policy.py MotorInputMaskedGraph.forward implementation.
    This does NOT modify model weights or behavior.
    """
    with torch.no_grad():
        x = torch.as_tensor(obs, dtype=torch.float32, device=actor.input_layer.weight.device).reshape(1, -1)
        drive = torch.tanh(actor.input_layer(x)) * actor.sensory_mask
        state = torch.zeros_like(drive)
        signed = F.softplus(actor.raw_magnitude) * actor.sign
        for _ in range(actor.steps):
            currents = state[:, actor.pre] * signed.unsqueeze(0)
            agg = torch.zeros_like(state)
            agg.index_add_(1, actor.post, currents)
            state = torch.tanh(drive + actor.gain * agg)
        left = float(state[:, actor.left_ix].mean().item())
        right = float(state[:, actor.right_ix].mean().item())
        forward = float(state[:, actor.forward_ix].mean().item())
        reverse = float(state[:, actor.reverse_ix].mean().item())
        # Use the policy's actual readout, including learned gain and bias.
        means = actor.motor_readout(state).flatten().cpu().numpy()
    return {"motor_left": left, "motor_right": right,
            "motor_forward": forward, "motor_reverse": reverse,
            "motor_delta_steer": right - left,
            "motor_delta_throttle": forward - reverse,
            "motor_steer_output": float(means[0]),
            "motor_throttle_output": float(means[1])}


def mean(rows, k):
    return float(np.mean([float(r[k]) for r in rows]))


def save_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(out: Path, seed: int, points, slot):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping PNGs. CSVs and JSON are complete.")
        return
    x, y, syaw = map(float, slot)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([r["x"] for r in points], [r["y"] for r in points], label="Arac izi")
    ax.scatter([points[0]["x"]], [points[0]["y"]], label="Baslangic", marker="o")
    ax.scatter([points[-1]["x"]], [points[-1]["y"]], label="Bitis", marker="x")
    ax.scatter([x], [y], label="Hedef park merkezi", marker="*")
    ax.plot([x, x + 1.5 * np.cos(syaw)], [y, y + 1.5 * np.sin(syaw)], label="Hedef yonu")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"C PPO deterministik hareket yolu | seed {seed}")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"trajectory_seed_{seed}.png", dpi=150)
    plt.close(fig)

    for name, keys, ylabel in [
        ("controls", ["steer", "throttle", "speed_m_s"], "Aksiyon / hiz"),
        ("errors", ["distance_m", "angle_deg"], "Konum (m) / aci (derece)"),
        ("motor", ["motor_forward", "motor_reverse", "motor_delta_throttle"], "Motor aktivasyonu"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 4))
        for k in keys:
            ax.plot([r["step"] for r in points], [r[k] for r in points], label=k)
        ax.set_xlabel("Simulasyon adimi")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{name} | seed {seed}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{name}_seed_{seed}.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--level", type=int, default=0)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=20000)
    p.add_argument("--trace-first", type=int, default=3)
    p.add_argument("--out", type=Path, default=ROOT / "output" / "c4_trajectory_diagnosis")
    args = p.parse_args()
    if args.episodes < 1 or not 0 <= args.trace_first <= args.episodes:
        p.error("episodes must be >=1 and 0 <= trace-first <= episodes")
    args.out.mkdir(parents=True, exist_ok=True)
    model = PPO.load(str(args.model), device="cpu")
    actor = model.policy.mlp_extractor.policy_net
    env = ParkingEnv(level=args.level, reward_variant="shaped")
    episode_rows = []
    full_trace = []
    try:
        for i in range(args.episodes):
            seed = args.seed_start + i
            obs, _ = env.reset(seed=seed)
            slot = SLOTS[env.goal_slot].copy()
            start_dist = float(env._goal_errors()[0])
            best_dist = start_dist
            abs_throttles = []
            abs_steers = []
            abs_speeds = []
            throttle_small = []
            ret = 0.0
            trace = []
            while True:
                action, _ = model.predict(obs, deterministic=True)
                action = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1., 1.)
                motor = motor_states(actor, obs) if i < args.trace_first else {}
                if motor and not np.allclose(action, [motor["motor_steer_output"], motor["motor_throttle_output"]], atol=1e-4):
                    raise RuntimeError("Motor readout no longer matches policy action; check ppo_policy.py changes")
                obs, reward, terminated, truncated, info = env.step(action)
                ret += float(reward)
                best_dist = min(best_dist, float(info["dist_err"]))
                abs_throttles.append(abs(float(action[1])))
                abs_steers.append(abs(float(action[0])))
                abs_speeds.append(abs(float(env.veh.v)))
                throttle_small.append(abs(float(action[1])) < 0.1)
                if i < args.trace_first:
                    trace.append({
                        "seed": seed, "step": int(info["steps"]),
                        "x": float(env.veh.x), "y": float(env.veh.y),
                        "yaw_deg": float(np.rad2deg(env.veh.yaw)),
                        "distance_m": float(info["dist_err"]),
                        "angle_deg": float(np.rad2deg(info["angle_err"])),
                        "speed_m_s": float(env.veh.v),
                        "steer": float(action[0]), "throttle": float(action[1]),
                        **motor,
                    })
                if terminated or truncated:
                    break
            episode_rows.append({
                "seed": seed, "success": int(info["is_success"]),
                "collision": int(info["collision"]), "timeout": int(info["timeout"]),
                "steps": int(info["steps"]), "initial_dist_m": start_dist,
                "best_dist_m": best_dist, "final_dist_m": float(info["dist_err"]),
                "final_angle_deg": float(np.rad2deg(info["angle_err"])),
                "mean_abs_throttle": float(np.mean(abs_throttles)),
                "mean_abs_steer": float(np.mean(abs_steers)),
                "mean_abs_speed_m_s": float(np.mean(abs_speeds)),
                "fraction_throttle_below_0_1": float(np.mean(throttle_small)),
                "return": ret,
            })
            if trace:
                full_trace.extend(trace)
                save_csv(args.out / f"trace_seed_{seed}.csv", trace)
                make_plots(args.out, seed, trace, slot)
    finally:
        env.close()
    summary = {
        "model": str(args.model), "level": args.level,
        "episodes": args.episodes, "seed_start": args.seed_start,
        "deterministic": True,
        "success_rate": mean(episode_rows, "success"),
        "collision_rate": mean(episode_rows, "collision"),
        "timeout_rate": mean(episode_rows, "timeout"),
        "mean_initial_dist_m": mean(episode_rows, "initial_dist_m"),
        "mean_best_dist_m": mean(episode_rows, "best_dist_m"),
        "mean_final_dist_m": mean(episode_rows, "final_dist_m"),
        "mean_final_angle_deg": mean(episode_rows, "final_angle_deg"),
        "mean_abs_throttle": mean(episode_rows, "mean_abs_throttle"),
        "mean_abs_steer": mean(episode_rows, "mean_abs_steer"),
        "mean_abs_speed_m_s": mean(episode_rows, "mean_abs_speed_m_s"),
        "fraction_throttle_below_0_1": mean(episode_rows, "fraction_throttle_below_0_1"),
        "note": "Diagnosis only; no training, changes to environment, or proof of parking success",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_csv(args.out / "episodes.csv", episode_rows)
    print(json.dumps(summary, indent=2))
    print("Wrote results to:", args.out)


if __name__ == "__main__":
    main()
