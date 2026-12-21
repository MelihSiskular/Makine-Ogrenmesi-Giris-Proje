"""Train FlyWire connectome PPO against the unmodified shared v3 environment.

Smoke test: python train_c_ppo.py --timesteps 512 --n-steps 128
First experiment: python train_c_ppo.py --timesteps 100000 --n-steps 512
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from Ortak.ortam_v3 import ParkingEnv
from ppo_policy import FlyActorCriticPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", type=Path,
                        default=ROOT / "output" / "flywire_graph.json")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=512)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="c_ppo_smoke")
    parser.add_argument("--graph-steps", type=int, default=3)
    args = parser.parse_args()
    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    if (len(graph["nodes"]), len(graph["edges"])) != (256, 4043):
        print("NOTE: Graph is not the original 256/4043 configuration; confirm intentionally.")
    out = ROOT / "output" / "ppo_runs" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    env = Monitor(ParkingEnv(level=args.level, reward_variant="shaped"))
    try:
        assert env.observation_space.shape == (22,), env.observation_space
        assert env.action_space.shape == (2,), env.action_space
        model = PPO(
            FlyActorCriticPolicy, env,
            policy_kwargs={"graph": graph, "graph_steps": args.graph_steps},
            device="cpu", seed=args.seed, verbose=1,
            learning_rate=3e-4, n_steps=args.n_steps,
            batch_size=64, n_epochs=5,
        )
        actor = model.policy.mlp_extractor.policy_net
        print(f"C PPO actor: {actor.n} neurons, {actor.pre.numel()} directed edges")
        print("Motor inputs masked; motor outputs directly parameterize Gaussian action means")
        print("Separate 256x256 MLP critic; topology/sign buffers fixed")
        model.learn(total_timesteps=args.timesteps)
        model.save(str(out / "model"))
        (out / "config.json").write_text(json.dumps({
            "method": "C connectome PPO", "graph_source": graph.get("source"),
            "graph_neurons": len(graph["nodes"]),
            "graph_edges": len(graph["edges"]),
            "level": args.level, "timesteps": args.timesteps,
            "n_steps": args.n_steps, "seed": args.seed,
            "reward_variant": "shaped", "graph_steps": args.graph_steps,
            "note": "smoke test is NOT parking success evidence",
        }, indent=2), encoding="utf-8")
        print("Saved model:", out / "model.zip")
    finally:
        env.close()


if __name__ == "__main__":
    main()
