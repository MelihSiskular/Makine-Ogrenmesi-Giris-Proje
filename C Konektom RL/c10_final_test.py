"""C10: evaluate frozen best validation checkpoints on held-out parking seeds.

Place next to evaluate_c_ppo.py in 'C Konektom RL/'.

Usage:
  python c10_final_test.py --episodes 200 --seed-start 100000

Checkpoint choices were frozen from 50 validation episodes per model
(seed_start=20000) before evaluating any held-out episodes.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

# (model_type, training_seed): validation-selected checkpoint budget and success
SELECTION = {
    ("flywire", 43): (200000, 0.32),
    ("flywire", 44): (200000, 0.32),
    ("flywire", 45): (200000, 0.30),
    ("flywire", 46): (100000, 0.12),
    ("flywire", 47): (300000, 0.44),
    ("random", 43): (200000, 0.38),
    ("random", 44): (300000, 0.36),
    ("random", 45): (300000, 0.20),
    ("random", 46): (300000, 0.42),
    ("random", 47): (200000, 0.30),
}


def model_path(root: Path, model_type: str, seed: int, steps: int) -> Path:
    run_dir = root / f"c8_{model_type}_s{seed}_300k"
    if steps == 300000:
        return run_dir / "model.zip"
    return run_dir / "checkpoints" / f"model_{steps}_steps.zip"


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--models-root", type=Path, default=Path("output/ppo_runs"))
    parser.add_argument("--out", type=Path, default=Path("output/c10/c10_results.csv"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if args.seed_start < 0:
        parser.error("--seed-start must be >= 0")
    eval_script = Path(__file__).resolve().parent / "evaluate_c_ppo.py"
    if not eval_script.is_file():
        parser.error(f"Place this script next to evaluate_c_ppo.py; missing {eval_script}")
    paths = {
        key: model_path(args.models_root, key[0], key[1], val[0])
        for key, val in SELECTION.items()
    }
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        parser.error("Missing checkpoint(s):\n" + "\n".join(missing))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Freeze selection as a reproducibility record.
    plan = {
        "description": "Best-of-three checkpoint selected on validation seed-start=20000 (50 episodes)",
        "test_seed_start": args.seed_start,
        "episodes_per_model": args.episodes,
        "level": args.level,
        "deterministic": True,
        "selection": [
            {
                "type": typ, "train_seed": seed, "checkpoint_steps": steps,
                "validation_success_rate": score, "model": str(paths[(typ, seed)]),
            }
            for (typ, seed), (steps, score) in SELECTION.items()
        ],
    }
    args.out.with_name("c10_selection.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    rows = []
    for (typ, seed), (steps, val_success) in SELECTION.items():
        path = paths[(typ, seed)]
        command = [
            sys.executable, str(eval_script), "--model", str(path),
            "--episodes", str(args.episodes),
            "--seed-start", str(args.seed_start),
            "--level", str(args.level),
        ]
        print(f"Testing {typ} train_seed={seed} checkpoint={steps // 1000}k...", flush=True)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            save_csv(args.out, rows)
            raise RuntimeError(f"Evaluation failed: {' '.join(command)}\n{result.stdout}\n{result.stderr}")
        text = result.stdout
        index = text.find("{")
        if index < 0:
            save_csv(args.out, rows)
            raise RuntimeError(f"Could not parse evaluation JSON:\n{text}\n{result.stderr}")
        try:
            metrics, _ = json.JSONDecoder().raw_decode(text[index:])
        except json.JSONDecodeError as error:
            save_csv(args.out, rows)
            raise RuntimeError(f"Invalid evaluation JSON:\n{text}") from error
        row = {
            "type": typ, "train_seed": seed, "checkpoint_steps": steps,
            "validation_success_rate": val_success,
            "model": str(path),
            "test_seed_start": args.seed_start,
            "test_episodes": args.episodes,
            **metrics,
        }
        rows.append(row)
        save_csv(args.out, rows)
        print(f"  test success={metrics['success_rate']:.1%}, "
              f"collision={metrics['collision_rate']:.1%}, "
              f"distance={metrics['mean_final_dist_m']:.3f}m", flush=True)

    summary = []
    for typ in ("flywire", "random"):
        selected = [r for r in rows if r["type"] == typ]
        rates = [r["success_rate"] for r in selected]
        summary.append({
            "type": typ,
            "n_training_seeds": len(rates),
            "mean_success_rate": statistics.mean(rates),
            "std_across_training_seeds": statistics.stdev(rates),
            "mean_collision_rate": statistics.mean(r["collision_rate"] for r in selected),
            "mean_final_dist_m": statistics.mean(r["mean_final_dist_m"] for r in selected),
        })
    summary_path = args.out.with_name("c10_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved results: {args.out}")
    print(f"Saved summary: {summary_path}")
    for r in summary:
        print(f"{r['type']}: {r['mean_success_rate']:.1%} "
              f"+/- {r['std_across_training_seeds']:.1%} (sample std over training seeds)")


if __name__ == "__main__":
    main()
