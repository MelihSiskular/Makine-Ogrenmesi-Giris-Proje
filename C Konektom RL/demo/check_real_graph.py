"""Validate an authentic FlyWire-derived motor graph against shared v3's 22->2 contract.

Run from C Konektom RL: python demo/check_real_graph.py
Use --graph path for another JSON. No RL training or parking evaluation occurs here.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brain_model import FlyGraphPolicy  # noqa: E402
from make_random_control import randomize  # noqa: E402

MOTOR_TYPES = ("DNa01", "DNa02", "DNp09", "MDN")


def check_graph(graph, *, allow_toy=False):
    source = str(graph.get("source", ""))
    if not allow_toy:
        assert "FlyWire" in source and "FAFB" in source, (
            f"Not an authentic FlyWire/FAFB graph: {source!r}. "
            "Use --allow-toy only for testing this validator."
        )
    nodes = graph["nodes"]
    edges = graph["edges"]
    n = len(nodes)
    e = len(edges)
    assert n > 0 and e > 0
    ids = [node["id"] for node in nodes]
    assert len(set(ids)) == n, "Duplicate node IDs"
    pairs = set()
    signs = Counter()
    for edge in edges:
        a, b = edge["pre"], edge["post"]
        assert isinstance(a, int) and isinstance(b, int)
        assert 0 <= a < n and 0 <= b < n and a != b, "Bad edge endpoint"
        assert (a, b) not in pairs, "Duplicate directed edge"
        pairs.add((a, b))
        assert edge["sign"] in (-1, 1)
        assert edge["synapses"] > 0
        signs[edge["sign"]] += 1
    roles = Counter(node.get("role") for node in nodes)
    assert all(roles[t] > 0 for t in MOTOR_TYPES), f"Missing motor roles: {roles}"
    for name in ("DNa01", "DNa02"):
        sides = {node.get("side") for node in nodes if node["role"] == name}
        assert {"left", "right"}.issubset(sides), f"Missing left/right {name}"
    print(f"Source: {source}")
    print(f"Neurons: {n}; directed edges: {e}; density: {e / (n * (n - 1)):.2%}")
    print(f"Excitatory-assumed: {signs[1]}, inhibitory-assumed: {signs[-1]}")
    print("Motor cell counts:", {key: roles[key] for key in MOTOR_TYPES})
    return n, e


def check_policy(graph):
    torch.manual_seed(11)
    model = FlyGraphPolicy(graph, observation_dim=22, steps=3, output_mode="motor")
    model.train()
    obs = torch.randn(32, 22)
    action = model(obs)
    assert action.shape == (32, 2)
    assert bool(torch.isfinite(action).all())
    assert bool((action.abs() <= 1).all())

    # Nontrivial target makes the edge gradients less likely to be accidentally zero.
    target = torch.empty_like(action).uniform_(-0.5, 0.5)
    loss = (action - target).square().mean()
    loss.backward()
    for name, param in (("input weights", model.input_layer.weight),
                        ("synaptic magnitudes", model.raw_magnitude)):
        assert param.grad is not None, f"No gradient for {name}"
        assert bool(torch.isfinite(param.grad).all()), f"Nonfinite gradient for {name}"
        assert bool(torch.any(param.grad.abs() > 0)), f"All gradients zero for {name}"
        print(f"{name}: gradient norm={param.grad.norm().item():.5g}")
    # Edges/signs are buffers; gradient updates cannot create new edges.
    assert model.pre.requires_grad is False
    assert model.post.requires_grad is False
    assert model.sign.requires_grad is False
    before = (model.pre.clone(), model.post.clone(), model.sign.clone())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.step()
    assert all(torch.equal(a, b) for a, b in zip(before, (model.pre, model.post, model.sign)))
    with torch.no_grad():
        updated = model(obs)
    assert bool(torch.isfinite(updated).all())
    print("PASS: graph 22 -> 2, bounded outputs, nonzero finite gradients, fixed topology and signs")


def check_random_control(graph):
    shuffled = randomize(graph, seed=42)
    assert len(shuffled["nodes"]) == len(graph["nodes"])
    assert len(shuffled["edges"]) == len(graph["edges"])
    for key in ("pre", "post"):
        assert Counter(edge[key] for edge in shuffled["edges"]) == Counter(
            edge[key] for edge in graph["edges"]
        ), f"{key} degree distribution not preserved"
    original = {(e["pre"], e["post"]) for e in graph["edges"]}
    changed = {(e["pre"], e["post"]) for e in shuffled["edges"]}
    assert original != changed, "Control topology unchanged"
    print("PASS: random control preserves per-node directed degrees and total edge count")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graph", type=Path, default=ROOT / "output" / "flywire_graph.json")
    p.add_argument("--allow-toy", action="store_true", help="Only for developer self-test")
    args = p.parse_args()
    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    check_graph(graph, allow_toy=args.allow_toy)
    check_policy(graph)
    check_random_control(graph)
    print("NOTE: This is NOT reinforcement learning, a trained parking policy, or parking success.")


if __name__ == "__main__":
    main()
