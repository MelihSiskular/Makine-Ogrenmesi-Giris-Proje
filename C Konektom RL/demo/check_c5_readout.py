"""Smoke test for C5: python demo/check_c5_readout.py"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ppo_policy import MotorInputMaskedGraph


def test(path: Path):
    graph = json.loads(path.read_text(encoding="utf-8"))
    torch.manual_seed(42)
    actor = MotorInputMaskedGraph(graph, observation_dim=22, steps=3)
    assert torch.allclose(actor.log_readout_gain.exp(), torch.ones(2))
    assert torch.allclose(actor.readout_bias, torch.zeros(2))
    original_pre, original_post, original_sign = (actor.pre.clone(), actor.post.clone(), actor.sign.clone())

    observations = torch.randn(16, 22)
    actions = actor(observations)
    assert actions.shape == (16, 2)
    assert torch.isfinite(actions).all()
    assert (actions.abs() <= 1).all()
    loss = (actions - torch.tensor([0.35, -0.25])).square().mean()
    loss.backward()

    for name in ("log_readout_gain", "readout_bias", "raw_magnitude"):
        grad = getattr(actor, name).grad
        assert grad is not None and torch.isfinite(grad).all(), name
        assert grad.abs().sum().item() > 0, name

    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    old_gain = actor.log_readout_gain.detach().clone()
    old_bias = actor.readout_bias.detach().clone()
    opt.step()
    assert not torch.equal(actor.log_readout_gain.detach(), old_gain)
    assert not torch.equal(actor.readout_bias.detach(), old_bias)
    assert torch.equal(actor.pre, original_pre)
    assert torch.equal(actor.post, original_post)
    assert torch.equal(actor.sign, original_sign)
    print(f"PASS {path.name}: 22 -> 2, motor gain/bias trainable, topology/signs unchanged")


if __name__ == "__main__":
    for name in ("flywire_graph.json", "flywire_random_control.json"):
        path = ROOT / "output" / name
        if path.exists():
            test(path)
        else:
            print(f"SKIP missing {path}")
