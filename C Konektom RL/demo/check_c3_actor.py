"""PyTorch-only smoke for the C3 actor; does not need PyBullet environment."""
import json
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ppo_policy import MotorInputMaskedGraph


def test(path):
    data=json.loads(path.read_text(encoding='utf-8'))
    torch.manual_seed(42)
    actor=MotorInputMaskedGraph(data, observation_dim=22)
    x=torch.randn(8,22)
    y=actor(x)
    assert y.shape==(8,2) and bool(torch.isfinite(y).all())
    assert not torch.any(actor.sensory_mask[[i for i,n in enumerate(data['nodes']) if n['role'] != 'other']])
    loss=y.square().mean()
    loss.backward()
    assert actor.raw_magnitude.grad is not None
    assert torch.isfinite(actor.raw_magnitude.grad).all()
    assert actor.raw_magnitude.grad.abs().sum()>0
    print(f"PASS {path.name}: [{x.shape[0]},22]->[{y.shape[0]},2], gradient={actor.raw_magnitude.grad.norm():.4g}")


if __name__=='__main__':
    test(ROOT/'output'/'flywire_graph.json')
    test(ROOT/'output'/'flywire_random_control.json')
