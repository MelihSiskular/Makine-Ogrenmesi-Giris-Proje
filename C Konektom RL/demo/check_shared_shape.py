"""Check shared v3's 22-feature action interface on SYNTHETIC graph.

This is NOT trained parking or a real FlyWire result.
"""
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'demo'))
from generate_fixture import make_fixture
from build_connectome import assemble_graph
from brain_model import FlyGraphPolicy

def main():
    make_fixture(ROOT / 'demo' / 'toy_data')
    g = assemble_graph(ROOT / 'demo' / 'toy_data', max_neurons=26, one_per_seed=3, min_syn=5)
    model = FlyGraphPolicy(g, observation_dim=22)
    obs = torch.zeros((3, 22), dtype=torch.float32)
    actions = model(obs)
    assert actions.shape == (3, 2)
    assert torch.isfinite(actions).all()
    assert (actions.abs() <= 1).all()
    (actions.square().mean()).backward()
    assert model.raw_magnitude.grad is not None
    print('PASS: [batch,22] -> [batch,2] (synthetic graph; no RL training)')

if __name__ == '__main__':
    main()
