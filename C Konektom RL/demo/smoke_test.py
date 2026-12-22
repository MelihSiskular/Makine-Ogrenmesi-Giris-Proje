"""Smoke test: shape, action bounds, gradients and graph count parity. NOT RL."""
import json
import sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'demo'))
from generate_fixture import make_fixture
from build_connectome import assemble_graph
from brain_model import FlyGraphPolicy
from make_random_control import randomize


def main():
    data=ROOT/'demo'/'toy_data'
    make_fixture(data)
    graph=assemble_graph(data,max_neurons=26,one_per_seed=3,min_syn=5)
    assert all(any(n['role']==t for n in graph['nodes']) for t in ('DNa01','DNa02','DNp09','MDN'))
    model=FlyGraphPolicy(graph,observation_dim=16,steps=3,output_mode='motor')
    x=torch.randn(4,16)
    y=model(x)
    assert y.shape==(4,2)
    assert (y.abs()<=1).all()
    loss=(y**2).mean()
    loss.backward()
    assert model.input_layer.weight.grad is not None
    assert model.raw_magnitude.grad is not None
    assert torch.isfinite(model.raw_magnitude.grad).all()
    control=randomize(graph,seed=42)
    assert len(control['nodes'])==len(graph['nodes'])
    assert len(control['edges'])==len(graph['edges'])
    output=ROOT/'output';output.mkdir(exist_ok=True)
    (output/'toy_connectome.json').write_text(json.dumps({**graph,'source':'TEST / SYNTHETIC'} ,indent=2))
    (output/'toy_random_control.json').write_text(json.dumps(control,indent=2))
    print('PASS: synthetic schema -> bounded graph -> PyTorch forward -> backprop -> random graph parity')
    print(f'N={len(graph["nodes"])}, E={len(graph["edges"])}, action tensor shape={tuple(y.shape)}')
    print('WARNING: no authentic FlyWire data, no RL training, no parking success in this demo.')

if __name__=='__main__':
    main()
