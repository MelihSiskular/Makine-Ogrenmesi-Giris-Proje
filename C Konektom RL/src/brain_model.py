"""Trainable FlyWire-derived graph network (topology and NT signs stay fixed).

Prototype only: NOT yet SAC/HER, NOT yet a trained car-parking policy.
Observations enter through a learned encoder, and each directed edge has a
trainable nonnegative magnitude, multiplied by a fixed observed NT sign.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FlyGraphPolicy(nn.Module):
    def __init__(self, graph, observation_dim=16, steps=3, output_mode="motor"):
        super().__init__()
        nodes, edges = graph["nodes"], graph["edges"]
        if not nodes or not edges:
            raise ValueError("Graph must contain neurons and directed edges")
        self.n = len(nodes)
        self.steps = steps
        self.output_mode = output_mode
        self.input_layer = nn.Linear(observation_dim, self.n)
        self.register_buffer("pre", torch.tensor([e["pre"] for e in edges], dtype=torch.long))
        self.register_buffer("post", torch.tensor([e["post"] for e in edges], dtype=torch.long))
        self.register_buffer("sign", torch.tensor([e["sign"] for e in edges], dtype=torch.float32))
        indegree = np.bincount([e["post"] for e in edges], minlength=self.n)
        strengths = np.array([e["synapses"] for e in edges], dtype=np.float32)
        norm = np.sqrt(np.maximum(1, indegree[[e["post"] for e in edges]]))
        init_magnitude = np.maximum(0.01, 0.10 * np.log1p(strengths) / norm)
        init_raw = np.log(np.expm1(init_magnitude))
        self.raw_magnitude = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))
        self.register_buffer("gain", torch.tensor(1.0))
        if output_mode == "motor":
            right = [i for i,n in enumerate(nodes) if n["role"] in ("DNa01", "DNa02") and n["side"] == "right"]
            left = [i for i,n in enumerate(nodes) if n["role"] in ("DNa01", "DNa02") and n["side"] == "left"]
            forward = [i for i,n in enumerate(nodes) if n["role"] == "DNp09"]
            reverse = [i for i,n in enumerate(nodes) if n["role"] == "MDN"]
            if not (right and left and forward and reverse):
                raise ValueError("Motor readout requires left/right DNa01/DNa02, DNp09 and MDN. "
                                 "Try --output-mode learned as an explicitly experimental fallback.")
            self.register_buffer("right_ix", torch.tensor(right, dtype=torch.long))
            self.register_buffer("left_ix", torch.tensor(left, dtype=torch.long))
            self.register_buffer("forward_ix", torch.tensor(forward, dtype=torch.long))
            self.register_buffer("reverse_ix", torch.tensor(reverse, dtype=torch.long))
            self.register_buffer("readout_scale", torch.ones(2))
        elif output_mode == "learned":
            self.output_head = nn.Linear(self.n, 2)
        else:
            raise ValueError("output_mode must be 'motor' or 'learned'")

    def forward(self, obs):
        if obs.ndim != 2:
            raise ValueError("Expected 2D observations: [batch, feature_dim]")
        drive = torch.tanh(self.input_layer(obs))
        state = torch.zeros_like(drive)
        magnitude = F.softplus(self.raw_magnitude)
        signed = magnitude * self.sign
        for _ in range(self.steps):
            currents = state[:, self.pre] * signed.unsqueeze(0)
            agg = torch.zeros_like(state)
            agg.index_add_(1, self.post, currents)
            state = torch.tanh(drive + self.gain * agg)
        if self.output_mode == "motor":
            steering = state[:, self.right_ix].mean(dim=1) - state[:, self.left_ix].mean(dim=1)
            throttle = state[:, self.forward_ix].mean(dim=1) - state[:, self.reverse_ix].mean(dim=1)
            out = torch.stack([steering, throttle], dim=1)
            return torch.tanh(out * self.readout_scale)
        return torch.tanh(self.output_head(state))

    def weights_by_edge(self):
        """Only stored connections exist; unknown edges cannot acquire a weight."""
        return F.softplus(self.raw_magnitude) * self.sign


def load_policy(graph_path, observation_dim=16, output_mode="motor"):
    graph = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    return FlyGraphPolicy(graph, observation_dim=observation_dim, output_mode=output_mode)
