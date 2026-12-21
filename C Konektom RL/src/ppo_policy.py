"""PPO policy with a FlyWire motor-circuit actor and learnable motor readout.

The synaptic graph topology and neurotransmitter signs remain fixed.  Observations
are injected only into non-motor neurons.  The actor learns synaptic magnitudes,
its observation encoder, and a small (positive-gain + bias) motor readout.
The critic is a separate dense network; the shared parking environment is intact.

C5 change versus C3: actor motor means now use
    tanh(delta * readout_scale * exp(log_readout_gain) + readout_bias)
where delta = [right - left, forward - reverse].
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from stable_baselines3.common.policies import ActorCriticPolicy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain_model import FlyGraphPolicy


class MotorInputMaskedGraph(FlyGraphPolicy):
    """Fixed-topology FlyWire actor with learnable motor-output calibration."""

    def __init__(self, graph: dict, observation_dim: int, steps: int = 3):
        super().__init__(
            graph, observation_dim=observation_dim, steps=steps, output_mode="motor"
        )
        mask = [
            0.0 if node.get("role") in {"DNa01", "DNa02", "DNp09", "MDN"} else 1.0
            for node in graph["nodes"]
        ]
        if not any(mask):
            raise ValueError("No non-motor neurons to receive observations")
        self.register_buffer("sensory_mask", torch.tensor(mask, dtype=torch.float32))

        # exp(0) = 1, so the initial network is identical to the C3 readout.
        # The exponentiation also ensures that the scale remains positive:
        # a steering/forward activation difference cannot be sign-flipped by gain.
        self.log_readout_gain = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        self.readout_bias = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def motor_readout(self, state: torch.Tensor) -> torch.Tensor:
        """Produce Gaussian-policy means [steering, throttle] from motor neurons."""
        steering = (
            state[:, self.right_ix].mean(dim=1)
            - state[:, self.left_ix].mean(dim=1)
        )
        throttle = (
            state[:, self.forward_ix].mean(dim=1)
            - state[:, self.reverse_ix].mean(dim=1)
        )
        delta = torch.stack([steering, throttle], dim=1)
        positive_gain = self.log_readout_gain.exp()
        return torch.tanh(delta * self.readout_scale * positive_gain + self.readout_bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 2:
            raise ValueError("Expected observations [batch, feature_dim]")
        drive = torch.tanh(self.input_layer(obs)) * self.sensory_mask
        state = torch.zeros_like(drive)
        signed = F.softplus(self.raw_magnitude) * self.sign
        for _ in range(self.steps):
            currents = state[:, self.pre] * signed.unsqueeze(0)
            agg = torch.zeros_like(state)
            agg.index_add_(1, self.post, currents)
            state = torch.tanh(drive + self.gain * agg)
        return self.motor_readout(state)


class FlyActorCriticExtractor(nn.Module):
    """SB3 MlpExtractor API: actor 2D; critic 256D."""

    def __init__(self, feature_dim: int, graph: dict, graph_steps: int = 3):
        super().__init__()
        self.policy_net = MotorInputMaskedGraph(
            graph, observation_dim=feature_dim, steps=graph_steps
        )
        self.value_net = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
        )
        self.latent_dim_pi = 2
        self.latent_dim_vf = 256

    def forward(self, features: torch.Tensor):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class FlyActorCriticPolicy(ActorCriticPolicy):
    """Custom PPO policy: action means are calibrated FlyWire motor readouts.

    Observations are 22D Box; actions are 2D continuous Box.  Graph is stored
    in policy_kwargs by train_c_ppo.py for portable checkpoints.
    """

    def __init__(self, *args, graph: dict, graph_steps: int = 3, **kwargs):
        self.fly_graph = graph
        self.fly_graph_steps = graph_steps
        kwargs.setdefault("net_arch", [])
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = FlyActorCriticExtractor(
            feature_dim=self.features_dim,
            graph=self.fly_graph,
            graph_steps=self.fly_graph_steps,
        )

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        # SB3's default Linear(2, 2) would bypass our constrained motor readout.
        # Identity makes the two biological motor outputs the Gaussian means.
        self.action_net = nn.Identity()
        # Include newly learned gains/biases and drop old Linear parameters.
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )
