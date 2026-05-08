from __future__ import annotations

import torch
import torch.nn as nn

from src.agents.base_dqn import BaseDQNAgent, DQNConfig


class MPLightEncoder(nn.Module):
    # FRAP-style phase competition approximation with pressure-aware features.
    def __init__(self, obs_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.state = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.ReLU())
        self.phase_embed = nn.Embedding(4, hidden_dim)
        self.mix = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs includes one-hot phase in first 4 dims.
        phase = torch.argmax(obs[..., :4], dim=-1)
        s = self.state(obs)
        p = self.phase_embed(phase)
        # pressure proxy: absolute sum of queue-related dims
        pressure = obs[..., 4:].sum(dim=-1, keepdim=True)
        pressure = pressure / (pressure.mean().detach() + 1e-6)
        x = torch.cat([s, p], dim=-1)
        h = self.mix(x)
        return h * (1.0 + pressure)


def build_mplight_agent(cfg: DQNConfig) -> BaseDQNAgent:
    return BaseDQNAgent(
        cfg=cfg,
        encoder_factory=lambda: MPLightEncoder(cfg.obs_dim, cfg.hidden_dim),
    )
