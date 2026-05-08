from __future__ import annotations

import torch
import torch.nn as nn

from src.agents.base_dqn import BaseDQNAgent, DQNConfig


class IndependentQEncoder(nn.Module):
    """Per-intersection MLP encoder with no spatial message passing."""

    def __init__(self, obs_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def build_iql_agent(cfg: DQNConfig) -> BaseDQNAgent:
    return BaseDQNAgent(
        cfg=cfg,
        encoder_factory=lambda: IndependentQEncoder(cfg.obs_dim, cfg.hidden_dim),
    )
