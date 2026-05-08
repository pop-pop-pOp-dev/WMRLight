from __future__ import annotations

import torch
import torch.nn as nn

from src.agents.base_dqn import BaseDQNAgent, DQNConfig


class AttentionLightEncoder(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, heads: int = 4) -> None:
        super().__init__()
        self.queue_proj = nn.Linear(obs_dim - 4, hidden_dim)
        self.phase_proj = nn.Linear(4, hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        phase = obs[..., :4]
        queue = obs[..., 4:]
        x = self.queue_proj(queue) + self.phase_proj(phase)  # [B,N,H]
        y, _ = self.self_attn(x, x, x)
        return self.out(y)


def build_attentionlight_agent(cfg: DQNConfig) -> BaseDQNAgent:
    return BaseDQNAgent(
        cfg=cfg,
        encoder_factory=lambda: AttentionLightEncoder(cfg.obs_dim, cfg.hidden_dim),
    )
