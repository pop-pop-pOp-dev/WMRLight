from __future__ import annotations

import torch
import torch.nn as nn

from src.agents.base_dqn import BaseDQNAgent, DQNConfig


class AttendLightEncoder(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, heads: int = 4) -> None:
        super().__init__()
        self.phase_proj = nn.Linear(obs_dim, hidden_dim)
        self.phase_embed = nn.Embedding(4, hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Build 4 phase-conditioned tokens and attend over phase dimension.
        bsz, nagents, _ = obs.shape
        base = self.phase_proj(obs)  # [B,N,H]
        phase_tokens = []
        for pid in range(4):
            e = self.phase_embed(torch.full((bsz, nagents), pid, device=obs.device, dtype=torch.long))
            phase_tokens.append(base + e)
        x = torch.stack(phase_tokens, dim=2)  # [B,N,4,H]
        x = x.reshape(bsz * nagents, 4, -1)
        y, _ = self.attn(x, x, x)
        h = y.mean(dim=1).reshape(bsz, nagents, -1)
        return self.out(h)


def build_attendlight_agent(cfg: DQNConfig) -> BaseDQNAgent:
    return BaseDQNAgent(
        cfg=cfg,
        encoder_factory=lambda: AttendLightEncoder(cfg.obs_dim, cfg.hidden_dim),
    )
