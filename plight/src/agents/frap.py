from __future__ import annotations

import torch
import torch.nn as nn

from src.agents.base_dqn import BaseDQNAgent, DQNConfig


class FRAPEncoder(nn.Module):
    """Compact FRAP-style encoder over four logical phases.

    We form a phase demand vector from the lane queues and combine it with the
    current phase embedding. The Dueling head then produces phase Q-values from
    a representation that explicitly contains phase competition features.
    """

    def __init__(self, obs_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.phase_embed = nn.Linear(4, hidden_dim)
        self.queue_embed = nn.Linear(4, hidden_dim)
        self.comp_embed = nn.Linear(6, hidden_dim)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        phase = obs[..., :4]
        queue = obs[..., 4:]
        phase_demand = self._phase_demand(queue)
        comp = self._pairwise_competition(phase_demand)
        x = torch.cat(
            [
                self.phase_embed(phase),
                self.queue_embed(torch.log1p(phase_demand)),
                self.comp_embed(comp),
            ],
            dim=-1,
        )
        return self.out(x)

    @staticmethod
    def _pairwise_competition(phase_demand: torch.Tensor) -> torch.Tensor:
        pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        return torch.stack(
            [phase_demand[..., i] - phase_demand[..., j] for i, j in pairs],
            dim=-1,
        )

    @staticmethod
    def _phase_demand(queue: torch.Tensor) -> torch.Tensor:
        chunks = torch.chunk(queue, chunks=4, dim=-1)
        demand = [chunk.sum(dim=-1) for chunk in chunks]
        while len(demand) < 4:
            demand.append(torch.zeros_like(demand[0]))
        return torch.stack(demand[:4], dim=-1)


def build_frap_agent(cfg: DQNConfig) -> BaseDQNAgent:
    return BaseDQNAgent(
        cfg=cfg,
        encoder_factory=lambda: FRAPEncoder(cfg.obs_dim, cfg.hidden_dim),
    )
