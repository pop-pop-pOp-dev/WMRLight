from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from src.agents.base_dqn import BaseDQNAgent, DQNConfig


def _adj_from_neighbors(neighbors: List[List[int]], device: torch.device) -> torch.Tensor:
    n = len(neighbors)
    adj = torch.zeros((n, n), dtype=torch.float32, device=device)
    for i, nbs in enumerate(neighbors):
        if not nbs:
            adj[i, i] = 1.0
            continue
        for j in nbs:
            adj[i, j] = 1.0
        adj[i, i] = 1.0
    row_sum = adj.sum(dim=1, keepdim=True).clamp_min(1.0)
    return adj / row_sum


class CoLightEncoder(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, neighbors: List[List[int]]) -> None:
        super().__init__()
        self.pre = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.ReLU())
        self.msg = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU())
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.neighbors = neighbors
        self._adj = None

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: [B,N,O], vectorized network-level message passing.
        h = self.pre(obs)
        if self._adj is None or self._adj.device != h.device:
            self._adj = _adj_from_neighbors(self.neighbors, h.device)
        neigh = torch.einsum("ij,bjh->bih", self._adj, h)
        x = torch.cat([h, neigh], dim=-1)
        msg = self.msg(x)
        g = self.gate(x)
        return g * msg + (1.0 - g) * h


def build_colight_agent(cfg: DQNConfig, neighbors: List[List[int]]) -> BaseDQNAgent:
    return BaseDQNAgent(
        cfg=cfg,
        encoder_factory=lambda: CoLightEncoder(cfg.obs_dim, cfg.hidden_dim, neighbors),
    )
