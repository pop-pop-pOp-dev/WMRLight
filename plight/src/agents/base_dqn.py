from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DuelingHead(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.v = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.a = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.v(x)
        a = self.a(x)
        return v + a - a.mean(dim=-1, keepdim=True)


@dataclass
class DQNConfig:
    obs_dim: int
    action_dim: int
    hidden_dim: int
    gamma: float
    lr: float
    target_update_steps: int
    max_grad_norm: float
    device: str


class BaseDQNAgent:
    def __init__(self, cfg: DQNConfig, encoder_factory: Callable[[], nn.Module]) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.encoder = encoder_factory().to(self.device)
        self.qnet = DuelingHead(cfg.hidden_dim, cfg.action_dim).to(self.device)
        self.target_encoder = copy.deepcopy(self.encoder).to(self.device)
        self.target_qnet = copy.deepcopy(self.qnet).to(self.device)
        self.optim = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.qnet.parameters()), lr=cfg.lr
        )
        self.train_steps = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float) -> np.ndarray:
        if np.random.rand() < epsilon:
            return np.random.randint(0, self.cfg.action_dim, size=(obs.shape[0],), dtype=np.int64)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        h = self.encoder(obs_t)
        q = self.qnet(h)[0]
        return torch.argmax(q, dim=-1).cpu().numpy().astype(np.int64)

    def train_step(self, batch):
        obs, actions, rewards, next_obs, done = batch
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        done = torch.as_tensor(done, dtype=torch.float32, device=self.device)

        h = self.encoder(obs)
        q = self.qnet(h)
        q_sa = torch.gather(q, -1, actions.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            hn = self.target_encoder(next_obs)
            qn = self.target_qnet(hn).max(dim=-1).values
            y = rewards + (1.0 - done) * self.cfg.gamma * qn

        loss = F.mse_loss(q_sa, y)
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.encoder.parameters()) + list(self.qnet.parameters()),
            self.cfg.max_grad_norm,
        )
        self.optim.step()

        self.train_steps += 1
        if self.train_steps % self.cfg.target_update_steps == 0:
            self.target_encoder.load_state_dict(self.encoder.state_dict())
            self.target_qnet.load_state_dict(self.qnet.state_dict())
        return {"loss": float(loss.item())}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "qnet": self.qnet.state_dict(),
                "target_encoder": self.target_encoder.state_dict(),
                "target_qnet": self.target_qnet.state_dict(),
                "optim": self.optim.state_dict(),
                "train_steps": self.train_steps,
                "cfg": self.cfg.__dict__,
            },
            path,
        )
