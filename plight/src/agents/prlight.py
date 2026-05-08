from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from typing import Deque, List

import numpy as np
import torch
import torch.nn.functional as F

from src.agents.plight import PLightAgent


@dataclass
class PRLightConfig:
    lambda_decay: float
    random_action_prob: float
    similarity_window_steps: int
    sim_horizon: int = 1
    sim_beta: float = 1.0
    similarity_mode: str = "learned"


def _average_encoder(sources: List[PLightAgent], target: PLightAgent):
    if not sources:
        return copy.deepcopy(target.encoder).eval()
    avg_encoder = copy.deepcopy(sources[0].encoder).eval()
    with torch.no_grad():
        avg_state = avg_encoder.state_dict()
        for k in avg_state:
            parts = [s.encoder.state_dict()[k].float() for s in sources]
            avg_state[k] = torch.stack(parts, dim=0).mean(dim=0)
        avg_encoder.load_state_dict(avg_state)
    return avg_encoder


class PRLightGuidePool:
    def __init__(
        self,
        source_agents: List[PLightAgent],
        target_agent: PLightAgent,
        cfg: PRLightConfig,
    ) -> None:
        self.sources = source_agents
        self.target = target_agent
        self.pool = self.sources + [self.target]
        self.cfg = cfg
        self.avg_encoder = _average_encoder(self.sources, self.target).to(self.target.device)
        self.avg_encoder.eval()
        self._history = [[] for _ in self.pool]
        # Sliding window of (obs, action, next_obs) for k-step similarity.
        # Length kept = sim_horizon (we need that many future obs to roll against).
        self._traj_buf: Deque = deque(maxlen=max(cfg.sim_horizon + 1, 2))
        self._guide_ids: np.ndarray | None = None

    @torch.no_grad()
    def _feature_distance_kstep(
        self,
        agent: PLightAgent,
        obs_seq: List[np.ndarray],
        actions_seq: List[np.ndarray],
    ) -> np.ndarray:
        """k-step world-model similarity.

        Given obs_seq = [o_t, o_{t+1}, ..., o_{t+k}] and actions_seq =
        [a_t, ..., a_{t+k-1}], closed-loop roll the agent's own world model
        (encoder + decoder) forward k steps from o_t, then measure the weighted
        L2 distance in the avg_encoder latent space against the real observations.

        When k=1 this exactly reproduces the paper's single-step similarity.
        """
        horizon = len(actions_seq)
        beta = self.cfg.sim_beta
        device = self.target.device
        action_dim = agent.cfg.action_dim

        o_hat = torch.as_tensor(obs_seq[0], dtype=torch.float32, device=device).unsqueeze(0)
        n_agents = o_hat.shape[1]
        cum = np.zeros(n_agents, dtype=np.float32)

        for j in range(horizon):
            a = torch.as_tensor(actions_seq[j], dtype=torch.long, device=device).unsqueeze(0)
            h = agent.encoder(o_hat, agent.neighbor_idx, agent.neighbor_pad_mask)
            o_hat = agent.decoder(h, a, action_dim)
            pred_feat = self.avg_encoder(o_hat, agent.neighbor_idx, agent.neighbor_pad_mask)[0]
            true_obs = torch.as_tensor(obs_seq[j + 1], dtype=torch.float32, device=device).unsqueeze(0)
            true_feat = self.avg_encoder(true_obs, agent.neighbor_idx, agent.neighbor_pad_mask)[0]
            step_dist = torch.linalg.norm(pred_feat - true_feat, dim=-1).cpu().numpy()  # [N]
            cum = cum + (beta ** j) * step_dist
        return cum

    @torch.no_grad()
    def _feature_distance(
        self,
        agent: PLightAgent,
        obs: np.ndarray,
        actions: np.ndarray,
        next_obs: np.ndarray,
    ) -> np.ndarray:
        """1-step baseline similarity (paper formulation). Kept for sim_horizon=1."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.target.device).unsqueeze(0)
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.target.device).unsqueeze(0)
        act_t = torch.as_tensor(actions, dtype=torch.long, device=self.target.device).unsqueeze(0)

        pred_next = agent.decoder(
            agent.encoder(obs_t, agent.neighbor_idx, agent.neighbor_pad_mask),
            act_t,
            agent.cfg.action_dim,
        )
        pred_feat = self.avg_encoder(pred_next, agent.neighbor_idx, agent.neighbor_pad_mask)[0]
        true_feat = self.avg_encoder(next_obs_t, agent.neighbor_idx, agent.neighbor_pad_mask)[0]
        dist = torch.linalg.norm(pred_feat - true_feat, dim=-1)
        return dist.cpu().numpy()

    def update_similarity_window(self, obs, actions, next_obs) -> None:
        horizon = max(1, int(self.cfg.sim_horizon))
        if str(self.cfg.similarity_mode).lower() == "random":
            for h in self._history:
                h.append(np.random.random(np.asarray(obs).shape[0]).astype(np.float32))
                if len(h) > self.cfg.similarity_window_steps:
                    h.pop(0)
            return

        self._traj_buf.append((np.asarray(obs), np.asarray(actions), np.asarray(next_obs)))
        # We need horizon+1 consecutive obs to compute a k-step distance.
        if horizon == 1:
            # Single-step path (paper original).
            for i, ag in enumerate(self.pool):
                d = self._feature_distance(ag, obs, actions, next_obs)
                self._history[i].append(d)
                if len(self._history[i]) > self.cfg.similarity_window_steps:
                    self._history[i].pop(0)
            return

        if len(self._traj_buf) < horizon:
            return  # not enough history yet

        # Assemble obs_seq of length horizon+1 and actions_seq of length horizon
        # from the last `horizon` transitions in the buffer.
        traj = list(self._traj_buf)[-horizon:]
        obs_seq = [traj[0][0]] + [t[2] for t in traj]  # [o_{t0}, o_{t0+1}, ..., o_{t0+k}]
        actions_seq = [t[1] for t in traj]

        for i, ag in enumerate(self.pool):
            d = self._feature_distance_kstep(ag, obs_seq, actions_seq)
            self._history[i].append(d)
            if len(self._history[i]) > self.cfg.similarity_window_steps:
                self._history[i].pop(0)

    def sample_guides(self, n_agents: int) -> np.ndarray:
        if any(len(h) == 0 for h in self._history):
            return np.random.randint(0, len(self.pool), size=n_agents)

        histories = np.stack([np.stack(h, axis=0) for h in self._history], axis=0)  # [K,T,N]
        t = histories.shape[1]
        discounts = np.power(
            float(self.cfg.lambda_decay),
            np.arange(t - 1, -1, -1, dtype=np.float32),
        )[None, :, None]
        scores = -(histories * discounts).sum(axis=1)  # [K,N]
        probs = F.softmax(torch.as_tensor(scores, dtype=torch.float32), dim=0).transpose(0, 1)
        return torch.multinomial(probs, num_samples=1).squeeze(1).cpu().numpy().astype(np.int64)

    @torch.no_grad()
    def act_with_guides(self, obs: np.ndarray, guide_ids: np.ndarray) -> np.ndarray:
        n_agents = obs.shape[0]
        actions = np.zeros(n_agents, dtype=np.int64)
        for guide_idx, ag in enumerate(self.pool):
            idx = np.where(guide_ids == guide_idx)[0]
            if idx.size == 0:
                continue
            # One full-network forward per selected guide, then gather only
            # intersections assigned to that guide. This avoids N repeated
            # forward passes on large networks.
            full_actions = ag.act(obs, epsilon=0.0)
            actions[idx] = full_actions[idx]
        random_mask = np.random.rand(n_agents) < self.cfg.random_action_prob
        if random_mask.any():
            actions[random_mask] = np.random.randint(
                0, self.target.cfg.action_dim, size=int(random_mask.sum())
            )
        return actions

    def sample_guide_actions(self, obs: np.ndarray, epsilon: float) -> np.ndarray:
        self._guide_ids = self.sample_guides(obs.shape[0])
        return self.act_with_guides(obs, self._guide_ids)
