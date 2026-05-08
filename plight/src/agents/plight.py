from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_neighbor_index(neighbors: List[List[int]], device: torch.device):
    max_k = max((len(x) for x in neighbors), default=0)
    if max_k == 0:
        idx = torch.zeros((len(neighbors), 1), dtype=torch.long, device=device)
        mask = torch.zeros((len(neighbors), 1), dtype=torch.bool, device=device)
        return idx, mask
    idx = torch.zeros((len(neighbors), max_k), dtype=torch.long, device=device)
    mask = torch.ones((len(neighbors), max_k), dtype=torch.bool, device=device)
    for i, nbs in enumerate(neighbors):
        if not nbs:
            continue
        idx[i, : len(nbs)] = torch.tensor(nbs, dtype=torch.long, device=device)
        mask[i, : len(nbs)] = False
    return idx, mask


class Encoder(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, heads: int) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.ReLU())
        self.attn = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)

    def forward(
        self,
        obs: torch.Tensor,
        neighbor_idx: torch.Tensor,
        neighbor_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.embed(obs)  # [B,N,H]
        bsz, n_agents, hdim = h.shape
        max_k = neighbor_idx.shape[1]

        self_tok = h.unsqueeze(2)  # [B,N,1,H]
        if max_k > 0:
            flat_idx = neighbor_idx.reshape(-1)
            neigh = h.index_select(1, flat_idx).reshape(bsz, n_agents, max_k, hdim)
            seq = torch.cat([self_tok, neigh], dim=2)  # [B,N,1+K,H]
            pad = torch.cat(
                [
                    torch.zeros((n_agents, 1), dtype=torch.bool, device=h.device),
                    neighbor_pad_mask,
                ],
                dim=1,
            )
        else:
            seq = self_tok
            pad = torch.zeros((n_agents, 1), dtype=torch.bool, device=h.device)

        seq = seq.reshape(bsz * n_agents, seq.shape[2], hdim)
        pad = pad.unsqueeze(0).expand(bsz, -1, -1).reshape(bsz * n_agents, -1)
        y, _ = self.attn(seq, seq, seq, key_padding_mask=pad)
        return y[:, 0, :].reshape(bsz, n_agents, hdim)


class Decoder(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int, obs_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(self, h: torch.Tensor, actions: torch.Tensor, action_dim: int) -> torch.Tensor:
        a = F.one_hot(actions.long(), num_classes=action_dim).float()
        x = torch.cat([h, a], dim=-1)
        return self.net(x)


class DuelingQ(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.v = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.a = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        v = self.v(h)
        a = self.a(h)
        return v + a - a.mean(dim=-1, keepdim=True)


class RewardHead(nn.Module):
    """Per-agent reward predictor r_hat = f(h, a). Trained by MSE against real r."""

    def __init__(self, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor, actions: torch.Tensor, action_dim: int) -> torch.Tensor:
        a = F.one_hot(actions.long(), num_classes=action_dim).float()
        x = torch.cat([h, a], dim=-1)
        return self.net(x).squeeze(-1)


class LatentDynamics(nn.Module):
    """Predicts next *latent* z_{t+1} directly from (h_t, a_t) — avoids the
    noisy 'decode-to-obs then re-encode' path. Used for:
      - latent consistency loss: ||z_hat - sg(target_encoder(o_{t+1}))||^2
      - MVE k-step rollout in latent space (Q takes latents directly).
    """

    def __init__(self, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h: torch.Tensor, actions: torch.Tensor, action_dim: int) -> torch.Tensor:
        a = F.one_hot(actions.long(), num_classes=action_dim).float()
        x = torch.cat([h, a], dim=-1)
        return self.net(x)


@dataclass
class WMConfig:
    enabled: bool = False
    mve_horizon: int = 0  # 0 = no MVE (pure 1-step bootstrap)
    reward_loss_coef: float = 0.0
    latent_consistency_coef: float = 0.0
    bc_loss_coef: float = 0.0
    bc_start_after_episode: int = 0
    bc_margin: float = 0.0
    # PRLight similarity (read by PRLightGuidePool, carried here for convenience).
    sim_horizon: int = 1
    sim_beta: float = 1.0
    # Safety: skip MVE this step if per-sample decoder err > err_ema * err_gate_mul.
    err_gate_mul: float = 2.0
    err_ema_momentum: float = 0.99
    start_after_episode: int = 2


@dataclass
class PLightConfig:
    obs_dim: int
    action_dim: int
    hidden_dim: int
    attn_heads: int
    gamma: float
    lr: float
    model_mode: str
    target_update_steps: int
    max_grad_norm: float
    device: str
    wm: WMConfig = field(default_factory=WMConfig)


class PLightAgent:
    def __init__(self, cfg: PLightConfig, neighbors: List[List[int]]) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.encoder = Encoder(cfg.obs_dim, cfg.hidden_dim, cfg.attn_heads).to(self.device)
        self.qnet = DuelingQ(cfg.hidden_dim, cfg.action_dim).to(self.device)
        self.decoder = Decoder(cfg.hidden_dim, cfg.action_dim, cfg.obs_dim).to(self.device)
        self.reward_head = RewardHead(cfg.hidden_dim, cfg.action_dim).to(self.device)
        self.latent_dyn = LatentDynamics(cfg.hidden_dim, cfg.action_dim).to(self.device)

        self.target_encoder = copy.deepcopy(self.encoder).to(self.device)
        self.target_qnet = copy.deepcopy(self.qnet).to(self.device)

        params = list(self.encoder.parameters()) + list(self.qnet.parameters())
        if cfg.model_mode.upper() == "EDQ":
            params += list(self.decoder.parameters())
        # Reward head and latent dynamics are only trained when WM is enabled,
        # but we always add them to the optimizer (losses default to 0 when disabled,
        # so they simply stay at their init values).
        params += list(self.reward_head.parameters())
        params += list(self.latent_dyn.parameters())
        self.optim = torch.optim.Adam(params, lr=cfg.lr)

        self.neighbor_idx, self.neighbor_pad_mask = _build_neighbor_index(neighbors, self.device)
        self.train_steps = 0
        self._cur_episode = 0
        # Rolling EMA of per-agent decoder error for MVE safety gating.
        self._dec_err_ema: Optional[float] = None

    def set_episode(self, ep: int) -> None:
        self._cur_episode = int(ep)

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float) -> np.ndarray:
        if np.random.rand() < epsilon:
            return np.random.randint(0, self.cfg.action_dim, size=(obs.shape[0],), dtype=np.int64)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        h = self.encoder(obs_t, self.neighbor_idx, self.neighbor_pad_mask)
        q = self.qnet(h)[0]
        return torch.argmax(q, dim=-1).cpu().numpy().astype(np.int64)

    @torch.no_grad()
    def encode_features(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        h = self.encoder(obs_t, self.neighbor_idx, self.neighbor_pad_mask)
        return h[0].cpu().numpy()

    @torch.no_grad()
    def predict_next_obs(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        act_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(0)
        h = self.encoder(obs_t, self.neighbor_idx, self.neighbor_pad_mask)
        pred = self.decoder(h, act_t, self.cfg.action_dim)
        return pred[0].cpu().numpy()

    def _mve_td_target(
        self,
        h_next: torch.Tensor,
        rewards: torch.Tensor,
        done: torch.Tensor,
        horizon: int,
        safety_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MVE target using latent-space rollout.

        y = r_0 + sum_{i=1..k} gamma^i * r_hat_i  +  gamma^{k+1} * max_a Q_target(z_k)

        Where z_0 = encoder(o_{t+1}) and z_{i+1} = latent_dyn(z_i, argmax_a Q(z_i)).
        The entire target is computed under no_grad: gradients to the world model
        come from the world-model losses (decoder MSE, reward MSE, latent
        consistency), NOT from the Q loss. `safety_mask` is a [B,N] float tensor
        in {0.0, 1.0}: positions with 0 fall back to the 1-step TD target to
        avoid polluted bootstrap when the world model is inaccurate.
        """
        gamma = self.cfg.gamma
        with torch.no_grad():
            # 1-step target (paper baseline) as fallback.
            q_target_1 = self.target_qnet(h_next).max(dim=-1).values  # [B,N]
            y_1 = rewards + (1.0 - done) * gamma * q_target_1

            if horizon <= 0:
                return y_1

            z = h_next  # z_0: real next latent (online encoder, no grad)
            cum_r = torch.zeros_like(rewards)
            discount = 1.0
            for _ in range(horizon):
                q_online = self.qnet(z)  # [B,N,A]
                a_hat = torch.argmax(q_online, dim=-1)  # [B,N]
                r_hat = self.reward_head(z, a_hat, self.cfg.action_dim)  # [B,N]
                discount *= gamma
                cum_r = cum_r + discount * r_hat
                z = self.latent_dyn(z, a_hat, self.cfg.action_dim)

            q_target_k = self.target_qnet(z).max(dim=-1).values  # [B,N]
            y_k = rewards + cum_r + (1.0 - done) * (discount * gamma) * q_target_k

        # Blend per position: safe positions use MVE target, unsafe use 1-step.
        return safety_mask * y_k + (1.0 - safety_mask) * y_1

    def _update_dec_err_ema(self, dec_err: torch.Tensor) -> float:
        """Update scalar EMA of per-sample decoder L2 reconstruction error."""
        mean_err = float(dec_err.detach().mean().item())
        if self._dec_err_ema is None:
            self._dec_err_ema = mean_err
        else:
            m = self.cfg.wm.err_ema_momentum
            self._dec_err_ema = m * self._dec_err_ema + (1.0 - m) * mean_err
        return mean_err

    def train_step(self, batch):
        guide_actions = None
        if len(batch) == 6:
            obs, actions, rewards, next_obs, done, guide_actions = batch
        else:
            obs, actions, rewards, next_obs, done = batch
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)  # [B,N,O]
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)  # [B,N]
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)  # [B,N]
        next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)  # [B,N,O]
        done = torch.as_tensor(done, dtype=torch.float32, device=self.device)  # [B,1]
        if guide_actions is not None:
            guide_actions = torch.as_tensor(
                guide_actions, dtype=torch.long, device=self.device
            )  # [B,N]

        wm = self.cfg.wm
        use_wm = wm.enabled and self._cur_episode >= wm.start_after_episode

        h = self.encoder(obs, self.neighbor_idx, self.neighbor_pad_mask)
        q_all = self.qnet(h)
        q_sa = torch.gather(q_all, dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)

        # Next latent under online encoder (for MVE rollout) and under target encoder
        # (for latent consistency supervision).
        hn = self.encoder(next_obs, self.neighbor_idx, self.neighbor_pad_mask)
        with torch.no_grad():
            hn_target = self.target_encoder(next_obs, self.neighbor_idx, self.neighbor_pad_mask)

        # --- World-model losses (no gradient from Q loss leaks here) ---
        loss_d = torch.tensor(0.0, device=self.device)
        loss_r = torch.tensor(0.0, device=self.device)
        loss_cons = torch.tensor(0.0, device=self.device)
        loss_bc = torch.tensor(0.0, device=self.device)
        dec_err_per_sample = None  # [B,N] tensor if computed
        if self.cfg.model_mode.upper() == "EDQ":
            pred_next = self.decoder(h, actions, self.cfg.action_dim)
            # Per-sample L2 for EMA gating (mean over obs_dim).
            dec_err_per_sample = ((pred_next - next_obs) ** 2).mean(dim=-1)  # [B,N]
            loss_d = F.mse_loss(pred_next, next_obs)
        if use_wm and wm.reward_loss_coef > 0:
            r_pred = self.reward_head(h, actions, self.cfg.action_dim)  # [B,N]
            loss_r = F.mse_loss(r_pred, rewards)
        if use_wm and wm.latent_consistency_coef > 0:
            z_pred = self.latent_dyn(h, actions, self.cfg.action_dim)  # [B,N,H]
            loss_cons = F.mse_loss(z_pred, hn_target)
        use_bc = (
            guide_actions is not None
            and wm.bc_loss_coef > 0
            and self._cur_episode >= wm.bc_start_after_episode
        )
        if use_bc:
            if wm.bc_margin > 0:
                q_guide = torch.gather(
                    q_all, dim=-1, index=guide_actions.unsqueeze(-1)
                ).squeeze(-1)
                guide_mask = F.one_hot(
                    guide_actions, num_classes=self.cfg.action_dim
                ).bool()
                q_other = q_all.masked_fill(guide_mask, -1e9).max(dim=-1).values
                loss_bc = F.relu(q_other + wm.bc_margin - q_guide).mean()
            else:
                loss_bc = F.cross_entropy(
                    q_all.reshape(-1, self.cfg.action_dim),
                    guide_actions.reshape(-1),
                )

        # --- Safety gating for MVE: per-sample mask ---
        if use_wm and wm.mve_horizon > 0 and dec_err_per_sample is not None:
            mean_err = self._update_dec_err_ema(dec_err_per_sample)
            del mean_err  # already stored in self._dec_err_ema
            threshold = float(self._dec_err_ema) * float(wm.err_gate_mul)
            safety_mask = (dec_err_per_sample.detach() <= threshold).float()  # [B,N]
            mve_horizon_eff = wm.mve_horizon
        else:
            safety_mask = torch.zeros_like(rewards)  # all-zero => falls back to 1-step everywhere
            mve_horizon_eff = 0

        # --- TD target ---
        y = self._mve_td_target(
            h_next=hn.detach(),  # IMPORTANT: detach to prevent Q grad from entering WM via encoder(next_obs)
            rewards=rewards,
            done=done,
            horizon=mve_horizon_eff,
            safety_mask=safety_mask,
        )
        loss_q = F.mse_loss(q_sa, y)

        loss = loss_q + loss_d
        if use_wm:
            loss = loss + wm.reward_loss_coef * loss_r + wm.latent_consistency_coef * loss_cons
        if use_bc:
            loss = loss + wm.bc_loss_coef * loss_bc

        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.encoder.parameters())
            + list(self.qnet.parameters())
            + list(self.decoder.parameters())
            + list(self.reward_head.parameters())
            + list(self.latent_dyn.parameters()),
            self.cfg.max_grad_norm,
        )
        self.optim.step()
        self.train_steps += 1

        if self.train_steps % self.cfg.target_update_steps == 0:
            self.target_encoder.load_state_dict(self.encoder.state_dict())
            self.target_qnet.load_state_dict(self.qnet.state_dict())

        mve_frac = float(safety_mask.mean().item()) if mve_horizon_eff > 0 else 0.0
        return {
            "loss": float(loss.item()),
            "loss_q": float(loss_q.item()),
            "loss_d": float(loss_d.item()),
            "loss_r": float(loss_r.item()),
            "loss_cons": float(loss_cons.item()),
            "loss_bc": float(loss_bc.item()),
            "mve_horizon_used": int(mve_horizon_eff),
            "mve_safe_frac": mve_frac,
            "dec_err_ema": float(self._dec_err_ema) if self._dec_err_ema is not None else 0.0,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "qnet": self.qnet.state_dict(),
                "decoder": self.decoder.state_dict(),
                "reward_head": self.reward_head.state_dict(),
                "latent_dyn": self.latent_dyn.state_dict(),
                "target_encoder": self.target_encoder.state_dict(),
                "target_qnet": self.target_qnet.state_dict(),
                "optim": self.optim.state_dict(),
                "train_steps": self.train_steps,
                "dec_err_ema": self._dec_err_ema,
                "cfg": {
                    k: v for k, v in self.cfg.__dict__.items() if k != "wm"
                },
                "wm_cfg": self.cfg.wm.__dict__ if hasattr(self.cfg.wm, "__dict__") else None,
            },
            path,
        )

    def load(self, path: Path, strict: bool = True) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.encoder.load_state_dict(ckpt["encoder"], strict=strict)
        self.qnet.load_state_dict(ckpt["qnet"], strict=strict)
        self.decoder.load_state_dict(ckpt["decoder"], strict=strict)
        # Optional WM components (missing in legacy checkpoints).
        if "reward_head" in ckpt:
            self.reward_head.load_state_dict(ckpt["reward_head"], strict=strict)
        if "latent_dyn" in ckpt:
            self.latent_dyn.load_state_dict(ckpt["latent_dyn"], strict=strict)
        self.target_encoder.load_state_dict(ckpt["target_encoder"], strict=strict)
        self.target_qnet.load_state_dict(ckpt["target_qnet"], strict=strict)
        if "optim" in ckpt:
            try:
                self.optim.load_state_dict(ckpt["optim"])
            except (ValueError, KeyError):
                # Optimizer shape may differ when WM modules are freshly added.
                pass
        self.train_steps = int(ckpt.get("train_steps", 0))
        self._dec_err_ema = ckpt.get("dec_err_ema", None)
