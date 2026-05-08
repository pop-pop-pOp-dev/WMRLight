from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np


@dataclass
class Transition:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    done: bool
    guide_actions: np.ndarray | None = None


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self._buf: Deque[Transition] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._buf)

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
        guide_actions: np.ndarray | None = None,
    ) -> None:
        self._buf.append(
            Transition(
                obs=np.asarray(obs, dtype=np.float32),
                actions=np.asarray(actions, dtype=np.int64),
                rewards=np.asarray(rewards, dtype=np.float32),
                next_obs=np.asarray(next_obs, dtype=np.float32),
                done=bool(done),
                guide_actions=(
                    None
                    if guide_actions is None
                    else np.asarray(guide_actions, dtype=np.int64)
                ),
            )
        )

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        batch: List[Transition] = random.sample(self._buf, batch_size)
        obs = np.stack([b.obs for b in batch], axis=0)  # [B,N,O]
        actions = np.stack([b.actions for b in batch], axis=0)  # [B,N]
        rewards = np.stack([b.rewards for b in batch], axis=0)  # [B,N]
        next_obs = np.stack([b.next_obs for b in batch], axis=0)  # [B,N,O]
        done = np.asarray([b.done for b in batch], dtype=np.float32)[:, None]
        if any(b.guide_actions is not None for b in batch):
            guide_actions = np.stack(
                [
                    b.actions if b.guide_actions is None else b.guide_actions
                    for b in batch
                ],
                axis=0,
            )
            return obs, actions, rewards, next_obs, done, guide_actions
        return obs, actions, rewards, next_obs, done
