from __future__ import annotations

from pathlib import Path

import numpy as np


class MaxPressureAgent:
    """Rule-based pressure controller using the observation queue channels.

    The environment exposes a phase-to-lane mask inferred from road geometry.
    For each intersection we choose the logical phase with the largest queued
    demand among lanes served by that phase. This keeps MaxPressure inside the
    same four-phase action interface as the learned controllers.
    """

    def __init__(self, phase_lane_mask: np.ndarray) -> None:
        self.phase_lane_mask = np.asarray(phase_lane_mask, dtype=np.float32)
        self.action_dim = self.phase_lane_mask.shape[1]

    def act(self, obs: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
        queues = np.asarray(obs, dtype=np.float32)[..., 4:]
        pressure = np.einsum("nl,nal->na", queues, self.phase_lane_mask)
        if epsilon > 0.0:
            explore = np.random.rand(pressure.shape[0]) < epsilon
            random_actions = np.random.randint(0, self.action_dim, size=pressure.shape[0])
            greedy_actions = np.argmax(pressure, axis=-1)
            return np.where(explore, random_actions, greedy_actions).astype(np.int64)
        return np.argmax(pressure, axis=-1).astype(np.int64)

    def train_step(self, batch):
        return {"loss": 0.0}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("rule_based=maxpressure\n", encoding="utf-8")
