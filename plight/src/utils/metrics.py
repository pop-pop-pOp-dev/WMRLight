from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class EpisodeMetrics:
    avg_travel_time: float
    throughput: float
    avg_queue_length: float
    mean_reward: float


@dataclass
class MetricTracker:
    episodes: List[EpisodeMetrics] = field(default_factory=list)

    def add(self, m: EpisodeMetrics) -> None:
        self.episodes.append(m)

    def as_dict(self):
        mtt_curve = np.asarray([x.avg_travel_time for x in self.episodes], dtype=np.float64)
        mth_curve = np.asarray([x.throughput for x in self.episodes], dtype=np.float64)
        mq_curve = np.asarray([x.avg_queue_length for x in self.episodes], dtype=np.float64)
        reward_curve = np.asarray([x.mean_reward for x in self.episodes], dtype=np.float64)

        ar = float(np.trapz(mtt_curve)) * 1e-5
        pe = float(mtt_curve[2]) if len(mtt_curve) >= 3 else float(mtt_curve[-1])
        return {
            "mtt": float(mtt_curve[-1]),
            "mth": float(mth_curve[-1]),
            "mq": float(mq_curve[-1]),
            "ar": ar,
            "pe": pe,
            "episodes": len(self.episodes),
            "reward_final": float(reward_curve[-1]),
        }
