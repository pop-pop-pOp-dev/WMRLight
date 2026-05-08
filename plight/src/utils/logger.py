from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict

from torch.utils.tensorboard import SummaryWriter


class RunLogger:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.tb = SummaryWriter(log_dir=str(self.run_dir / "tb"))
        self.csv_path = self.run_dir / "metrics.csv"
        self._csv_file = self.csv_path.open("w", encoding="utf-8", newline="")
        self._csv_writer = None

    def log_episode(self, episode: int, values: Dict[str, float]) -> None:
        for k, v in values.items():
            self.tb.add_scalar(k, v, episode)
        row = {"episode": episode}
        row.update(values)
        if self._csv_writer is None:
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=list(row.keys()))
            self._csv_writer.writeheader()
        self._csv_writer.writerow(row)
        self._csv_file.flush()

    def save_summary(self, summary: Dict[str, float]) -> None:
        with (self.run_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    def close(self) -> None:
        self.tb.close()
        self._csv_file.close()
