from __future__ import annotations

import argparse
import copy
from pathlib import Path

from src.agents.plight import PLightAgent, PLightConfig
from src.scripts.train_common import build_env, run_train_loop
from src.utils.common import load_yaml, set_seed


def run_mode(mode: str, dataset: str, cfg: dict, args) -> None:
    local_cfg = copy.deepcopy(cfg)
    local_cfg["model"]["model_mode"] = mode
    env = build_env(args.data_root, args.cfg_root, dataset, local_cfg["env"], args.seed)
    tcfg = local_cfg["train"]
    agent = PLightAgent(
        PLightConfig(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            hidden_dim=int(local_cfg["model"]["hidden_dim"]),
            attn_heads=int(local_cfg["model"]["attn_heads"]),
            gamma=float(tcfg["gamma"]),
            lr=float(tcfg["lr"]),
            model_mode=mode,
            target_update_steps=int(tcfg["target_update_steps"]),
            max_grad_norm=float(tcfg["max_grad_norm"]),
            device=str(local_cfg["device"]),
        ),
        neighbors=env.get_neighbor_indices(),
    )
    run_dir = args.log_root / f"ablation_{mode.lower()}_{dataset}_seed{args.seed}"
    run_train_loop(env, agent, run_dir, tcfg, save_path=run_dir / "model.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=["jn3", "hz3", "newyork"])
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--cfg_root", type=Path, default=Path("data/cfg"))
    parser.add_argument("--log_root", type=Path, default=Path("logs"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(args.seed)
    for d in args.datasets:
        run_mode("EDQ", d, cfg, args)
        run_mode("EQ", d, cfg, args)


if __name__ == "__main__":
    main()
