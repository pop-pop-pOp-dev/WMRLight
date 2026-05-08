from __future__ import annotations

import argparse
from pathlib import Path

from src.agents.plight import PLightAgent, PLightConfig
from src.scripts.train_common import build_env, build_wm_config, run_train_loop
from src.utils.common import load_yaml, set_seed


def train_one(dataset: str, cfg: dict, args) -> None:
    env = build_env(
        args.data_root,
        args.cfg_root,
        dataset,
        cfg["env"],
        args.seed,
        cfg_name=f"pretrain_{dataset}_seed{args.seed}",
    )
    train_cfg = cfg["train"]
    agent = PLightAgent(
        PLightConfig(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            hidden_dim=int(cfg["model"]["hidden_dim"]),
            attn_heads=int(cfg["model"]["attn_heads"]),
            gamma=float(train_cfg["gamma"]),
            lr=float(train_cfg["lr"]),
            model_mode=str(cfg["model"]["model_mode"]),
            target_update_steps=int(train_cfg["target_update_steps"]),
            max_grad_norm=float(train_cfg["max_grad_norm"]),
            device=str(cfg["device"]),
            wm=build_wm_config(cfg),
        ),
        neighbors=env.get_neighbor_indices(),
    )
    run_dir = args.log_root / "pretrain" / f"plight_{dataset}_seed{args.seed}"
    ckpt = args.log_root / "pretrained" / f"plight_{dataset}_seed{args.seed}.pt"
    run_train_loop(env, agent, run_dir, train_cfg, save_path=ckpt, save_best=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=["jn1", "jn2", "hz1", "hz2", "hz4"])
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--cfg_root", type=Path, default=Path("data/cfg"))
    parser.add_argument("--log_root", type=Path, default=Path("logs"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(args.seed)
    for dataset in args.datasets:
        train_one(dataset, cfg, args)


if __name__ == "__main__":
    main()
