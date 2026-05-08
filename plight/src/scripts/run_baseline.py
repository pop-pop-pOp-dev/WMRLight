from __future__ import annotations

import argparse
from pathlib import Path

from src.agents.attendlight import build_attendlight_agent
from src.agents.attentionlight import build_attentionlight_agent
from src.agents.base_dqn import DQNConfig
from src.agents.colight import build_colight_agent
from src.agents.frap import build_frap_agent
from src.agents.iql import build_iql_agent
from src.agents.maxpressure import MaxPressureAgent
from src.agents.mplight import build_mplight_agent
from src.agents.plight import PLightAgent, PLightConfig
from src.scripts.train_common import build_env, build_wm_config, run_train_loop
from src.utils.common import load_yaml, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "colight",
            "mplight",
            "attendlight",
            "attentionlight",
            "frap",
            "iql",
            "maxpressure",
            "plight",
        ],
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--cfg_root", type=Path, default=Path("data/cfg"))
    parser.add_argument("--log_root", type=Path, default=Path("logs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval_dataset", type=str, default=None)
    parser.add_argument("--eval_seed", type=int, default=None)
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Optional custom run directory name under log_root.",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(args.seed)

    run_name = args.run_name or f"{args.method}_{args.dataset}_seed{args.seed}"
    env = build_env(
        args.data_root,
        args.cfg_root,
        args.dataset,
        cfg["env"],
        args.seed,
        cfg_name=f"{run_name}_train",
    )
    eval_env = None
    if args.eval_dataset is not None:
        eval_env = build_env(
            args.data_root,
            args.cfg_root,
            args.eval_dataset,
            cfg["env"],
            args.eval_seed if args.eval_seed is not None else args.seed,
            cfg_name=f"{run_name}_eval",
        )
    train_cfg = cfg["train"]

    run_dir = args.log_root / run_name
    ckpt = run_dir / "model.pt"

    if args.method == "maxpressure":
        agent = MaxPressureAgent(env.get_phase_lane_mask())
    elif args.method == "plight":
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
    else:
        dqn_cfg = DQNConfig(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            hidden_dim=int(cfg["model"]["hidden_dim"]),
            gamma=float(train_cfg["gamma"]),
            lr=float(train_cfg["lr"]),
            target_update_steps=int(train_cfg["target_update_steps"]),
            max_grad_norm=float(train_cfg["max_grad_norm"]),
            device=str(cfg["device"]),
        )
        if args.method == "colight":
            agent = build_colight_agent(dqn_cfg, env.get_neighbor_indices())
        elif args.method == "frap":
            agent = build_frap_agent(dqn_cfg)
        elif args.method == "iql":
            agent = build_iql_agent(dqn_cfg)
        elif args.method == "mplight":
            agent = build_mplight_agent(dqn_cfg)
        elif args.method == "attendlight":
            agent = build_attendlight_agent(dqn_cfg)
        else:
            agent = build_attentionlight_agent(dqn_cfg)

    summary = run_train_loop(
        env=env,
        agent=agent,
        run_dir=run_dir,
        train_cfg=train_cfg,
        save_path=ckpt,
        eval_env=eval_env,
    )
    print(summary)


if __name__ == "__main__":
    main()
