from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from src.agents.plight import PLightAgent, PLightConfig
from src.agents.prlight import PRLightConfig, PRLightGuidePool
from src.scripts.train_common import build_env, build_wm_config, run_eval_loop
from src.utils.common import load_yaml, set_seed
from src.utils.logger import RunLogger
from src.utils.metrics import EpisodeMetrics, MetricTracker
from src.utils.replay import ReplayBuffer


# Scale-adaptive defaults. The v3 ablation on the 196-intersection ``newyork``
# target showed that a fixed coef set tuned on dense Asian arterials over-
# regularizes large sparse grids: the BC loss pulls the policy toward an
# OOD teacher and the world-model losses inject noise on long horizons.
# These bands lower the teacher / WM pressure as the network gets bigger.
SCALE_ADAPTIVE_BANDS: tuple[tuple[int, dict], ...] = (
    (20, {"bc_loss_coef": 0.5, "reward_loss_coef": 0.10, "latent_consistency_coef": 0.10, "bc_start_after_episode": 0}),
    (60, {"bc_loss_coef": 0.3, "reward_loss_coef": 0.10, "latent_consistency_coef": 0.10, "bc_start_after_episode": 1}),
    (10**9, {"bc_loss_coef": 0.0, "reward_loss_coef": 0.05, "latent_consistency_coef": 0.05, "bc_start_after_episode": 2}),
)


def _adaptive_defaults(num_agents: int) -> dict:
    for upper, params in SCALE_ADAPTIVE_BANDS:
        if num_agents < upper:
            return dict(params)
    return dict(SCALE_ADAPTIVE_BANDS[-1][1])


# Topology-aligned teacher preference. ``source_ckpts`` are reordered so that
# checkpoints whose dataset name belongs to the target's family come first;
# this matches the v3 ablation finding that a self-aligned guide gave the
# largest single-factor improvement on NYC targets.
TOPOLOGY_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nyc", ("ny16x3", "newyork")),
    ("jinan", ("jn1", "jn2", "jn3")),
    ("hangzhou", ("hz1", "hz2", "hz3", "hz4", "hz4x4_real", "hzbig")),
    ("nanchang", ("nc24",)),
    ("libsignal", ("lsr10x10",)),
)


def _ckpt_dataset(ckpt: str) -> str | None:
    m = re.search(r"plight_([A-Za-z0-9_]+?)_seed", ckpt)
    return m.group(1) if m else None


def _family_of(name: str | None) -> str | None:
    if not name:
        return None
    for family, members in TOPOLOGY_FAMILIES:
        if name in members:
            return family
    return None


def reorder_source_ckpts(source_ckpts: list[str], target_dataset: str) -> list[str]:
    target_family = _family_of(target_dataset)
    if not target_family:
        return list(source_ckpts)
    aligned, other = [], []
    for c in source_ckpts:
        if _family_of(_ckpt_dataset(c)) == target_family:
            aligned.append(c)
        else:
            other.append(c)
    return aligned + other


def best_converged_init_idx(source_ckpts: list[str]) -> int:
    """Pick the source ckpt with the lowest pretrain MTT for weight init.

    Reads ``best_meta.json`` (written by :mod:`run_v4_pretrain`) sitting next
    to each ckpt. The v4 first sprint showed that initializing the target
    from a topology-aligned but under-converged ckpt (e.g. ny16x3 self-init
    at MTT=433) traps the agent worse than initializing from a fully
    converged cross-topology ckpt (e.g. jn1 at MTT=249); the per-agent
    encoder/Q heads transfer fine across topologies because intersection
    obs/action shapes are constant. Topology alignment still benefits the
    *guide pool* (distillation), which is handled by ``reorder_source_ckpts``.
    """
    best_idx = 0
    best_mtt = float("inf")
    for i, ckpt in enumerate(source_ckpts):
        meta = Path(ckpt).parent / "best_meta.json"
        if not meta.exists():
            continue
        try:
            mtt = float(json.loads(meta.read_text())["final_mtt"])
        except Exception:
            continue
        if mtt < best_mtt:
            best_mtt = mtt
            best_idx = i
    return best_idx


def build_plight(env, cfg) -> PLightAgent:
    tcfg = cfg["train"]
    return PLightAgent(
        PLightConfig(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            hidden_dim=int(cfg["model"]["hidden_dim"]),
            attn_heads=int(cfg["model"]["attn_heads"]),
            gamma=float(tcfg["gamma"]),
            lr=float(tcfg["lr"]),
            model_mode=str(cfg["model"]["model_mode"]),
            target_update_steps=int(tcfg["target_update_steps"]),
            max_grad_norm=float(tcfg["max_grad_norm"]),
            device=str(cfg["device"]),
            wm=build_wm_config(cfg),
        ),
        neighbors=env.get_neighbor_indices(),
    )


def initialize_target_from_pool(
    target_agent: PLightAgent,
    source_agents: list[PLightAgent],
    source_ckpts: list[str],
    init_seed: int,
    init_source_idx: int | None = None,
) -> tuple[int, str]:
    if not source_agents:
        raise ValueError("--init_from_pool requires at least one source checkpoint")

    if init_source_idx is None:
        rng = np.random.default_rng(init_seed)
        source_idx = int(rng.integers(0, len(source_agents)))
    else:
        source_idx = int(init_source_idx)
        if source_idx < 0 or source_idx >= len(source_agents):
            raise ValueError(
                f"--init_source_idx must be in [0, {len(source_agents) - 1}], got {source_idx}"
            )
    source = source_agents[source_idx]

    target_agent.encoder.load_state_dict(source.encoder.state_dict())
    target_agent.decoder.load_state_dict(source.decoder.state_dict())
    target_agent.qnet.load_state_dict(source.qnet.state_dict())
    target_agent.reward_head.load_state_dict(source.reward_head.state_dict())
    target_agent.latent_dyn.load_state_dict(source.latent_dyn.state_dict())
    target_agent.target_encoder.load_state_dict(source.encoder.state_dict())
    target_agent.target_qnet.load_state_dict(source.qnet.state_dict())
    target_agent.train_steps = 0
    target_agent._dec_err_ema = None
    return source_idx, str(source_ckpts[source_idx])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--source_ckpts", nargs="+", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--cfg_root", type=Path, default=Path("data/cfg"))
    parser.add_argument("--log_root", type=Path, default=Path("logs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval_dataset", type=str, default=None)
    parser.add_argument("--eval_seed", type=int, default=None)
    parser.add_argument("--run_name", type=str, default=None,
                        help="Optional custom run directory name under log_root; defaults to prlight_<dataset>_seed<seed>")
    parser.add_argument(
        "--init_from_pool",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Initialize target agent from a randomly selected source policy, matching PRLight Algorithm 2.",
    )
    parser.add_argument(
        "--init_seed",
        type=int,
        default=None,
        help="Seed used only for selecting the initial source policy. Defaults to --seed.",
    )
    parser.add_argument(
        "--init_source_idx",
        type=int,
        default=None,
        help="Deterministically initialize from this source checkpoint index. Overrides --init_seed.",
    )
    parser.add_argument("--sim_horizon", type=int, default=None)
    parser.add_argument("--sim_beta", type=float, default=None)
    parser.add_argument("--similarity_mode", type=str, default=None)
    parser.add_argument("--random_action_prob", type=float, default=None)
    parser.add_argument("--similarity_window_steps", type=int, default=None)
    parser.add_argument("--lambda_decay", type=float, default=None)
    parser.add_argument("--wm_mve_horizon", type=int, default=None)
    parser.add_argument("--wm_reward_loss_coef", type=float, default=None)
    parser.add_argument("--wm_latent_consistency_coef", type=float, default=None)
    parser.add_argument("--wm_bc_loss_coef", type=float, default=None)
    parser.add_argument("--wm_bc_margin", type=float, default=None)
    parser.add_argument("--wm_bc_start_after_episode", type=int, default=None)
    parser.add_argument(
        "--scale_adaptive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scale WM/BC coefs by env.num_agents (small=full, large=BC off, WM down). "
             "Explicit --wm_* CLI args still take precedence over the adaptive defaults.",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(args.seed)
    run_name = args.run_name or f"prlight_{args.dataset}_seed{args.seed}"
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

    wm_override_cfg = cfg.setdefault("wm", {})
    adaptive_band = _adaptive_defaults(env.num_agents) if args.scale_adaptive else {}
    for key, value in adaptive_band.items():
        wm_override_cfg[key] = value
    if args.wm_mve_horizon is not None:
        wm_override_cfg["mve_horizon"] = int(args.wm_mve_horizon)
    if args.wm_reward_loss_coef is not None:
        wm_override_cfg["reward_loss_coef"] = float(args.wm_reward_loss_coef)
    if args.wm_latent_consistency_coef is not None:
        wm_override_cfg["latent_consistency_coef"] = float(args.wm_latent_consistency_coef)
    if args.wm_bc_loss_coef is not None:
        wm_override_cfg["bc_loss_coef"] = float(args.wm_bc_loss_coef)
    if args.wm_bc_margin is not None:
        wm_override_cfg["bc_margin"] = float(args.wm_bc_margin)
    if args.wm_bc_start_after_episode is not None:
        wm_override_cfg["bc_start_after_episode"] = int(args.wm_bc_start_after_episode)
    print(
        f"[prlight] target={args.dataset} num_agents={env.num_agents} "
        f"scale_adaptive={args.scale_adaptive} adaptive_band={adaptive_band} "
        f"final_wm={{'bc_loss_coef': {wm_override_cfg.get('bc_loss_coef')}, "
        f"'reward_loss_coef': {wm_override_cfg.get('reward_loss_coef')}, "
        f"'latent_consistency_coef': {wm_override_cfg.get('latent_consistency_coef')}, "
        f"'bc_start_after_episode': {wm_override_cfg.get('bc_start_after_episode')}}}",
        flush=True,
    )

    ordered_ckpts = reorder_source_ckpts(list(args.source_ckpts), args.dataset)
    if ordered_ckpts != list(args.source_ckpts):
        print(
            f"[prlight] reordered source_ckpts: aligned-first by topology family for {args.dataset}\n"
            f"  before: {[Path(c).parent.name for c in args.source_ckpts]}\n"
            f"  after:  {[Path(c).parent.name for c in ordered_ckpts]}",
            flush=True,
        )
    source_agents = []
    for ckpt in ordered_ckpts:
        ag = build_plight(env, cfg)
        ag.load(Path(ckpt), strict=False)
        source_agents.append(ag)

    target_agent = build_plight(env, cfg)
    init_source_idx = -1
    init_source_ckpt = ""
    if args.init_from_pool:
        chosen_idx = args.init_source_idx
        if chosen_idx is None:
            chosen_idx = best_converged_init_idx(ordered_ckpts)
            print(
                f"[prlight] init_source_idx auto-picked = {chosen_idx} "
                f"(best-converged: {Path(ordered_ckpts[chosen_idx]).parent.name})",
                flush=True,
            )
        init_source_idx, init_source_ckpt = initialize_target_from_pool(
            target_agent=target_agent,
            source_agents=source_agents,
            source_ckpts=list(ordered_ckpts),
            init_seed=args.seed if args.init_seed is None else args.init_seed,
            init_source_idx=chosen_idx,
        )

    transfer_cfg = cfg["transfer"]
    wm_cfg = cfg.get("wm", {})
    lambda_decay = (
        float(args.lambda_decay)
        if args.lambda_decay is not None
        else float(transfer_cfg["lambda_decay"])
    )
    random_action_prob = (
        float(args.random_action_prob)
        if args.random_action_prob is not None
        else float(transfer_cfg["random_action_prob"])
    )
    similarity_window_steps = (
        int(args.similarity_window_steps)
        if args.similarity_window_steps is not None
        else int(transfer_cfg["similarity_window_steps"])
    )
    sim_horizon = int(args.sim_horizon) if args.sim_horizon is not None else int(wm_cfg.get("sim_horizon", 1))
    sim_beta = float(args.sim_beta) if args.sim_beta is not None else float(wm_cfg.get("sim_beta", 1.0))
    similarity_mode = (
        str(args.similarity_mode)
        if args.similarity_mode is not None
        else str(wm_cfg.get("similarity_mode", "learned"))
    )

    pool = PRLightGuidePool(
        source_agents=source_agents,
        target_agent=target_agent,
        cfg=PRLightConfig(
            lambda_decay=lambda_decay,
            random_action_prob=random_action_prob,
            similarity_window_steps=similarity_window_steps,
            sim_horizon=sim_horizon,
            sim_beta=sim_beta,
            similarity_mode=similarity_mode,
        ),
    )

    train_cfg = cfg["train"]
    replay = ReplayBuffer(int(train_cfg["replay_size"]))
    train_every = int(train_cfg.get("train_every", 1))
    run_dir = args.log_root / run_name
    ckpt = run_dir / "model.pt"
    logger = RunLogger(run_dir)
    tracker = MetricTracker()

    for ep in range(int(train_cfg["episodes"])):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        ep_q = 0.0
        ep_steps = 0
        target_agent.set_episode(ep)
        guide_ids = pool.sample_guides(env.num_agents)
        guide_refresh = similarity_window_steps

        while not done:
            if ep_steps > 0 and ep_steps % guide_refresh == 0:
                guide_ids = pool.sample_guides(env.num_agents)
            actions = pool.act_with_guides(obs, guide_ids)
            next_obs, rewards, done, info = env.step(actions)
            pool.update_similarity_window(obs, actions, next_obs)
            replay.add(obs, actions, rewards, next_obs, done, guide_actions=actions)
            obs = next_obs
            ep_reward += float(rewards.mean())
            ep_q += float(-rewards.mean())
            ep_steps += 1

            if len(replay) >= int(train_cfg["warmup_size"]) and (ep_steps % train_every == 0):
                batch = replay.sample(int(train_cfg["batch_size"]))
                target_agent.train_step(batch)

        m = EpisodeMetrics(
            avg_travel_time=float(info["avg_travel_time"]),
            throughput=float(info["throughput"]),
            avg_queue_length=float(ep_q / max(ep_steps, 1)),
            mean_reward=float(ep_reward / max(ep_steps, 1)),
        )
        tracker.add(m)
        logger.log_episode(
            ep + 1,
            {
                "avg_travel_time": m.avg_travel_time,
                "throughput": m.throughput,
                "avg_queue_length": m.avg_queue_length,
                "mean_reward": m.mean_reward,
                "running_vehicle_count": float(info["running_vehicle_count"]),
                "pending_vehicle_count": float(info["pending_vehicle_count"]),
                "total_vehicle_count": float(info["total_vehicle_count"]),
            },
        )
        target_agent.save(ckpt)

    train_summary = tracker.as_dict()
    summary = train_summary
    eval_episodes = int(train_cfg.get("eval_episodes", 1))
    if eval_episodes > 0:
        eval_summary = run_eval_loop(eval_env or env, target_agent, run_dir / "eval", eval_episodes)
        summary = {
            **eval_summary,
            "ar": train_summary["ar"],
            "pe": train_summary["pe"],
            **{f"train_{key}": value for key, value in train_summary.items()},
        }

    summary = {
        **summary,
        "init_from_pool": bool(args.init_from_pool),
        "init_source_idx": init_source_idx,
        "init_source_ckpt": init_source_ckpt,
        "sim_horizon": sim_horizon,
        "sim_beta": sim_beta,
        "similarity_mode": similarity_mode,
        "similarity_window_steps": similarity_window_steps,
        "random_action_prob": random_action_prob,
        "lambda_decay": lambda_decay,
        "wm_enabled": bool(wm_cfg.get("enabled", False)),
        "wm_mve_horizon": int(wm_cfg.get("mve_horizon", 0)),
        "wm_reward_loss_coef": float(wm_cfg.get("reward_loss_coef", 0.0)),
        "wm_latent_consistency_coef": float(wm_cfg.get("latent_consistency_coef", 0.0)),
        "wm_bc_loss_coef": float(wm_cfg.get("bc_loss_coef", 0.0)),
        "wm_bc_margin": float(wm_cfg.get("bc_margin", 0.0)),
    }

    logger.save_summary(summary)
    logger.close()
    print(summary)


if __name__ == "__main__":
    main()
