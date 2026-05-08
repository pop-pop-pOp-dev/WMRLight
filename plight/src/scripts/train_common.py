from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from src.agents.plight import WMConfig
from src.envs.cityflow_env import CityFlowMultiIntersectionEnv
from src.utils.logger import RunLogger
from src.utils.metrics import EpisodeMetrics, MetricTracker
from src.utils.replay import ReplayBuffer


def build_wm_config(cfg: dict) -> WMConfig:
    """Build WMConfig from a loaded YAML cfg dict. Missing keys fall back to
    conservative defaults that reproduce the paper exactly (wm.enabled=False).
    """
    wm = cfg.get("wm", {}) or {}
    return WMConfig(
        enabled=bool(wm.get("enabled", False)),
        mve_horizon=int(wm.get("mve_horizon", 0)),
        reward_loss_coef=float(wm.get("reward_loss_coef", 0.0)),
        latent_consistency_coef=float(wm.get("latent_consistency_coef", 0.0)),
        sim_horizon=int(wm.get("sim_horizon", 1)),
        sim_beta=float(wm.get("sim_beta", 1.0)),
        err_gate_mul=float(wm.get("err_gate_mul", 2.0)),
        err_ema_momentum=float(wm.get("err_ema_momentum", 0.99)),
        start_after_episode=int(wm.get("start_after_episode", 2)),
        bc_loss_coef=float(wm.get("bc_loss_coef", 0.0)),
        bc_start_after_episode=int(wm.get("bc_start_after_episode", 0)),
        bc_margin=float(wm.get("bc_margin", 0.0)),
    )


DATASET_MAP = {
    "jn1": ("Jinan/3_4/roadnet_3_4.json", "Jinan/3_4/jn1.json"),
    "jn2": ("Jinan/3_4/roadnet_3_4.json", "Jinan/3_4/jn2.json"),
    "jn3": ("Jinan/3_4/roadnet_3_4.json", "Jinan/3_4/jn3.json"),
    "hz1": ("Hangzhou/4_4/roadnet_4_4.json", "Hangzhou/4_4/hz1.json"),
    "hz2": ("Hangzhou/4_4/roadnet_4_4.json", "Hangzhou/4_4/hz2.json"),
    "hz3": ("Hangzhou/4_4/roadnet_4_4.json", "Hangzhou/4_4/hz3.json"),
    "hz4": ("Hangzhou/4_4/roadnet_4_4.json", "Hangzhou/4_4/hz4.json"),
    "hz4x4_real": (
        "Hangzhou/4_4_real/roadnet_4X4.json",
        "Hangzhou/4_4_real/hangzhou_4x4_gudang_18041610_1h.json",
    ),
    "ny16x3": (
        "NewYork/16_3/roadnet_16_3.json",
        "NewYork/16_3/anon_16_3_newyork_real.json",
    ),
    "newyork": (
        "NewYork/28_7/roadnet_28_7.json",
        "NewYork/28_7/anon_28_7_newyork_real_double.json",
    ),
    "nc24": (
        "Nanchang/nc24/roadnet_nc24.json",
        "Nanchang/nc24/nc24.json",
    ),
    "hzbig": (
        "Hangzhou/4_4_hetero/roadnet_4X4.json",
        "Hangzhou/4_4_hetero/hzbig.json",
    ),
    "lsr10x10": (
        "LibSignal/10_10/roadnet_10_10.json",
        "LibSignal/10_10/lsr10x10_med.json",
    ),
}

SPLIT_SUFFIXES = ("train", "val", "test")


def resolve_dataset_paths(dataset: str) -> Tuple[str, str, str]:
    if dataset in DATASET_MAP:
        roadnet_rel, flow_rel = DATASET_MAP[dataset]
        return dataset, roadnet_rel, flow_rel

    for suffix in SPLIT_SUFFIXES:
        marker = f"_{suffix}"
        if dataset.endswith(marker):
            base = dataset[: -len(marker)]
            if base not in DATASET_MAP:
                break
            roadnet_rel, flow_rel = DATASET_MAP[base]
            flow_path = Path(flow_rel)
            split_flow_rel = str(flow_path.with_name(f"{dataset}{flow_path.suffix}"))
            return dataset, roadnet_rel, split_flow_rel

    raise KeyError(f"Unknown dataset: {dataset}")


def build_env(
    data_root: Path,
    cfg_root: Path,
    dataset: str,
    env_cfg: dict,
    seed: int,
    cfg_name: str | None = None,
):
    resolved_name, roadnet_rel, flow_rel = resolve_dataset_paths(dataset)
    roadnet_path = data_root / roadnet_rel
    flow_path = data_root / flow_rel
    cfg_path = cfg_root / f"{cfg_name or resolved_name}.json"
    env = CityFlowMultiIntersectionEnv(
        roadnet_path=roadnet_path,
        flow_path=flow_path,
        cfg_path=cfg_path,
        thread_num=int(env_cfg["cityflow_threads"]),
        action_interval=int(env_cfg["action_interval"]),
        episode_seconds=int(env_cfg["episode_seconds"]),
        min_action_time=int(env_cfg.get("min_action_time", env_cfg["action_interval"])),
        yellow_time=int(env_cfg.get("yellow_time", 0)),
        all_red_time=int(env_cfg.get("all_red_time", 0)),
        transition_phase_id=int(env_cfg.get("transition_phase_id", 0)),
        seed=seed,
    )
    return env


def epsilon_by_episode(train_cfg: dict, ep: int) -> float:
    s = float(train_cfg["epsilon_start"])
    e = float(train_cfg["epsilon_end"])
    d = int(train_cfg["epsilon_decay_episodes"])
    if ep >= d:
        return e
    return s + (e - s) * (ep / max(1, d))


def run_train_loop(
    env,
    agent,
    run_dir: Path,
    train_cfg: dict,
    save_path: Path | None = None,
    eval_env=None,
    save_best: bool = False,
) -> Dict[str, float]:
    episodes = int(train_cfg["episodes"])
    warmup_size = int(train_cfg["warmup_size"])
    batch_size = int(train_cfg["batch_size"])
    train_every = int(train_cfg["train_every"])
    eval_episodes = int(train_cfg.get("eval_episodes", 1))

    replay = ReplayBuffer(int(train_cfg["replay_size"]))
    logger = RunLogger(run_dir)
    tracker = MetricTracker()
    best_mtt = float("inf")

    for ep in range(episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        ep_q = 0.0
        ep_steps = 0
        epsilon = epsilon_by_episode(train_cfg, ep)
        if hasattr(agent, "set_episode"):
            agent.set_episode(ep)

        while not done:
            actions = agent.act(obs, epsilon=epsilon)
            next_obs, rewards, done, info = env.step(actions)
            replay.add(obs, actions, rewards, next_obs, done)
            obs = next_obs
            ep_reward += float(rewards.mean())
            ep_q += float(-rewards.mean())
            ep_steps += 1

            if len(replay) >= warmup_size and (ep_steps % train_every == 0):
                batch = replay.sample(batch_size)
                agent.train_step(batch)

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
        if save_path is not None:
            if save_best:
                if m.avg_travel_time < best_mtt:
                    best_mtt = m.avg_travel_time
                    agent.save(save_path)
            else:
                agent.save(save_path)

    train_summary = tracker.as_dict()
    if save_best and best_mtt != float("inf"):
        train_summary["best_train_mtt"] = best_mtt
    summary = train_summary
    if eval_episodes > 0:
        eval_summary = run_eval_loop(eval_env or env, agent, run_dir / "eval", eval_episodes)
        summary = {
            **eval_summary,
            "ar": train_summary["ar"],
            "pe": train_summary["pe"],
            **{f"train_{key}": value for key, value in train_summary.items()},
        }
    logger.save_summary(summary)
    logger.close()
    if save_path is not None and not save_best:
        agent.save(save_path)
    return summary


def run_eval_loop(env, agent, run_dir: Path, episodes: int) -> Dict[str, float]:
    logger = RunLogger(run_dir)
    tracker = MetricTracker()

    for ep in range(int(episodes)):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        ep_q = 0.0
        ep_steps = 0

        while not done:
            actions = agent.act(obs, epsilon=0.0)
            next_obs, rewards, done, info = env.step(actions)
            obs = next_obs
            ep_reward += float(rewards.mean())
            ep_q += float(-rewards.mean())
            ep_steps += 1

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

    summary = tracker.as_dict()
    logger.save_summary(summary)
    logger.close()
    return summary
