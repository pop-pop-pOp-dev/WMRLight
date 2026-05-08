"""Compute encoder representation rank on jn3 / hz3 / NewYork.

For each scenario we (i) load a trained WM-PRLight (or PRLight) checkpoint,
(ii) instantiate the corresponding CityFlow environment, (iii) collect a
batch of observation snapshots by running random actions, (iv) push them
through the encoder, and (v) compute three rank diagnostics on the
resulting latent matrix:

  * Effective rank (entropy-based) = exp( -sum p_i log p_i ),
    p_i = sigma_i / sum(sigma_j)
  * Stable rank = ||M||_F^2 / ||M||_2^2
  * #components capturing 90% of variance

The output is written as a JSON record so downstream plotting can use it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List

import numpy as np
import torch

import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "plight"))

from src.agents.plight import Encoder, _build_neighbor_index
from src.envs.cityflow_env import CityFlowMultiIntersectionEnv
from src.scripts.train_common import DATASET_MAP


SCENARIOS = [
    {
        "name": "Jinan-jn3 (N=12)",
        "dataset": "jn3",
        "prlight_ckpt": "logs_stage2/prlight_jn3_seed0/model.pt",
        "wm_ckpt": "logs_wm_prlight_final/wm_prlight_jn3_seed0_margin02_bc08_rand005/model.pt",
        "episode_seconds": 3600,
        "action_interval": 10,
        "min_action_time": 10,
        "cityflow_threads": 4,
    },
    {
        "name": "Hangzhou-hz3 (N=16)",
        "dataset": "hz3",
        "prlight_ckpt": "logs_stage2/prlight_hz3_seed0/model.pt",
        "wm_ckpt": "logs_wm_prlight_final/wm_prlight_hz3_seed0_wm_distill_ce05/model.pt",
        "episode_seconds": 3600,
        "action_interval": 10,
        "min_action_time": 10,
        "cityflow_threads": 4,
    },
    {
        "name": "New York 28x7 (N=196)",
        "dataset": "newyork",
        "prlight_ckpt": "logs_stage2/prlight_newyork_seed0/model.pt",
        "wm_ckpt": "logs_repr_ny_wm/prlight_newyork_seed0/model.pt",
        "episode_seconds": 1800,
        "action_interval": 15,
        "min_action_time": 15,
        "cityflow_threads": 8,
    },
]


def build_env(plight_root: Path, dataset: str, episode_seconds: int,
              action_interval: int, min_action_time: int, threads: int, seed: int = 0):
    roadnet_rel, flow_rel = DATASET_MAP[dataset]
    data_root = plight_root / "data"
    cfg_root = plight_root / "configs"
    cfg_path = cfg_root / f"_repr_rank_{dataset}.json"
    return CityFlowMultiIntersectionEnv(
        roadnet_path=data_root / roadnet_rel,
        flow_path=data_root / flow_rel,
        cfg_path=cfg_path,
        thread_num=threads,
        action_interval=action_interval,
        episode_seconds=episode_seconds,
        min_action_time=min_action_time,
        seed=seed,
    )


def collect_obs(env, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    obs = env.reset()
    snapshots: List[np.ndarray] = [obs.copy()]
    for _ in range(n_steps - 1):
        actions = rng.integers(0, env.action_dim, size=env.num_agents)
        obs, _, done, _ = env.step(actions)
        snapshots.append(obs.copy())
        if done:
            obs = env.reset()
    return np.stack(snapshots, axis=0)  # [T, N, obs_dim]


def diagnostics(latents_2d: np.ndarray) -> dict:
    """latents_2d: shape [num_samples, d]."""
    M = latents_2d.astype(np.float64)
    M = M - M.mean(axis=0, keepdims=True)
    s = np.linalg.svd(M, compute_uv=False)
    s = np.clip(s, a_min=0.0, a_max=None)
    fro_sq = float(np.sum(s ** 2))
    if fro_sq <= 0 or s.max() <= 0:
        return {"effective_rank": 0.0, "stable_rank": 0.0, "rank_90": 0}
    p = s / max(np.sum(s), 1e-12)
    p = p[p > 0]
    entropy = -float(np.sum(p * np.log(p)))
    eff_rank = math.exp(entropy)
    stable_rank = fro_sq / float(s.max() ** 2)
    eigs = s ** 2
    cum = np.cumsum(eigs) / max(np.sum(eigs), 1e-12)
    rank_90 = int(np.searchsorted(cum, 0.90) + 1)
    return {
        "effective_rank": eff_rank,
        "stable_rank": stable_rank,
        "rank_90": rank_90,
        "n_singvals": int(s.size),
        "max_singval": float(s.max()),
        "min_nonzero_singval": float(s[s > 1e-9].min()) if (s > 1e-9).any() else 0.0,
    }


def _encode_with_ckpt(ckpt_path: Path, obs_t: torch.Tensor,
                      neighbor_idx, neighbor_pad_mask, device: str):
    state = torch.load(ckpt_path, map_location=device)
    if "encoder" not in state:
        raise RuntimeError(f"checkpoint missing 'encoder' key: {ckpt_path}")
    enc_state = state["encoder"]
    hidden_dim = enc_state["embed.0.weight"].shape[0]
    obs_dim = enc_state["embed.0.weight"].shape[1]
    encoder = Encoder(obs_dim=obs_dim, hidden_dim=hidden_dim, heads=4).to(device)
    encoder.load_state_dict(enc_state, strict=True)
    encoder.eval()
    with torch.no_grad():
        h = encoder(obs_t, neighbor_idx, neighbor_pad_mask)
    return h.detach().cpu().numpy(), hidden_dim


def run_one(plight_root: Path, scen: dict, n_steps: int, device: str) -> dict:
    print(f"=== {scen['name']} ===", flush=True)
    env = build_env(
        plight_root,
        scen["dataset"],
        scen["episode_seconds"],
        scen["action_interval"],
        scen["min_action_time"],
        scen["cityflow_threads"],
    )
    print(f"  num_agents={env.num_agents} obs_dim={env.obs_dim} action_dim={env.action_dim}",
          flush=True)
    rng = np.random.default_rng(0)
    obs_snaps = collect_obs(env, n_steps=n_steps, rng=rng)
    T, N, F = obs_snaps.shape
    print(f"  collected obs: T={T} N={N} F={F}", flush=True)

    neighbors = env.get_neighbor_indices()
    neighbor_idx, neighbor_pad_mask = _build_neighbor_index(neighbors, torch.device(device))
    obs_t = torch.from_numpy(obs_snaps.astype(np.float32)).to(device)

    rec = {
        "name": scen["name"],
        "dataset": scen["dataset"],
        "num_agents": int(N),
        "obs_dim": int(F),
        "T": int(T),
    }

    for tag in ("prlight", "wm"):
        ckpt_rel = scen.get(f"{tag}_ckpt")
        if ckpt_rel is None:
            continue
        ckpt_path = plight_root / ckpt_rel
        if not ckpt_path.exists():
            print(f"  skipping {tag}: not found {ckpt_path}", flush=True)
            continue
        print(f"  loading {tag} ckpt {ckpt_path}", flush=True)
        h_np, hidden_dim = _encode_with_ckpt(ckpt_path, obs_t,
                                             neighbor_idx, neighbor_pad_mask, device)
        latents_2d = h_np.reshape(T * N, hidden_dim)
        diag = diagnostics(latents_2d)
        diag["hidden_dim"] = int(hidden_dim)
        rec[tag] = diag
        print(f"  {tag} --> {diag}", flush=True)
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_steps", type=int, default=80)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="results/representation_rank.json")
    args = parser.parse_args()

    plight_root = Path(__file__).resolve().parents[2]
    out_records = []
    for scen in SCENARIOS:
        try:
            rec = run_one(plight_root, scen, args.n_steps, args.device)
        except Exception as e:
            print(f"!! failed for {scen['name']}: {e}", flush=True)
            rec = {"name": scen["name"], "error": str(e)}
        out_records.append(rec)

    out_path = plight_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_records, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
