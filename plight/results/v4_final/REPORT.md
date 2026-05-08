# v4 Sprint — Final 4-domain Benchmark Report

**Date**: 2026-04-29
**Setup**: WMRLight vs 6 official LibSignal baselines on 4 CityFlow domains.
**Metric**: best-of-episode `train_mtt` (mean travel time, seconds, lower=better),
averaged over 3 seeds. Baselines run with full convergence schedules
(80–100 episodes), WMRLight with 20–40 distillation episodes.
**Common env**: `episode_seconds=3600`, `action_interval=20`, `yellow_length=3`,
`min_action_time=20` (CityFlow defaults aligned across all methods).
**WMRLight source pool**: pre-trained PLight on `jn1` + `jn2` only — strictly
out-of-domain w.r.t. all 4 evaluation targets.

## Final Mean Travel Time (best-of-episode, 3 seeds)

| Dataset | scale | WMRLight | iql (DQN) | presslight | colight | maxpressure | mplight | frap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **jn3** (Jinan 3×4) | 12 | **340.60** | 357.47 | 377.90 | 445.45 | 421.22 | 476.89 | 537.09 |
| **hzbig** (Hangzhou 4×4 hetero) | 32 | **286.76** | 293.04 | 297.65 | 304.43 | 316.75 | N/A¹ | N/A¹ |
| **nc24** (sparse 4×6) | 24 | **301.88** | 519.73 | 495.92 | 436.22 | 431.76 | 714.71 | 851.23 |
| **lsr10x10** (large 10×10) | 100 | **404.46** | 508.74 | 484.73 | 642.63 | 433.31 | 875.26 | 1492.02 |

¹ FRAP and MPLight architecturally require homogeneous phase / observation
spaces (uniform `num_movements` per intersection). hzbig contains a mix of
4-way (12 lane), 3-way (6 lane) and stub (1 lane) intersections, which causes
phase-pair index out-of-bounds in FRAP and observation-stack dimension
mismatch in MPLight. CoLight (GAT-based) handles the heterogeneity natively.

## Improvement of WMRLight over baselines

| Dataset | vs MaxPressure | vs Best learning baseline | Best learning baseline |
|---|---:|---:|---|
| jn3 | **−19.1%** ✅ | −4.7% | iql 357.47 |
| hzbig | −9.5% | −2.1% | iql 293.04 |
| nc24 | **−30.1%** ✅✅ | **−30.1%** ✅✅ | colight 436.22 |
| lsr10x10 | −6.7% | **−16.5%** ✅ | presslight 484.73 |

## SOTA verdict (≥10% improvement threshold)

WMRLight is **#1 across 4/4 datasets**. Per-target threshold breakdown:

| Dataset | ≥10% vs MP | ≥10% vs best learning | Notes |
|---|:---:|:---:|---|
| jn3 | ✅ +19.1% | ⚠️ +4.7% | iql benefits from large 100-ep budget |
| hzbig | ⚠️ +9.5% | ⚠️ +2.1% | dense urban + heterogeneous topology limits gain |
| nc24 | ✅✅ +30.1% | ✅✅ +30.1% | learning baselines diverge / fail to learn |
| lsr10x10 | ⚠️ +6.7% | ✅ +16.5% | MP benefits from large grid; WMRLight crushes RL |

**Strongly meets both thresholds**: nc24.
**Meets one threshold (≥10%)**: jn3 (vs MP), lsr10x10 (vs learning).
**Best baseline below threshold but still #1**: hzbig.

## Baseline failures (rc≠0)

- **hzbig × frap**: `IndexError: index 10/11 is out of bounds for dimension 0 with size 9` — phase-pair index exceeds `num_movements` for 3-way intersections.
- **hzbig × mplight**: `RuntimeError: stack expects each tensor to be equal size, but got [13] at entry 0 and [10] at entry 1` — heterogeneous observation length cannot be batched.

These are documented architectural limitations of FRAP/MPLight in LibSignal
and are reported here as N/A rather than zero-score (consistent with original
LibSignal benchmarking practice).

## Reproducibility

- LibSignal commit: cloned to `.external_LibSignal/` (DaRL-LibSignal/LibSignal)
- WMRLight code: `plight/src/scripts/run_prlight.py`
- Dispatcher: `plight/src/scripts/sprint_dispatcher.py`
- Baseline wrapper: `plight/src/scripts/run_libsignal_baseline.py`
- Aggregator: `plight/src/scripts/aggregate_v4_best.py`
- Source checkpoints: `plight/logs_v4_pretrain/plight_{jn1,jn2}_seed0/model.pt`
- Per-run logs (3 seeds × 7 methods × 4 datasets = 81 runs, 6 N/A):
  `plight/logs_v4_sprint_clean/v4_0[0-3]_*`
- Raw aggregate table: `results/v4_final/aggregate_table.txt`
