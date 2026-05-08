# v3 Sprint T2 Diagnostic

T2 was not met on 4 / 6 target domains.

## Summary

| Target | Best baseline | mean MTT | WMRLight | mean MTT | vs best | vs MaxPressure | bootstrap p | OK |
|---|---|---:|---|---:|---:|---:|---:|:-:|
| Jinan-jn3 | iql (default) | 251.75 | WMRLight (wm_r0.3_c0.1) | 252.74 | -0.39% | 54.22% | 1.0000 | FAIL |
| Hangzhou-4x4-real | colight (default) | 293.19 | WMRLight (bc0.8) | 293.95 | -0.26% | 39.55% | 1.0000 | FAIL |
| New York-16x3 | iql (default) | 674.78 | WMRLight (bc1) | 234.39 | 65.26% | 71.20% | 1.0000 | PASS |
| New York-28x7 | colight (default) | 565.04 | WMRLight (wm_r0.3_c0.1) | 663.97 | -17.51% | 18.35% | 1.0000 | FAIL |
| Nanchang-synth-4x4 | maxpressure (default) | 393.47 | WMRLight (wm_r0.3_c0.1) | 220.23 | 44.03% | 44.03% | 0.0010 | PASS |
| Hangzhou-hetero-32 | colight (default) | 333.18 | WMRLight (bc1) | 373.01 | -11.96% | 16.44% | 0.0330 | FAIL |

## Failing targets

- Jinan-jn3: best WM (wm_r0.3_c0.1) mean 252.74 vs best baseline (iql) 251.75, gap -0.39% (need >=10%); vs MaxPressure 54.22% (need >=30%).
- Hangzhou-4x4-real: best WM (bc0.8) mean 293.95 vs best baseline (colight) 293.19, gap -0.26% (need >=10%); vs MaxPressure 39.55% (need >=30%).
- New York-28x7: best WM (wm_r0.3_c0.1) mean 663.97 vs best baseline (colight) 565.04, gap -17.51% (need >=10%); vs MaxPressure 18.35% (need >=30%).
- Hangzhou-hetero-32: best WM (bc1) mean 373.01 vs best baseline (colight) 333.18, gap -11.96% (need >=10%); vs MaxPressure 16.44% (need >=30%).

## Recommended next round

1. Inspect `grouped_stats.json` for high-variance WM tags on the failing targets and consider a tighter per-target gate.
2. Re-run the failing targets with seed-mean stabilization (5 seeds + best-of-seeds median).
3. If WMRLight is competitive on best-of-seeds but loses on mean, check `paired_bootstrap.json` p-values; large p indicates seed instability.
4. Verify v3 source ckpts are not under-trained (re-pretrain for >=40 episodes if needed).
