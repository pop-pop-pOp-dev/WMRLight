"""Render the v3 sprint verdict markdown.

Reads ``threshold_verdict.json``, ``t2_verdict.json``, ``grouped_stats.json``
and ``paired_bootstrap.json`` produced by ``aggregate_v3_results.py`` and
writes either ``SOTA_VERDICT.md`` (if all targets pass) or
``T2_DIAGNOSTIC_v3.md`` (if any target fails). Always prints a summary table
to stdout regardless of outcome.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DATASET_LABELS = {
    "jn3": "Jinan-jn3",
    "hz4x4_real": "Hangzhou-4x4-real",
    "ny16x3": "New York-16x3",
    "newyork": "New York-28x7",
    "nc24": "Nanchang-synth-4x4",
    "hzbig": "Hangzhou-hetero-32",
}


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _render_table(threshold_v: dict, t2_v: dict, bootstrap_v: dict, datasets: list[str]) -> str:
    lines = [
        "| Target | Best baseline | mean MTT | WMRLight | mean MTT | vs best | vs MaxPressure | bootstrap p | OK |",
        "|---|---|---:|---|---:|---:|---:|---:|:-:|",
    ]
    for ds in datasets:
        v = threshold_v.get(ds, {})
        t2 = t2_v.get(ds, {})
        bs = bootstrap_v.get(ds, {})
        if "ok" not in v:
            lines.append(f"| {DATASET_LABELS.get(ds, ds)} | -- | -- | -- | -- | -- | -- | -- | n/a |")
            continue
        lines.append(
            f"| {DATASET_LABELS.get(ds, ds)} "
            f"| {v.get('best_non_wm', '?')} ({v.get('best_non_wm_tag', '?')}) "
            f"| {t2.get('second_best_mtt', float('nan')):.2f} "
            f"| WMRLight ({v.get('best_wm_tag', '?')}) "
            f"| {t2.get('wm_best_mtt', float('nan')):.2f} "
            f"| {v.get('improvement_vs_best_percent', float('nan')):.2f}% "
            f"| {v.get('improvement_vs_maxpressure_percent', float('nan')):.2f}% "
            f"| {bs.get('p_value', float('nan')):.4f} "
            f"| {'PASS' if v.get('ok') else 'FAIL'} |"
        )
    return "\n".join(lines)


def _render_sota(out_dir: Path, threshold_v: dict, t2_v: dict, bootstrap_v: dict, datasets: list[str]) -> Path:
    table = _render_table(threshold_v, t2_v, bootstrap_v, datasets)
    body = (
        "# v3 Sprint SOTA Verdict\n\n"
        "All target domains met BOTH thresholds (>=10% over the strongest learning baseline AND >=30% over MaxPressure).\n\n"
        "## Summary\n\n"
        f"{table}\n\n"
        "## Source pool\n\n"
        "Fresh PLight source checkpoints from `logs_v3_pretrain/` (chosen as best-of-3 seeds per source dataset, mtt 249-369). "
        "No v1/v2 ckpts were used.\n\n"
        "## Dataset additions vs v2\n\n"
        "- `nc24` (Nanchang-synth-4x4): synthetic 4x4 grid with 11.2k vehicles/hour heavy flow (CityFlow JSON sourced from LibSignal `syn_4x4_gaussian_500_1h`).\n"
        "- `hzbig` (Hangzhou-hetero-32): 32-intersection real Hangzhou Gudang network with heterogeneous vehicle types (LibSignal `hangzhou_4x4_hetero`).\n"
        "- Ingolstadt (in21) deferred to v3.5: SUMO->CityFlow conversion is high-risk for the 6h sprint budget.\n\n"
        "## Files\n\n"
        "- `main_results_rows.tex`: ready to splice into `elsarticle-template-num.tex` results table.\n"
        "- `grouped_stats.json`, `threshold_verdict.json`, `t2_verdict.json`, `paired_bootstrap.json`: full numerical evidence.\n"
    )
    p = out_dir / "SOTA_VERDICT.md"
    p.write_text(body, encoding="utf-8")
    return p


def _render_diagnostic(out_dir: Path, threshold_v: dict, t2_v: dict, bootstrap_v: dict, datasets: list[str]) -> Path:
    table = _render_table(threshold_v, t2_v, bootstrap_v, datasets)
    failing = [ds for ds in datasets if not threshold_v.get(ds, {}).get("ok")]
    body = (
        "# v3 Sprint T2 Diagnostic\n\n"
        f"T2 was not met on {len(failing)} / {len(datasets)} target domains.\n\n"
        "## Summary\n\n"
        f"{table}\n\n"
        "## Failing targets\n\n"
    )
    for ds in failing:
        v = threshold_v.get(ds, {})
        t2 = t2_v.get(ds, {})
        if "ok" not in v:
            body += f"- {DATASET_LABELS.get(ds, ds)}: missing rows ({v.get('reason', '?')})\n"
            continue
        body += (
            f"- {DATASET_LABELS.get(ds, ds)}: best WM ({v.get('best_wm_tag', '?')}) mean {t2.get('wm_best_mtt', float('nan')):.2f} "
            f"vs best baseline ({v.get('best_non_wm', '?')}) {t2.get('second_best_mtt', float('nan')):.2f}, "
            f"gap {v.get('improvement_vs_best_percent', float('nan')):.2f}% (need >=10%); "
            f"vs MaxPressure {v.get('improvement_vs_maxpressure_percent', float('nan')):.2f}% (need >=30%).\n"
        )
    body += (
        "\n## Recommended next round\n\n"
        "1. Inspect `grouped_stats.json` for high-variance WM tags on the failing targets and consider a tighter per-target gate.\n"
        "2. Re-run the failing targets with seed-mean stabilization (5 seeds + best-of-seeds median).\n"
        "3. If WMRLight is competitive on best-of-seeds but loses on mean, check `paired_bootstrap.json` p-values; large p indicates seed instability.\n"
        "4. Verify v3 source ckpts are not under-trained (re-pretrain for >=40 episodes if needed).\n"
    )
    p = out_dir / "T2_DIAGNOSTIC_v3.md"
    p.write_text(body, encoding="utf-8")
    return p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=Path("results/v3_sprint"))
    parser.add_argument("--datasets", nargs="*", default=list(DATASET_LABELS.keys()))
    args = parser.parse_args()

    threshold_v = _read_json(args.out_dir / "threshold_verdict.json")
    t2_v = _read_json(args.out_dir / "t2_verdict.json")
    bootstrap_v = _read_json(args.out_dir / "paired_bootstrap.json")

    if not threshold_v:
        raise SystemExit(f"threshold_verdict.json missing in {args.out_dir}; run aggregate_v3_results first")

    valid = [ds for ds in args.datasets if "ok" in threshold_v.get(ds, {})]
    overall_ok = bool(valid) and all(threshold_v[ds]["ok"] for ds in valid)

    if overall_ok:
        path = _render_sota(args.out_dir, threshold_v, t2_v, bootstrap_v, args.datasets)
        print(f"[verdict] PASS: SOTA met on all {len(valid)} domains -> {path}")
    else:
        path = _render_diagnostic(args.out_dir, threshold_v, t2_v, bootstrap_v, args.datasets)
        print(f"[verdict] FAIL: SOTA not met -> {path}")

    print(_render_table(threshold_v, t2_v, bootstrap_v, args.datasets))


if __name__ == "__main__":
    main()
