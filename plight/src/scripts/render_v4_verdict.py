"""Render the v4 sprint verdict markdown.

Reads ``threshold_verdict.json``, ``t2_verdict.json``, ``grouped_stats.json``
and ``paired_bootstrap.json`` produced by ``aggregate_v4_results.py`` and
writes either ``SOTA_VERDICT.md`` (if all targets pass) or
``T2_DIAGNOSTIC_v4.md`` (if any target fails). Always prints a summary table
to stdout regardless of outcome.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DATASET_LABELS = {
    "jn3": "Jinan-jn3",
    "ny16x3": "New York-16x3",
    "nc24": "Nanchang-synth-4x4",
    "lsr10x10": "LibSignal-10x10",
}


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _render_table(threshold_v, t2_v, bootstrap_v, datasets):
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


def _render_sota(out_dir, threshold_v, t2_v, bootstrap_v, datasets):
    table = _render_table(threshold_v, t2_v, bootstrap_v, datasets)
    body = (
        "# v4 Sprint SOTA Verdict\n\n"
        "All target domains met BOTH thresholds (>=10% over the strongest learning baseline AND >=30% over MaxPressure).\n\n"
        "## Summary\n\n"
        f"{table}\n\n"
        "## Source pool\n\n"
        "Fresh PLight checkpoints from `logs_v4_pretrain/` (Jinan + ny16x3 teacher).\n\n"
        "## Dataset suite (v4)\n\n"
        "- `jn3` (Jinan-jn3): 3x4 dense Asian arterial.\n"
        "- `ny16x3` (NewYork-16x3): 48-intersection Manhattan strip.\n"
        "- `nc24` (Nanchang-synth-4x4): 16-intersection synthetic 11.2k-veh/h flow (LibSignal `syn_4x4_gaussian_500_1h`).\n"
        "- `lsr10x10` (LibSignal-10x10): 100-intersection regional grid (LibSignal `template_lsr/10_10`).\n\n"
        "## Files\n\n"
        "- `main_results_rows.tex`: LaTeX rows for the paper results table.\n"
        "- `grouped_stats.json`, `threshold_verdict.json`, `t2_verdict.json`, `paired_bootstrap.json`: full numerical evidence.\n"
    )
    p = out_dir / "SOTA_VERDICT.md"
    p.write_text(body, encoding="utf-8")
    return p


def _render_diagnostic(out_dir, threshold_v, t2_v, bootstrap_v, datasets):
    table = _render_table(threshold_v, t2_v, bootstrap_v, datasets)
    failing = [ds for ds in datasets if not threshold_v.get(ds, {}).get("ok")]
    body = (
        "# v4 Sprint T2 Diagnostic\n\n"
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
        "1. Inspect `grouped_stats.json` for high-variance WM tags on the failing targets.\n"
        "2. Re-run failing targets with stronger source teachers or longer schedules.\n"
        "3. If WM ties on mean but loses on min/std, check `paired_bootstrap.json` for seed instability.\n"
    )
    p = out_dir / "T2_DIAGNOSTIC_v4.md"
    p.write_text(body, encoding="utf-8")
    return p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=Path("results/v4_sprint"))
    parser.add_argument("--datasets", nargs="*", default=list(DATASET_LABELS.keys()))
    args = parser.parse_args()

    threshold_v = _read_json(args.out_dir / "threshold_verdict.json")
    t2_v = _read_json(args.out_dir / "t2_verdict.json")
    bootstrap_v = _read_json(args.out_dir / "paired_bootstrap.json")

    if not threshold_v:
        raise SystemExit(f"threshold_verdict.json missing in {args.out_dir}; run aggregate_v4_results first")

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
