"""Aggregate the v2 ablation matrix from local + remote logs into a CSV.

Conditions per dataset (jn3, hz3):
  A_full, B_no_lc, C_no_rew, D_no_bc, E_no_pool_init
NewYork conditions:
  A_full, B_no_bc, C_with_heads
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path

REMOTE_HOST = 'root@region-9.autodl.pro'
REMOTE_PORT = '17286'
REMOTE_LOG = '/root/autodl-tmp/mbrl/plight/logs_ablation_v2'

LOCAL_OUT = Path('results/tables/ablation_v2.csv')
LOCAL_PULL = Path('logs_ablation_v2_remote_pull')
LOCAL_PULL.mkdir(parents=True, exist_ok=True)


def pull_remote() -> None:
    subprocess.run(
        [
            'rsync', '-az', '-e', f'ssh -p {REMOTE_PORT}',
            '--include=*/', '--include=summary.json', '--include=metrics.csv',
            '--exclude=*',
            f'{REMOTE_HOST}:{REMOTE_LOG}/', f'{LOCAL_PULL}/',
        ],
        check=True,
    )


def parse() -> list[dict]:
    rows = []
    pattern = re.compile(r'ablation_(jn3|hz3|ny)_([A-Z])_([a-z_]+)')
    for run_dir in sorted(LOCAL_PULL.iterdir()):
        if not run_dir.is_dir():
            continue
        match = pattern.search(run_dir.name)
        if not match:
            continue
        dataset, letter, label = match.group(1), match.group(2), match.group(3)
        summary = run_dir / 'summary.json'
        if not summary.exists():
            continue
        data = json.loads(summary.read_text())
        rows.append({
            'dataset': dataset,
            'condition': f'{letter}_{label}',
            'mtt': data.get('mtt'),
            'mth': data.get('mth'),
            'mq': data.get('mq'),
            'ar': data.get('ar'),
            'pe': data.get('pe'),
            'wm_bc_loss_coef': data.get('wm_bc_loss_coef', 0),
            'wm_bc_margin': data.get('wm_bc_margin', 0),
            'wm_reward_loss_coef': data.get('wm_reward_loss_coef', 0),
            'wm_latent_consistency_coef': data.get('wm_latent_consistency_coef', 0),
            'init_from_pool': data.get('init_from_pool', False),
            'run_name': run_dir.name,
        })
    return rows


def main() -> None:
    pull_remote()
    rows = parse()
    rows.sort(key=lambda r: (r['dataset'], r['condition']))
    LOCAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with LOCAL_OUT.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {len(rows)} rows -> {LOCAL_OUT}')
    for row in rows:
        print(f"  {row['dataset']:8s} {row['condition']:18s} mtt={row['mtt']:.2f} mq={row['mq']:.2f} pe={row['pe']:.2f}")


if __name__ == '__main__':
    main()
