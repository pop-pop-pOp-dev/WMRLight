"""Collect hz3 search results from remote logs and emit a clean CSV."""
from __future__ import annotations

import csv
import json
import re
import statistics
import subprocess
from pathlib import Path

REMOTE_HOST = 'root@region-9.autodl.pro'
REMOTE_PORT = '17286'
REMOTE_LOG = '/root/autodl-tmp/mbrl/plight/logs_hz3_search'

LOCAL_OUT = Path('results/tables/hz3_search.csv')
LOCAL_PULL = Path('logs_hz3_search_remote_pull')
LOCAL_PULL.mkdir(parents=True, exist_ok=True)

PATTERN = re.compile(r'wm_prlight_hz3_(?P<variant>[a-z0-9_]+?)_seed(?P<seed>\d+)$')


def pull() -> None:
    subprocess.run(
        [
            'rsync', '-az', '-e', f'ssh -p {REMOTE_PORT}',
            '--include=*/', '--include=summary.json', '--exclude=*',
            f'{REMOTE_HOST}:{REMOTE_LOG}/', f'{LOCAL_PULL}/',
        ],
        check=True,
    )


def main() -> None:
    pull()
    rows = []
    by_variant: dict[str, list[float]] = {}
    for run_dir in sorted(LOCAL_PULL.iterdir()):
        if not run_dir.is_dir():
            continue
        match = PATTERN.match(run_dir.name)
        if not match:
            continue
        summary = run_dir / 'summary.json'
        if not summary.exists():
            continue
        data = json.loads(summary.read_text())
        variant = match.group('variant')
        seed = int(match.group('seed'))
        mtt = data.get('mtt')
        rows.append({
            'variant': variant,
            'seed': seed,
            'mtt': mtt,
            'mth': data.get('mth'),
            'mq': data.get('mq'),
            'pe': data.get('pe'),
            'wm_bc_loss_coef': data.get('wm_bc_loss_coef'),
            'wm_bc_margin': data.get('wm_bc_margin'),
            'wm_reward_loss_coef': data.get('wm_reward_loss_coef'),
        })
        by_variant.setdefault(variant, []).append(mtt)
    rows.sort(key=lambda r: (r['variant'], r['seed']))
    LOCAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with LOCAL_OUT.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {len(rows)} rows -> {LOCAL_OUT}')
    print('\nVariant ranking by mean MTT:')
    ranking = sorted(by_variant.items(), key=lambda kv: statistics.mean(kv[1]))
    for variant, mtts in ranking:
        mean = statistics.mean(mtts)
        std = statistics.pstdev(mtts) if len(mtts) > 1 else 0.0
        print(f'  {variant:24s} mean={mean:7.3f} std={std:5.3f} seeds={mtts}')


if __name__ == '__main__':
    main()
