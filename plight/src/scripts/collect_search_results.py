from __future__ import annotations
import argparse, csv, json, re
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--log_root', type=Path, required=True); ap.add_argument('--out_csv', type=Path, required=True); args=ap.parse_args()
    rows=[]
    for d in sorted(args.log_root.iterdir()):
        if not d.is_dir(): continue
        s=d/'summary.json'
        if not s.exists(): continue
        parts=d.name.split('__')
        dataset=parts[0] if parts else ''
        family=parts[1] if len(parts)>1 else ''
        variant=parts[2] if len(parts)>2 else ''
        seed=parts[3].replace('seed','') if len(parts)>3 else '0'
        data=json.loads(s.read_text())
        rows.append({'dataset':dataset,'family':family,'variant':variant,'seed':seed,'run':d.name,**data})
    rows.sort(key=lambda r:(r['dataset'],r['family'],float(r['mtt'])))
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields=['dataset','family','variant','seed','run','mtt','mth','mq','ar','pe','episodes','reward_final']
    with args.out_csv.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print('wrote', len(rows), 'rows to', args.out_csv)
if __name__=='__main__': main()
