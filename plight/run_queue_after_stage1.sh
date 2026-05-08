#!/usr/bin/env bash
set -euo pipefail
while pgrep -f /root/autodl-tmp/mbrl/plight/run_stage1.sh >/dev/null; do
  sleep 60
done
/root/autodl-tmp/mbrl/plight/run_stage2.sh
/root/autodl-tmp/mbrl/plight/run_rq2.sh
/root/autodl-tmp/mbrl/plight/run_ablation.sh
