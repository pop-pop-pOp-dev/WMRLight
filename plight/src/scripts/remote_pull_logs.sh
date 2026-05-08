#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
REMOTE_HOST="${REMOTE_HOST:-autodl-v100}"
REMOTE_ROOT="${REMOTE_ROOT:-/root/autodl-tmp/mbrl}"

mkdir -p "${ROOT_DIR}/plight/logs"
ssh "${REMOTE_HOST}" "mkdir -p '${REMOTE_ROOT}/plight/logs' '${REMOTE_ROOT}/plight/logs_stage2' '${REMOTE_ROOT}/plight/logs_ablation'"
rsync -az "${REMOTE_HOST}:${REMOTE_ROOT}/plight/logs/" "${ROOT_DIR}/plight/logs/"
mkdir -p "${ROOT_DIR}/plight/logs_stage2" "${ROOT_DIR}/plight/logs_ablation"
rsync -az "${REMOTE_HOST}:${REMOTE_ROOT}/plight/logs_stage2/" "${ROOT_DIR}/plight/logs_stage2/"
rsync -az "${REMOTE_HOST}:${REMOTE_ROOT}/plight/logs_ablation/" "${ROOT_DIR}/plight/logs_ablation/"
echo "[pull] synced logs from ${REMOTE_HOST}:${REMOTE_ROOT}/plight/{logs,logs_stage2,logs_ablation}"
