#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_SILENT="${WANDB_SILENT:-true}"
export WANDB_API_KEY="ccbc765e15286047df6262193193083e2cc3c48b"

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "WANDB_API_KEY is not set. Please export it before running."
  exit 1
fi

mkdir -p "${ROOT}/logs"
ts=$(date +"%Y%m%d_%H%M%S")
log_file="${ROOT}/logs/train_${ts}.log"

python3.10 tools/run.py --stage train -c configs/SegPlus.py \
  2>&1 | tee -a "${log_file}"
