#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}"

mkdir -p "${ROOT}/ptq_result/logs"
ts=$(date +"%Y%m%d_%H%M%S")
log_file="${ROOT}/ptq_result/logs/save_calib_${ts}.log"

python3.10 tools/run.py --stage save_calib_data -c configs/SegPlus.py \
  2>&1 | tee -a "${log_file}"
