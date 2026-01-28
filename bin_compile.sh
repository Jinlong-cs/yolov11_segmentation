#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

CONFIG="${ROOT}/configs/ptq_config/config.yaml"

mkdir -p "${ROOT}/ptq_result/logs"
ts=$(date +"%Y%m%d_%H%M%S")
log_file="${ROOT}/ptq_result/logs/ptq_compile_${ts}.log"

hb_mapper makertbin --config "${CONFIG}" --model-type "onnx" \
  2>&1 | tee -a "${log_file}"
