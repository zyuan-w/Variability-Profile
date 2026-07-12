#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:-low}"
GPUS="${GPUS:-0,1,2,3,4,5}"
M="${M:-8192}"
N="${N:-8192}"
K="${K:-8192}"
DTYPE="${DTYPE:-fp16}"
READY_EVENTS="${READY_EVENTS:-100}"
BASELINE_READY_MS="${BASELINE_READY_MS:-10.0}"
GEMMS_PER_READY="${GEMMS_PER_READY:-1}"
WARMUP="${WARMUP:-20}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="readytime/data/raw/readytime_${PROFILE}_${M}_${DTYPE}_${STAMP}.csv"

python readytime/src/readytime_gemm.py \
  --profile-config readytime/configs/profiles_6gpu.json \
  --profile "${PROFILE}" \
  --gpus "${GPUS}" \
  --m "${M}" \
  --n "${N}" \
  --k "${K}" \
  --dtype "${DTYPE}" \
  --ready-events "${READY_EVENTS}" \
  --baseline-ready-ms "${BASELINE_READY_MS}" \
  --gemms-per-ready "${GEMMS_PER_READY}" \
  --warmup "${WARMUP}" \
  --out "${OUT}"

python readytime/src/analyze_readytime.py \
  --input "${OUT}" \
  --out "readytime/data/summary/$(basename "${OUT%.csv}").summary.csv"

echo "raw: ${OUT}"
echo "summary: readytime/data/summary/$(basename "${OUT%.csv}").summary.csv"
