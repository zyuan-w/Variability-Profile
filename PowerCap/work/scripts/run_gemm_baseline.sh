#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="${ROOT_DIR}/PowerCap/work/data/raw"
mkdir -p "${OUT_DIR}"

TS="$(date +%Y%m%d_%H%M%S)"

# Keep this first run simple: one visible GPU, one GEMM size, FP16 Tensor Core path.
CUDA_VISIBLE_DEVICES=7 python "${ROOT_DIR}/PowerCap/work/src/gemm_benchmark.py" \
  --gpu 0 \
  --m 4096 \
  --n 4096 \
  --k 4096 \
  --dtype fp16 \
  --warmup 20 \
  --iters 100 \
  --out "${OUT_DIR}/gemm_baseline_gpu0_4096_fp16_${TS}.csv"

