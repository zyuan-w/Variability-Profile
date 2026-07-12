#!/usr/bin/env bash
set -euo pipefail

LATEST="$(ls -t readytime/data/raw/*.csv | head -n 1)"
OUT="readytime/data/summary/$(basename "${LATEST%.csv}").summary.csv"

python readytime/src/analyze_readytime.py --input "${LATEST}" --out "${OUT}"

echo "input: ${LATEST}"
echo "summary: ${OUT}"
