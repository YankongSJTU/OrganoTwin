#!/usr/bin/env bash
# One-click HTML report from your own feature CSV.
# Usage:   ./report.sh <features.csv> [output_dir]
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1

CSV="${1:?usage: ./report.sh <features.csv> [output_dir]}"
OUT="${2:-report_dir}"

if ! command -v organotwin-report >/dev/null 2>&1; then
    echo "[report.sh] installing package (pip install -e .)"
    pip install -e .
fi
exec organotwin-report --input "$CSV" --output "$OUT"
