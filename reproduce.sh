#!/usr/bin/env bash
# One-click paper reproduction (bundled data -> PASS/FAIL table).
# Usage:   ./reproduce.sh            (8 bundled-data steps)
#          ./reproduce.sh --full     (+ external retina validation, 400 MB download)
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1

if ! command -v organotwin-reproduce >/dev/null 2>&1; then
    echo "[reproduce.sh] installing package (pip install -e .)"
    pip install -e .
fi
exec organotwin-reproduce "$@"
