#!/usr/bin/env bash
# One-click unit tests (23 tests, incl. paper-number regression guards).
# Usage:   ./test.sh            (quiet run)
#          ./test.sh -v         (verbose, extra pytest args pass through)
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1

exec python -m pytest tests/ -q "$@"
