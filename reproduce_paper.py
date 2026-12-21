#!/usr/bin/env python
"""Entry point 1 - reviewer mode. Reproduce the paper's core figures & numbers.

    python reproduce_paper.py            # bundled data only (< 2 MB, ~2 min)
    python reproduce_paper.py --full     # + external retina validation (400MB download)

Each step runs in its own subprocess (native-library isolation on Windows;
crashed steps are retried) and writes figures (300 dpi PNG), per-step CSVs and
a PASS/FAIL summary to ``results_paper/``. Exit code 0 = every check passed.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from virtual_organoid._runner import main

if __name__ == "__main__":
    raise SystemExit(main())
