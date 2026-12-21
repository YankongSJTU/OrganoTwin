#!/usr/bin/env python
"""Entry point 2 - biologist mode. Analyze your own feature CSV.

    python run_analysis.py --input my_features.csv --output report_dir

Auto-detects the standard schema (organoid_id, condition, treatment, time,
features), runs QC, fits the regime / dose-response / generative models that
apply to your design, and writes a self-contained ``report.html`` plus
``qc_report.csv`` and ``group_sizes.csv`` to the output directory.

Input contract (one row = one organoid at one timepoint):

    organoid_id, condition, treatment, time, <numeric feature columns>

Column aliases are recognized (org_id/Clone/time_h/Day/dose/...). A missing
treatment/condition column is tolerated (single-arm cohort). Size-like
features (volume/area/diameter/perimeter) are modelled multiplicatively in
log space; shape-like features (sphericity/solidity/...) additively.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")          # Windows native-lib stability
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from virtual_organoid.report_builder import main

if __name__ == "__main__":
    raise SystemExit(main())
