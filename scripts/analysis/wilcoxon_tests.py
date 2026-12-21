"""Paired Wilcoxon signed-rank tests for Tables 2 and 4.

The medians in the baseline tables are close (brain: regime 6.9% vs kNN 8.3%;
retina: 4.5% vs 4.8%), so the per-organoid paired error distributions are
tested with two-sided Wilcoxon signed-rank tests. Regime is fixed as the
reference; each comparator is tested against it on the same organoids.

Run:  cd scripts/analysis && python wilcoxon_tests.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import RESULTS


def paired_tests(csv, ref, comparators, out):
    df = pd.read_csv(csv)
    rows = []
    for comp in comparators:
        a, b = df[ref].values, df[comp].values
        ok = np.isfinite(a) & np.isfinite(b)
        stat, p = wilcoxon(a[ok], b[ok])
        rows.append({"dataset": out, "reference": ref, "comparator": comp,
                     "n_pairs": int(ok.sum()),
                     "median_ref": float(np.median(a[ok])),
                     "median_comp": float(np.median(b[ok])),
                     "p_wilcoxon": float(p)})
    return rows


def main():
    rows = []
    rows += paired_tests(RESULTS / "brain_baselines.csv", "regime(clone)",
                         ["kNN-traj", "RandomForest", "logistic", "persistence",
                          "regime(global)", "GP"], "brain")
    rows += paired_tests(RESULTS / "retina_forecast.csv", "regime(dose)",
                         ["kNN", "RandomForest", "logistic", "persistence",
                          "regime(global)"], "retina")
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "wilcoxon_paired_tests.csv", index=False)
    print(tab.assign(p_wilcoxon=tab.p_wilcoxon.map("{:.2e}".format)).to_string(index=False))


if __name__ == "__main__":
    main()
