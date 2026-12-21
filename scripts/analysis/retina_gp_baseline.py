"""GP baseline on the retinal external cohort -- fills the one empty cell of Table 4.

Same per-organoid protocol as the brain baselines (brain_baselines.py): fit a
Gaussian process on the organoid's OWN early log-area time course and
extrapolate to the late timepoints, identical kernel (RBF(10) + White).
The brain cohort used this protocol at n=64; here it runs on the FULL external
cohort (n=699, no subsampling needed -- 6 training points per fit are cheap),
so Table 4 needs no subset note.

Run:  cd scripts/analysis && python retina_gp_baseline.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

from common import RESULTS
from retina_external import GRID, EARLY, LATE, prep, mape


def main():
    A, M = prep()
    L = np.log(A)
    eidx = [i for i, t in enumerate(GRID) if t in EARLY]
    lidx = [i for i, t in enumerate(GRID) if t in LATE]
    kern = ConstantKernel(1.0) * RBF(10) + WhiteKernel(0.01)
    ma = []
    for i in range(len(A)):
        gp = GaussianProcessRegressor(kernel=kern, normalize_y=True, alpha=1e-6)
        gp.fit(np.array(EARLY).reshape(-1, 1), L[i, eidx])
        ma.append(mape(np.exp(gp.predict(np.array(LATE).reshape(-1, 1))), A[i, lidx]))
    ma = np.array(ma)
    out = pd.DataFrame({"org": M.org, "dose": M.dose.values, "mape": ma})
    out.to_csv(RESULTS / "retina_gp_baseline.csv", index=False)
    print(f"n={len(ma)} organoids (full cohort, no subsampling)")
    print(f"GP median MAPE = {np.median(ma):.1f}%  "
          f"(IQR {np.percentile(ma, 25):.1f}-{np.percentile(ma, 75):.1f})")
    print("by dose:", out.groupby("dose").mape.median().round(1).to_dict())


if __name__ == "__main__":
    main()
