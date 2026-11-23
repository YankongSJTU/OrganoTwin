"""Strong baselines for the early->late brain-organoid forecast (paper Table 1).

Task: from sizes on days <=12 (2,5,8,10,12) predict days {16,19,22,25,30}.
Honest leave-one-organoid-out (n=64). Compares the interpretable regime-aware
model against proper ML regressors, so reviewers can judge novelty/value.

Models:
  persistence        - predict last early value (no growth)
  logistic           - extrapolate a logistic fit on early days
  regime (clone)     - size(d12) x clone-mean fold-change template (LOO)
  regime (global)    - same but template from ALL other organoids (no clone info)
  kNN-traj           - k nearest early-trajectories -> their late mean (LOO)
  RandomForest       - multi-output RF: early vector -> late vector (LOO)
  GP                 - per-organoid Gaussian-process extrapolation
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.model_selection import LeaveOneOut
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS
from brain_growth import load, logistic

EARLY = [2, 5, 8, 10, 12]
LATE = [16, 19, 22, 25, 30]


def mape(pred, actual):
    return np.median(np.abs(pred - actual) / actual, axis=-1) * 100


def main():
    g = load()
    wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")
    clone = g.drop_duplicates("org_id").set_index("org_id")["Clone"]
    ids = wide.index.values
    Xe = np.log(wide[EARLY].values)      # early log-sizes
    Yl = wide[LATE].values               # late sizes (natural)
    Yl_log = np.log(Yl)
    foldL = (wide[LATE].div(wide[12], axis=0)).values   # fold-change from d12

    per_model = {k: [] for k in
                 ["persistence", "logistic", "regime(clone)", "regime(global)",
                  "kNN-traj", "RandomForest", "GP"]}

    loo = LeaveOneOut()
    for tr, te in loo.split(ids):
        i = te[0]
        anchor = wide.iloc[i][12]
        actual = Yl[i]

        # persistence
        per_model["persistence"].append(mape(np.full(5, anchor), actual))
        # logistic
        t = np.array(EARLY, float); y = np.exp(Xe[i])
        try:
            p, _ = curve_fit(logistic, t, y, p0=[y.max() * 1.2, .2, 12],
                             bounds=([y.max() * .4, .01, -20], [y.max() * 10, 2, 60]), maxfev=20000)
            per_model["logistic"].append(mape(logistic(np.array(LATE, float), *p), actual))
        except Exception:
            per_model["logistic"].append(np.nan)
        # regime clone (LOO template from same-clone training orgs)
        cl = clone.iloc[i]
        same = [j for j in tr if clone.iloc[j] == cl]
        per_model["regime(clone)"].append(mape(anchor * foldL[same].mean(0), actual))
        # regime global (all training orgs)
        per_model["regime(global)"].append(mape(anchor * foldL[tr].mean(0), actual))
        # kNN on early trajectory
        knn = KNeighborsRegressor(n_neighbors=5).fit(Xe[tr], Yl_log[tr])
        per_model["kNN-traj"].append(mape(np.exp(knn.predict(Xe[i:i+1])[0]), actual))
        # RandomForest multi-output
        rf = RandomForestRegressor(n_estimators=200, random_state=0).fit(Xe[tr], Yl_log[tr])
        per_model["RandomForest"].append(mape(np.exp(rf.predict(Xe[i:i+1])[0]), actual))
        # GP per-organoid extrapolation (fit on early days, predict late)
        kern = ConstantKernel(1.0) * RBF(10) + WhiteKernel(0.01)
        gp = GaussianProcessRegressor(kernel=kern, normalize_y=True, alpha=1e-6)
        gp.fit(np.array(EARLY).reshape(-1, 1), Xe[i])
        per_model["GP"].append(mape(np.exp(gp.predict(np.array(LATE).reshape(-1, 1))), actual))

    res = pd.DataFrame({k: np.array(v) for k, v in per_model.items()})
    summ = res.median().sort_values()
    res.to_csv(RESULTS / "brain_baselines.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    order = summ.index.tolist()
    ax.boxplot([res[k].dropna() for k in order], labels=order, showmeans=True)
    for i, k in enumerate(order, 1):
        ax.text(i, summ[k] + 1.5, f"{summ[k]:.0f}%", ha="center", fontsize=9, weight="bold")
    ax.set_ylabel("forecast MAPE on days 16-30 (%)")
    ax.set_title("Early(<=d12)->late forecast: interpretable regime vs ML baselines (LOO, n=64)")
    ax.grid(alpha=.3, axis="y"); plt.xticks(rotation=20)
    fig.tight_layout(); fig.savefig(RESULTS / "brain_baselines.png", dpi=600)

    print("median forecast MAPE (lower = better):")
    print(summ.round(1).to_string())
    print("saved brain_baselines.png, brain_baselines.csv")


if __name__ == "__main__":
    main()
