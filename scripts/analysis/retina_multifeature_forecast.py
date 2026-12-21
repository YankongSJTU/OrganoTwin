"""Multi-feature early→late forecast on the retinal external cohort.

The early→late regime validation in retina_external.py used AREA only, while
the joint generator (retina_joint_generator.py) already uses the full
10-feature state; here we run the FULL state through the same
regime operator: size features multiplicative (log fold template), shape
features additive (delta template), regime(dose) learned from same-dose donors
(leave-one-organoid-out). Also runs the dose-ignorant ablation and persistence
on the identical 10-feature endpoint, plus paired Wilcoxon tests.

Data: identical cohort/filter/alignment as retina_joint_generator.py
(n=699, 10 features x 12 aligned loops, doses 0/1/2/4 nM).

Run:  cd scripts/analysis && python retina_multifeature_forecast.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS
from retina_joint_generator import CSV, DOSE_MAP, FEATURES, SIZE, GRID, prep


def main():
    X, meta = prep()                       # (n_org, 10, 12) natural units
    dose = meta.dose.values
    n_org, F, T = X.shape
    anchor_i = int(np.argmin(np.abs(GRID - 72)))       # loop 72 = last early
    late = list(range(anchor_i + 1, T))
    print(f"organoids: {n_org} | anchor loop {GRID[anchor_i]}, "
          f"late loops {[int(GRID[j]) for j in late]}")

    W = np.log(X[:, :len(SIZE), :])        # size features -> log work space
    state = np.concatenate([W, X[:, len(SIZE):, :]], axis=1)   # (n, 10, 12)

    idx = np.arange(n_org)
    err = {"regime(dose)": [], "regime(global)": [], "persistence": []}
    err_size = {"regime(dose)": []}
    err_shape = {"regime(dose)": []}
    raw_dose = []                                  # per-organoid (10, 6) error maps
    for i in idx:
        tr = idx[idx != i]                             # leave-one-organoid-out
        a_i = state[i, :, anchor_i]                    # anchor state (10,)
        act = state[i][:, late]                        # (10, 6) natural+log mix
        same = tr[dose[tr] == dose[i]]
        # per-donor relative templates: log-fold for size, delta for shape
        fold_same = state[same][:, :, late] - state[same][:, :, anchor_i][:, :, None]
        # size templates live in log space already; shape deltas natural
        tpl_dose = fold_same.mean(0)                   # (10, 6)
        tpl_global = (state[tr][:, :, late]
                      - state[tr][:, :, anchor_i][:, :, None]).mean(0)
        pred_dose = a_i[:, None] + tpl_dose
        pred_global = a_i[:, None] + tpl_global
        pred_pers = np.repeat(a_i[:, None], len(late), axis=1)
        # back to natural units for error (size: exp; shape: identity)
        def natural(mat):
            full = np.empty_like(mat)
            full[:len(SIZE)] = np.exp(mat[:len(SIZE)])
            full[len(SIZE):] = mat[len(SIZE):]
            return full
        act_n = natural(act)
        for name, pred in (("regime(dose)", pred_dose),
                           ("regime(global)", pred_global),
                           ("persistence", pred_pers)):
            p_n = natural(pred)
            e = np.abs(p_n - act_n) / np.abs(act_n) * 100   # (10, 6)
            err[name].append(e.mean())
            if name == "regime(dose)":
                err_size[name].append(e[:len(SIZE)].mean())
                err_shape[name].append(e[len(SIZE):].mean())
                raw_dose.append(e)

    # ---- machine-learning baselines on the identical 10-feature task ----
    # (multi-output, early state -> late state, 5-fold cross-validated)
    from sklearn.model_selection import cross_val_predict, KFold
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.ensemble import RandomForestRegressor
    early = list(range(anchor_i + 1))
    Xin = state[:, :, early].reshape(n_org, -1)        # 10 x 6 = 60 dims, work space
    Yout = state[:, :, late].reshape(n_org, -1)        # 60 dims, work space
    cv = KFold(5, shuffle=True, random_state=0)
    for name, mdl in (("kNN", KNeighborsRegressor(n_neighbors=15)),
                      ("RandomForest", RandomForestRegressor(n_estimators=120,
                                                             random_state=0, n_jobs=1))):
        pred = cross_val_predict(mdl, Xin, Yout, cv=cv).reshape(n_org, F, len(late))
        full = np.empty_like(pred)
        full[:, :len(SIZE)] = np.exp(pred[:, :len(SIZE)])
        full[:, len(SIZE):] = pred[:, len(SIZE):]
        e = np.abs(full - X[:, :, late]) / np.abs(X[:, :, late]) * 100
        err[name] = list(e.mean(axis=(1, 2)))

    res = pd.DataFrame({k: pd.Series(v) for k, v in err.items()})
    res.to_csv(RESULTS / "retina_multifeature_forecast.csv", index=False)
    med = res.median()
    print("\n10-feature early→late median MAPE (%):")
    print(med.round(2).to_string())
    print(f"regime(dose) size features only : {np.median(err_size['regime(dose)']):.2f}%")
    print(f"regime(dose) shape features only: {np.median(err_shape['regime(dose)']):.2f}%")
    for comp in ("persistence", "kNN", "RandomForest", "regime(global)"):
        stat, p = wilcoxon(res["regime(dose)"], res[comp])
        print(f"Wilcoxon regime(dose) vs {comp}: p = {p:.2e}")

    # ---- aggregation diagnostic: why combined median > branch medians ----
    # overall = median over organoids of the mean over ALL 10 features x 6 loops;
    # branch figures = medians of branch-restricted means. Shape errors are
    # heavy-tailed and co-skewed with size errors, so organoids far above the
    # shape median dominate their own combined mean.
    E = np.stack(raw_dose)                             # (n, 10, 6)
    s_m = E[:, :len(SIZE)].mean(axis=(1, 2))
    h_m = E[:, len(SIZE):].mean(axis=(1, 2))
    comb = E.mean(axis=(1, 2))
    diag = pd.DataFrame([{
        "median_size": np.median(s_m), "mean_size": s_m.mean(), "p90_size": np.percentile(s_m, 90),
        "median_shape": np.median(h_m), "mean_shape": h_m.mean(), "p90_shape": np.percentile(h_m, 90),
        "median_combined": np.median(comb), "mean_combined": comb.mean(),
        "p90_combined": np.percentile(comb, 90),
        "corr_size_shape": float(np.corrcoef(s_m, h_m)[0, 1])}])
    diag.to_csv(RESULTS / "retina_multifeature_aggregation_diagnostic.csv", index=False)
    print("\naggregation diagnostic (per-organoid branch means, %):")
    print(diag.round(2).to_string(index=False))
    print("frac organoids where combined > max(branch median): ",
          float((comb > max(np.median(s_m), np.median(h_m))).mean()).__round__(2))

    # ---- panel: per-feature-group medians + overall ----
    groups = [("all 10 features", med["regime(dose)"], med["persistence"],
               med["regime(global)"]),
              ("size features (mult.)", np.median(err_size["regime(dose)"]), np.nan,
               np.nan),
              ("shape features (add.)", np.median(err_shape["regime(dose)"]), np.nan,
               np.nan)]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    labels = [g[0] for g in groups]
    rd = [g[1] for g in groups]
    pers = [g[2] for g in groups]
    glob = [g[3] for g in groups]
    x = np.arange(len(labels))
    ax.bar(x - .22, rd, .22, label="regime(dose)", color="#A3B18A")
    ax.bar(x, pers, .22, label="persistence", color="#C2A6A0")
    ax.bar(x + .22, glob, .22, label="regime(global)", color="#A2B4C4")
    for xi, v in zip(x - .22, rd):
        ax.text(xi, v + .3, f"{v:.1f}", ha="center", fontsize=11)
    if np.isfinite(pers[0]):
        for xi, v in zip(x, pers):
            if np.isfinite(v):
                ax.text(xi, v + .3, f"{v:.1f}", ha="center", fontsize=11)
        for xi, v in zip(x + .22, glob):
            if np.isfinite(v):
                ax.text(xi, v + .3, f"{v:.1f}", ha="center", fontsize=11)
    ax.set_xticks(x, labels, fontsize=11)
    ax.set_ylabel("median MAPE (%)")
    ax.set_title("Full-state early→late forecast: the size/shape operator\n"
                 "works on all 10 features of the external cohort")
    ax.legend(fontsize=12)
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "ext_multifeat.png", dpi=600)
    print("saved ext_multifeat.png, retina_multifeature_forecast.csv")


if __name__ == "__main__":
    main()
