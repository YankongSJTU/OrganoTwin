"""Cross-batch generalization (leave-one-experiment-out) and horizon-resolved
error on the external retinal cohort (n = 699 organoids from 8 independent
experiments; 5 experiments carry all four Wnt-surrogate doses).

Same protocol as retina_external.py (grid loops 12-144, anchor loop 72, targets
84-144, median absolute percentage error) with the experiment axis added:

(A) Leave-one-experiment-out (LOEO). Templates / regressors are learned from
    organoids of the OTHER experiments only and scored on every organoid of
    the held-out experiment. Three reference levels for the regime model:
      within-batch   template from same-experiment, same-dose peers (LOO)
      pooled LOO     template from all other organoids (published protocol)
      cross-batch    template from other experiments only  (LOEO)
    kNN and random forest are refit on the training experiments.
(B) Error vs. horizon (per target loop) under the published LOO protocol for
    seven models, with the cross-batch regime(dose) curve overlaid.

Outputs: results/retina_cross_batch.csv, retina_cross_batch_per_organoid.csv,
         retina_horizon_curve.csv, retina_cross_batch.png (+ panels a, b)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import wilcoxon
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.model_selection import KFold, cross_val_predict, LeaveOneOut
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS
from retina_external import CSV, GRID, EARLY, LATE, DOSE_MAP, mape
from brain_growth import logistic

MODEL_COLOR = {            # same palette as brain_horizon_robustness.py
    "regime(dose)": "#3b6ba5", "regime(global)": "#7fa6c9", "kNN": "#4c9a63",
    "RandomForest": "#e6862e", "logistic": "#7d5fc6", "persistence": "#c99700",
    "GP": "#c05a8e", "regime(dose), cross-batch": "#e34948",
}


def load():
    df = pd.read_csv(CSV, usecols=["experiment", "well", "position", "loop", "Condition", "area"])
    df["t"] = df.loop.str.slice(2).astype(int)
    df["org"] = df.experiment + "_" + df.well + "_" + df.position.astype(str)
    df["dose"] = df.Condition.map(DOSE_MAP)
    rows, meta = [], []
    for org, s in df.groupby("org"):
        s = s.sort_values("t")
        if s.t.max() < 132 or len(s) < 120:
            continue
        rows.append(np.interp(GRID, s.t.values, s.area.values))
        meta.append((org, s.dose.iloc[0], s.experiment.iloc[0]))
    A = np.array(rows)
    M = pd.DataFrame(meta, columns=["org", "dose", "experiment"])
    return A, M


def pct_err(pred, act):
    return np.abs(pred - act) / act * 100


# ----------------------------------------------------------------------------
# (A) leave-one-experiment-out
# ----------------------------------------------------------------------------
def cross_batch(A, M):
    n = len(A)
    eidx = [i for i, t in enumerate(GRID) if t in EARLY]
    lidx = [i for i, t in enumerate(GRID) if t in LATE]
    L = np.log(A)
    anchor = A[:, eidx[-1]]
    foldL = A[:, lidx] / anchor[:, None]
    dose, exp = M.dose.values, M.experiment.values
    Xe, Yl_log = L[:, eidx], L[:, lidx]

    per = {k: np.full(n, np.nan) for k in
           ["regime(dose) within-batch", "regime(dose) pooled LOO", "regime(dose) cross-batch",
            "regime(global) cross-batch", "persistence", "kNN cross-batch", "RandomForest cross-batch"]}
    for e in sorted(M.experiment.unique()):
        tr = np.where(exp != e)[0]
        te = np.where(exp == e)[0]
        # regressors refit on training experiments
        knn = KNeighborsRegressor(n_neighbors=15).fit(Xe[tr], Yl_log[tr])
        rf = RandomForestRegressor(n_estimators=120, random_state=0, n_jobs=-1).fit(Xe[tr], Yl_log[tr])
        for i in te:
            act = A[i, lidx]
            per["persistence"][i] = np.median(pct_err(np.full(len(lidx), anchor[i]), act))
            # cross-batch: other experiments only
            same = tr[dose[tr] == dose[i]]
            per["regime(dose) cross-batch"][i] = np.median(pct_err(anchor[i] * foldL[same].mean(0), act))
            per["regime(global) cross-batch"][i] = np.median(pct_err(anchor[i] * foldL[tr].mean(0), act))
            per["kNN cross-batch"][i] = np.median(pct_err(np.exp(knn.predict(Xe[i:i + 1])[0]), act))
            per["RandomForest cross-batch"][i] = np.median(pct_err(np.exp(rf.predict(Xe[i:i + 1])[0]), act))
            # within-batch: same experiment, same dose, leave-self-out
            same_b = np.where((exp == e) & (dose == dose[i]))[0]
            same_b = same_b[same_b != i]
            per["regime(dose) within-batch"][i] = (np.median(pct_err(anchor[i] * foldL[same_b].mean(0), act))
                                                   if len(same_b) else np.nan)
            # pooled LOO: all other organoids (published protocol)
            same_p = np.where(dose == dose[i])[0]
            same_p = same_p[same_p != i]
            per["regime(dose) pooled LOO"][i] = np.median(pct_err(anchor[i] * foldL[same_p].mean(0), act))
    per_df = pd.DataFrame(per)
    per_df.insert(0, "org", M.org.values)
    per_df.insert(1, "dose", dose)
    per_df.insert(2, "experiment", exp)
    per_df.to_csv(RESULTS / "retina_cross_batch_per_organoid.csv", index=False)

    # summary: pooled medians and per-experiment medians
    cols = list(per.keys())
    pooled = per_df[cols].median()
    by_exp = per_df.groupby("experiment")[cols].median()
    by_exp["n"] = per_df.groupby("experiment").size()
    # paired tests on per-organoid errors (cross-batch)
    cb, kn, gl = per_df["regime(dose) cross-batch"], per_df["kNN cross-batch"], per_df["regime(global) cross-batch"]
    tests = {
        "cross-batch regime(dose) vs cross-batch kNN": wilcoxon(cb, kn, nan_policy="omit").pvalue,
        "cross-batch regime(dose) vs cross-batch regime(global)": wilcoxon(cb, gl, nan_policy="omit").pvalue,
        "cross-batch regime(dose) vs within-batch regime(dose)": wilcoxon(
            cb, per_df["regime(dose) within-batch"], nan_policy="omit").pvalue,
    }
    return per_df, pooled, by_exp, tests


# ----------------------------------------------------------------------------
# (B) horizon-resolved error (published LOO protocol) + cross-batch overlay
# ----------------------------------------------------------------------------
def horizon(A, M, per_df):
    n = len(A)
    eidx = [i for i, t in enumerate(GRID) if t in EARLY]
    lidx = [i for i, t in enumerate(GRID) if t in LATE]
    L = np.log(A)
    anchor = A[:, eidx[-1]]
    foldL = A[:, lidx] / anchor[:, None]
    dose, exp = M.dose.values, M.experiment.values
    Xe, Yl_log = L[:, eidx], L[:, lidx]
    models = ["regime(dose)", "kNN", "RandomForest", "regime(global)", "logistic", "persistence", "GP",
              "regime(dose), cross-batch"]
    err = {m: np.full((n, len(lidx)), np.nan) for m in models}
    rng = np.random.default_rng(0)
    idx = np.arange(n)
    knn = KNeighborsRegressor(n_neighbors=15)
    rf = RandomForestRegressor(n_estimators=120, random_state=0, n_jobs=-1)
    cv = KFold(5, shuffle=True, random_state=0)
    pk = np.exp(cross_val_predict(knn, Xe, Yl_log, cv=cv))
    pr = np.exp(cross_val_predict(rf, Xe, Yl_log, cv=cv))
    kern = ConstantKernel(1.0) * RBF(10) + WhiteKernel(0.01)
    for tr, te in LeaveOneOut().split(idx):
        i = te[0]
        act = A[i, lidx]
        err["persistence"][i] = pct_err(np.full(len(lidx), anchor[i]), act)
        t = EARLY.astype(float); y = A[i, eidx]
        try:
            p, _ = curve_fit(logistic, t, y, p0=[y.max() * 1.2, .05, 72],
                             bounds=([y.max() * .4, 1e-3, 0], [y.max() * 10, 1, 200]), maxfev=10000)
            err["logistic"][i] = pct_err(logistic(LATE.astype(float), *p), act)
        except Exception:
            pass
        same = tr[dose[tr] == dose[i]]
        err["regime(dose)"][i] = pct_err(anchor[i] * foldL[same].mean(0), act)
        err["regime(global)"][i] = pct_err(anchor[i] * foldL[tr].mean(0), act)
        err["kNN"][i] = pct_err(pk[i], act)
        err["RandomForest"][i] = pct_err(pr[i], act)
        gp = GaussianProcessRegressor(kernel=kern, normalize_y=True, alpha=1e-6)
        gp.fit(t.reshape(-1, 1), L[i, eidx])
        err["GP"][i] = pct_err(np.exp(gp.predict(LATE.astype(float).reshape(-1, 1))), act)
        other = np.where(exp != exp[i])[0]
        err["regime(dose), cross-batch"][i] = pct_err(
            anchor[i] * foldL[other[dose[other] == dose[i]]].mean(0), act)
    rows = []
    for m in models:
        med = np.nanmedian(err[m], axis=0)
        for k, t in enumerate(LATE):
            rows.append({"model": m, "target_loop": t, "horizon_h": (t - 72) * 0.5, "median_APE": med[k]})
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "retina_horizon_curve.csv", index=False)
    return tab


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(alpha=.3, axis="y")


def draw_a(ax, by_exp, pooled):
    exps = by_exp.index.tolist()
    x = np.arange(len(exps))
    series = [("regime(dose) within-batch", "#3b6ba5", "o", "regime(dose), within-batch (same experiment)"),
              ("regime(dose) cross-batch", "#e34948", "D", "regime(dose), cross-batch (other experiments)"),
              ("kNN cross-batch", "#4c9a63", "s", "kNN, cross-batch"),
              ("RandomForest cross-batch", "#e6862e", "^", "random forest, cross-batch")]
    for col, c, mk, lab in series:
        lab = f"{lab} — pooled {pooled[col]:.1f}%"
        ax.plot(x, by_exp[col].values, marker=mk, ls="none", ms=13, color=c, label=lab,
                markeredgecolor="white", markeredgewidth=1.2)
    ax.set_xticks(x); ax.set_xticklabels(exps)
    ax.set_xlabel("Held-out experiment (independent batch)")
    ax.set_ylabel("Median error, loops 84-144 (%)")
    ax.set_title("Cross-batch forecast: learn on other experiments, predict the held-out one")
    ymax = float(by_exp[[c for c, *_ in series]].max().max())
    ax.set_ylim(0, ymax * 1.22)
    for xi, n in enumerate(by_exp["n"]):
        ax.text(xi, ymax * 1.14, f"n={n}", ha="center", fontsize=13, color="0.35")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=12, frameon=False)
    _style(ax)


def draw_b(ax, tab):
    show = ["regime(dose)", "kNN", "RandomForest", "regime(global)", "logistic"]
    ls = {"regime(dose)": "-", "kNN": "--", "RandomForest": "--", "regime(global)": ":", "logistic": "-."}
    mk = {"regime(dose)": "o", "kNN": "s", "RandomForest": "^", "regime(global)": "v", "logistic": "D"}
    for m in show:
        s = tab[tab.model == m]
        ax.plot(s.horizon_h, s.median_APE, ls=ls[m], marker=mk[m], ms=10, lw=2.4,
                color=MODEL_COLOR[m], label=m)
    s = tab[tab.model == "regime(dose), cross-batch"]
    ax.plot(s.horizon_h, s.median_APE, ls="--", marker="D", ms=10, lw=2.4,
            color=MODEL_COLOR["regime(dose), cross-batch"], label="regime(dose), cross-batch")
    ax.set_yscale("log")
    ax.set_yticks([2, 3, 4, 5, 7, 10, 15, 20, 30])
    ax.set_yticklabels(["2", "3", "4", "5", "7", "10", "15", "20", "30"])
    ax.set_xlabel("Forecast horizon (hours after loop-72 anchor)")
    ax.set_ylabel("Median error at target loop (%)")
    ax.set_title("Error vs. horizon (retina, LOO, n = 699)")
    ax.set_xticks(tab.horizon_h.unique())
    ax.set_xlim(5, 48)
    ax.legend(loc="lower right", fontsize=12, framealpha=.95)
    _style(ax)


def plot_all(by_exp, pooled, tab):
    plt.rcParams.update({"font.size": 19, "axes.titlesize": 21, "axes.labelsize": 19,
                         "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 13})
    fig, axes = plt.subplots(1, 2, figsize=(19, 6.6))
    draw_a(axes[0], by_exp, pooled); draw_b(axes[1], tab)
    fig.tight_layout()
    fig.savefig(RESULTS / "retina_cross_batch.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    for k, (d, a) in enumerate([(draw_a, (by_exp, pooled)), (draw_b, (tab,))]):
        fig, ax = plt.subplots(figsize=(9.6, 6.6 if k else 7.6))
        d(ax, *a)
        fig.tight_layout()
        fig.savefig(RESULTS / f"retina_xbatch_panel_{chr(97 + k)}.png", dpi=600,
                    bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)


def main():
    A, M = load()
    print(f"organoids {len(M)} | experiments {M.experiment.nunique()} | doses {dict(M.dose.value_counts().sort_index())}")
    per_df, pooled, by_exp, tests = cross_batch(A, M)
    print("\n=== cross-batch (LOEO): pooled median error, loops 84-144 ===")
    print(pooled.round(2).to_string())
    print("\n=== per held-out experiment ===")
    print(by_exp.round(1).to_string())
    print("\n=== paired Wilcoxon (per-organoid errors) ===")
    for k, v in tests.items():
        print(f"  {k}: p = {v:.2e}")
    tab = horizon(A, M, per_df)
    print("\n=== error vs horizon (LOO) ===")
    print(tab.pivot(index="model", columns="target_loop", values="median_APE").round(1).to_string())
    plot_all(by_exp, pooled, tab)
    print("\nsaved retina_cross_batch.png (+ panels a,b), retina_cross_batch_per_organoid.csv, retina_horizon_curve.csv")


if __name__ == "__main__":
    main()
