"""Multivariate 3D morphology: control vs doxorubicin, with statistics.

Extends the single-volume growth analysis to the full AnaSP feature set:
  - trajectories of key size & shape features over 24/48/96h (control vs dox)
  - Mann-Whitney U test of dox vs control per feature (per model + pooled),
    with Benjamini-Hochberg FDR correction and Cliff's delta effect size
  - multivariate separability: PCA of standardized features + leave-one-out
    logistic-regression classification accuracy (dox vs control)

Caveat: cross-sectional data (different spheroids per timepoint); the dox-vs-
control test pools the three timepoints, so it measures the overall drug effect,
not a time-resolved one (n is too small per timepoint, 5 vs 5).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, LeaveOneOut
from sklearn.metrics import accuracy_score

from common import RESULTS, MODEL_CELLLINE

FEAT_CSV = r"E:/3Dorganoid/data/spheroid3D_features/Features_um.csv"
FEATURES = ["Volume", "EquivalentDiameter", "Area", "Perimeter",
            "Sphericity", "Circularity", "Solidity", "Compactness",
            "Convexity", "FeretAspectRatio"]
KEY = ["Volume", "EquivalentDiameter", "Sphericity", "Solidity"]  # for trajectory grid


def load():
    df = pd.read_csv(FEAT_CSV, sep=";", decimal=",").dropna(subset=["MaskName"])
    code = df["MaskName"].str.extract(r"^([ABC])(\+?)_(\d+)h_")
    df["model"] = code[0]
    df["treatment"] = np.where(code[1] == "+", "dox", "control")
    df["time_h"] = code[2].astype(int)
    return df


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def bh_fdr(p):
    p = np.asarray(p); n = len(p); order = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        i = n - rank
        prev = min(prev, p[idx] * n / i)
        q[idx] = prev
    return q


def trajectories(df):
    models = sorted(df.model.unique())
    fig, axes = plt.subplots(len(KEY), len(models), figsize=(4 * len(models), 3 * len(KEY)),
                             sharex=True)
    colors = {"control": "tab:blue", "dox": "tab:red"}
    for i, feat in enumerate(KEY):
        for j, m in enumerate(models):
            ax = axes[i, j]
            for tr in ["control", "dox"]:
                g = df[(df.model == m) & (df.treatment == tr)]
                agg = g.groupby("time_h")[feat].agg(["mean", "sem"])
                ax.errorbar(agg.index, agg["mean"], yerr=agg["sem"], fmt="o-",
                            color=colors[tr], capsize=3, label=tr, ms=5)
            if i == 0:
                ax.set_title(f"{m}: {MODEL_CELLLINE[m]}")
            if j == 0:
                ax.set_ylabel(feat)
            if i == len(KEY) - 1:
                ax.set_xlabel("time (h)")
            ax.grid(alpha=.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("3D morphology trajectories: control vs doxorubicin (mean +- sem)")
    fig.tight_layout(); fig.savefig(RESULTS / "spheroid3d_trajectories.png", dpi=600)


def stats(df):
    rows = []
    groups = [("ALL", df)] + [(m, df[df.model == m]) for m in sorted(df.model.unique())]
    for gname, g in groups:
        for feat in FEATURES:
            c = g[g.treatment == "control"][feat].values
            d = g[g.treatment == "dox"][feat].values
            u, p = mannwhitneyu(d, c, alternative="two-sided")
            rows.append({"group": gname, "feature": feat,
                         "control_mean": c.mean(), "dox_mean": d.mean(),
                         "pct_change": 100 * (d.mean() - c.mean()) / c.mean(),
                         "cliffs_delta": cliffs_delta(d, c), "p": p})
    res = pd.DataFrame(rows)
    res["p_fdr"] = bh_fdr(res["p"].values)
    res["sig"] = np.where(res.p_fdr < 0.05, "*", "")
    res.to_csv(RESULTS / "spheroid3d_stats.csv", index=False)
    return res


def multivariate(df):
    X = StandardScaler().fit_transform(df[FEATURES].values)
    y = (df.treatment == "dox").astype(int).values
    # PCA
    pca = PCA(n_components=2).fit(X)
    Z = pca.transform(X)
    # LOO classification
    pred = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=LeaveOneOut())
    acc = accuracy_score(y, pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    markers = {"A": "o", "B": "s", "C": "^"}
    colors = {"control": "tab:blue", "dox": "tab:red"}
    for m in markers:
        for tr in colors:
            sel = (df.model == m) & (df.treatment == tr)
            ax.scatter(Z[sel.values, 0], Z[sel.values, 1], marker=markers[m],
                       c=colors[tr], s=55, edgecolor="k", linewidth=.4,
                       label=f"{MODEL_CELLLINE[m].split()[0]}-{tr}")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)")
    ax.set_title(f"PCA of 3D morphology (color=treatment, shape=model)\n"
                 f"LOO logistic dox-vs-control accuracy = {acc*100:.0f}%")
    ax.legend(fontsize=7, ncol=3); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RESULTS / "spheroid3d_pca.png", dpi=600)
    return acc


def main():
    df = load()
    trajectories(df)
    res = stats(df)
    acc = multivariate(df)

    overall = res[res.group == "ALL"].sort_values("p")
    print("=== dox vs control, pooled over models & time (n=45 vs 45) ===")
    print(overall[["feature", "pct_change", "cliffs_delta", "p", "p_fdr", "sig"]]
          .round(4).to_string(index=False))
    print(f"\nMultivariate LOO classification accuracy (dox vs control): {acc*100:.0f}%")
    print("saved spheroid3d_trajectories.png, spheroid3d_pca.png, spheroid3d_stats.csv")


if __name__ == "__main__":
    main()
