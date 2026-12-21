"""Multi-endpoint power simulation with the validated joint generator (retina).

The univariate anchored statistic of in_silico_design.py is, in log space, a
fold-change from baseline (division by the clone template is a within-clone
constant and cannot alter a two-group ranking); its variance reduction is given
analytically by Var(log Y_end - log Y_anchor) = s_end^2 + s_anc^2 - 2 r s_end
s_anc. The value the digital twin adds is PLANNING OVER MULTIDIMENSIONAL
MORPHOLOGICAL ENDPOINTS before any wet-lab work. This script quantifies that:

endpoints (all nonparametric, Mann-Whitney, 20% size effect at the final loop):
  E1 univariate, unanchored        : final-loop log area
  E2 univariate, anchored          : final/anchor log fold (== baseline fold-change)
  E3 multivariate, size-4 anchored : standardized mean of the 4 anchored size
                                     log-folds
  E4 multivariate, 10-feat anchored: standardized mean of all 10 anchored
                                     statistics (size log-folds + shape deltas)

Cohorts are sampled from the Kronecker-separable generator fitted on dose-0
retinal residuals (marginal-preserving protocol of retina_joint_generator.py).

Run:  cd scripts/analysis && python multifeature_power.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS
from retina_joint_generator import (SIZE, SHAPE, GRID, prep, to_work,
                                    kronecker_fit, sample_kron)

EFFECT = np.log(0.8)          # 20% size reduction (log space)
N_SIM = 800
N_GRID = (4, 6, 8, 10, 12, 16, 20, 24, 28, 32)
ANCHOR = int(np.argmin(np.abs(GRID - 72)))       # loop 72
FINAL = len(GRID) - 1                            # loop 144


def minimal_n(pow_df, target=.8, n_max=32):
    rows = []
    for ep in pow_df.endpoint.unique():
        sub = pow_df[pow_df.endpoint == ep].sort_values("n")
        hit = sub.loc[sub.power >= target, "n"]
        rows.append({"endpoint": ep,
                     "minimal_n": int(hit.iloc[0]) if len(hit) else n_max + 2})
    return pd.DataFrame(rows)


def main():
    X, meta = prep()
    W = to_work(X)
    d0 = W[meta.dose.values == 0]
    M = d0.mean(0)
    R = d0 - M[None]
    sigma = R.std(axis=0) + 1e-12
    Rn = R / sigma[None]
    A, B = kronecker_fit(Rn, iters=50)
    da, db = np.sqrt(np.diag(A)), np.sqrt(np.diag(B))
    A, B = A / np.outer(da, da), B / np.outer(db, db)
    print(f"generator fit on dose-0 residuals (n={len(d0)})")

    rng = np.random.default_rng(0)
    nS, F, T = len(d0), W.shape[1], W.shape[2]

    def sample(n):
        return sample_kron(M, A, B, sigma, n, rng)      # (n, F, T) work space

    # anchored statistics for every feature: final - anchor (log space for
    # size == log fold; additive delta for shape)
    def anchored(mat):
        return mat[:, :, FINAL] - mat[:, :, ANCHOR]     # (n, F)

    # null SDs of every anchored statistic (for standardizing E3/E4), from a
    # large null cohort
    null_a = anchored(sample(2000))
    sd_stat = null_a.std(0) + 1e-12

    def endpoint_values(mat, kind):
        a = anchored(mat)
        if kind == "E1 univariate unanchored":
            return mat[:, 0, FINAL]
        if kind == "E2 univariate anchored":
            return a[:, 0]
        if kind == "E3 multivariate size-4 anchored":
            z = a[:, :len(SIZE)] / sd_stat[:len(SIZE)]
            return z.mean(1)
        if kind == "E4 multivariate 10-feature anchored":
            return (a / sd_stat).mean(1)
        raise ValueError(kind)

    KINDS = ["E1 univariate unanchored", "E2 univariate anchored",
             "E3 multivariate size-4 anchored",
             "E4 multivariate 10-feature anchored"]
    rows = []
    for n in N_GRID:
        p = {k: [] for k in KINDS}
        for _ in range(N_SIM):
            c = sample(n)
            t = sample(n)
            # 20% effect on size features at the final loop only
            t = t.copy()
            t[:, :len(SIZE), FINAL] += EFFECT
            for k in KINDS:
                p[k].append(mannwhitneyu(endpoint_values(c, k),
                                         endpoint_values(t, k)).pvalue)
        for k in KINDS:
            rows.append({"endpoint": k, "n": n, "power": float(np.mean(np.array(p[k]) < .05))})
    pow_df = pd.DataFrame(rows)
    pow_df.to_csv(RESULTS / "multifeature_power_curves.csv", index=False)
    tab = minimal_n(pow_df)
    tab.to_csv(RESULTS / "multifeature_minimal_n.csv", index=False)
    print("\nminimal n for 80% power (20% size effect, final loop):")
    print(tab.to_string(index=False))

    # ---- empirical type-I error of every endpoint under the null ----
    # (aggregation happens BEFORE testing -> plain Mann-Whitney, no covariance
    # inversion, so the n < p singularity of Hotelling T^2 / MANOVA cannot arise)
    alpha_rows = []
    for n in (6, 10, 16):
        pnull = {k: [] for k in KINDS}
        for _ in range(N_SIM):
            c1, c2 = sample(n), sample(n)
            for k in KINDS:
                pnull[k].append(mannwhitneyu(endpoint_values(c1, k),
                                             endpoint_values(c2, k)).pvalue)
        for k in KINDS:
            alpha_rows.append({"endpoint": k, "n": n,
                               "alpha": float(np.mean(np.array(pnull[k]) < .05))})
    alpha_df = pd.DataFrame(alpha_rows)
    alpha_df.to_csv(RESULTS / "multifeature_typeI.csv", index=False)
    print("\nempirical type-I error under the null:")
    print(alpha_df.round(3).to_string(index=False))

    # ---- WHY the multivariate statistic wins: noise averaging, not signal ----
    # all size features carry the SAME 20% shift, so the signal passes the mean
    # unchanged; the noise variance of the mean of k standardized features with
    # mean pairwise correlation rho is (1 + (k-1) rho) / k < 1 -- denoising by
    # the residual covariance structure, not repeated counting of the signal
    zsize = null_a[:, :len(SIZE)] / sd_stat[:len(SIZE)]
    C = np.corrcoef(zsize.T)
    k = len(SIZE)
    rho = float((C.sum() - k) / (k * (k - 1)))
    var_mean_obs = float(zsize.mean(1).var())
    var_mean_pred = (1 + (k - 1) * rho) / k
    zall = null_a / sd_stat
    Call = np.corrcoef(zall.T)
    k10 = zall.shape[1]
    rho10 = float((Call.sum() - k10) / (k10 * (k10 - 1)))
    var10_obs = float(zall.mean(1).var())
    var10_pred = (1 + (k10 - 1) * rho10) / k10
    den = pd.DataFrame([
        {"endpoint_block": "size-4", "k": k, "mean_pairwise_rho": rho,
         "var_ratio_obs": var_mean_obs, "var_ratio_pred": var_mean_pred,
         "noise_sd_reduction_pct": 100 * (1 - np.sqrt(var_mean_obs))},
        {"endpoint_block": "all-10", "k": k10, "mean_pairwise_rho": rho10,
         "var_ratio_obs": var10_obs, "var_ratio_pred": var10_pred,
         "noise_sd_reduction_pct": 100 * (1 - np.sqrt(var10_obs))}])
    den.to_csv(RESULTS / "multifeature_denoising.csv", index=False)
    print("\ndenoising of the standardized mean (null cohort):")
    print(den.round(3).to_string(index=False))

    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    # ---- panel ----
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    styles = {"E1 univariate unanchored": ("#B08778", "-o"),
              "E2 univariate anchored": ("#A2B4C4", "-s"),
              "E3 multivariate size-4 anchored": ("#A3B18A", "-^"),
              "E4 multivariate 10-feature anchored": ("#B4A6B0", "-D")}
    for k, (color, style) in styles.items():
        sub = pow_df[pow_df.endpoint == k].sort_values("n")
        ax.plot(sub.n, sub.power, style, color=color, lw=2, ms=5, label=k)
        mn = tab.loc[tab.endpoint == k, "minimal_n"].iloc[0]
        ax.annotate(f"n={mn}", xy=(mn, .8), xytext=(mn, .55), fontsize=8,
                    ha="center", color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=.7))
    ax.axhline(.8, color="0.4", ls=":", lw=1)
    ax.set_xlabel("organoids per group (n)")
    ax.set_ylabel("empirical power (detect 20% effect)")
    ax.set_title("Multi-endpoint power planning with the joint generator:\n"
                 "anchored multivariate endpoints need the fewest organoids")
    ax.legend(loc="lower right")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "design_multifeat.png", dpi=600)
    print("saved design_multifeat.png, multifeature_*.csv")


if __name__ == "__main__":
    main()
