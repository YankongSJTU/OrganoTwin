"""Continuous-time generative VirtualOrganoid with an explicit intervention term.

Near-term roadmap item: make TIME a continuous axis and treat the embedding
intervention as a manipulable regime term, so the generator outputs full smooth
trajectories queryable at ANY time and supports an on/off-intervention counterfactual.

Representation (log-size), per organoid o:
    log s_o(t) = beta_o . Phi(t)
    Phi(t) = [1, t, relu(t-5), relu(t-12), relu(t-19)]   (piecewise-linear spline)
The relu(t-12) slope is the post-EMBEDDING regime (embedding ~ d12). Zeroing that
coefficient yields the "no-embedding" counterfactual (first growth phase continued).

Per clone we learn mean(beta) and Cov(beta) (Ledoit-Wolf); generating an organoid
= sampling beta ~ MVN, then evaluating beta.Phi(t) on any time grid.

Validation: leave-one-day-out interpolation MAPE; d30 size KS test (real vs virtual).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.covariance import LedoitWolf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS
from brain_growth import load

EMBED_DAY = 12
KNOTS = [5, 12, 19]
EMBED_IDX = 1 + 1 + KNOTS.index(EMBED_DAY)   # column of relu(t-12) in Phi


def Phi(t):
    t = np.asarray(t, float)
    cols = [np.ones_like(t), t / 30] + [np.clip(t - k, 0, None) / 30 for k in KNOTS]
    return np.stack(cols, axis=-1)


class ContinuousVO:
    def fit(self, g):
        self.days = np.array(sorted(g.Day.unique()), float)
        wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")[self.days.astype(int) if False else sorted(g.Day.unique())]
        clone = g.drop_duplicates("org_id").set_index("org_id")["Clone"]
        P = Phi(self.days)
        L = np.log(wide.values)
        beta = np.linalg.lstsq(P, L.T, rcond=None)[0].T          # (n_org, 5)
        self.beta = pd.DataFrame(beta, index=wide.index)
        self.clone = clone
        self.params = {}
        for cl in clone.unique():
            B = self.beta.loc[clone[clone == cl].index].values
            self.params[cl] = dict(mean=B.mean(0), cov=LedoitWolf().fit(B).covariance_)
        return self

    def generate(self, clone, n, t_grid, rng=None, intervention=True):
        rng = rng or np.random.default_rng(0)
        p = self.params[clone]
        B = rng.multivariate_normal(p["mean"], p["cov"], size=n)
        if not intervention:
            B = B.copy(); B[:, EMBED_IDX] = 0.0     # counterfactual: no embedding regime
        return np.exp(B @ Phi(t_grid).T)            # (n, len(t_grid)) sizes


def main():
    g = load()
    vo = ContinuousVO().fit(g)
    days = vo.days
    rng = np.random.default_rng(11)
    wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")[sorted(g.Day.unique())]
    clones = list(vo.params)

    # ---- validation: leave-one-day-out interpolation (interior days) ----
    P = Phi(days); L = np.log(wide.values)
    lodo = []
    for j in range(len(days)):
        keep = [k for k in range(len(days)) if k != j]
        b = np.linalg.lstsq(P[keep], L[:, keep].T, rcond=None)[0]
        pred = np.exp(P[j] @ b)
        lodo.append(np.median(np.abs(pred - np.exp(L[:, j])) / np.exp(L[:, j])) * 100)
    interior = [lodo[j] for j in range(len(days)) if days[j] not in (days[0], days[-1])]

    # ---- figure ----
    tt = np.linspace(2, 30, 200)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # (1) dense virtual trajectories vs real, one clone
    cl = "TH2-7"
    virt = vo.generate(cl, 60, tt, rng)
    for tr in virt:
        axes[0].plot(tt, tr, "g", alpha=.25, lw=.7)
    for oid in vo.clone[vo.clone == cl].index:
        axes[0].plot(days, wide.loc[oid].values, "k.-", alpha=.5, lw=.8, ms=4)
    axes[0].plot([], [], "g", label="virtual (continuous)"); axes[0].plot([], [], "k.-", label="real")
    axes[0].set_title(f"Continuous virtual trajectories vs real ({cl})")
    axes[0].set_xlabel("Day (continuous)"); axes[0].set_ylabel("size (mm^2)")
    axes[0].legend(); axes[0].grid(alpha=.3)

    # (2) counterfactual: embedding ON vs OFF (mean over 500), per clone
    ks_rows = []
    for cl in clones:
        on = vo.generate(cl, 500, tt, np.random.default_rng(1), intervention=True)
        off = vo.generate(cl, 500, tt, np.random.default_rng(1), intervention=False)
        axes[1].plot(tt, on.mean(0), "-", lw=2, label=f"{cl} embedded")
        axes[1].plot(tt, off.mean(0), "--", lw=1.5, alpha=.7)
        # d30 KS validation
        real_d30 = wide.loc[vo.clone[vo.clone == cl].index, 30].values
        virt_d30 = vo.generate(cl, 500, np.array([30.0]), rng)[:, 0]
        ks_rows.append({"clone": cl, "d30_KS_p": ks_2samp(real_d30, virt_d30).pvalue})
    axes[1].axvline(EMBED_DAY, color="r", ls=":", lw=1)
    axes[1].set_title("Counterfactual: embedding ON (solid) vs OFF (dashed)\n(model-based; OFF = continue 1st phase)")
    axes[1].set_xlabel("Day"); axes[1].set_ylabel("size (mm^2)"); axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)

    # (3) leave-one-day-out interpolation error
    axes[2].bar(range(len(days)), lodo, color=["0.7" if d in (days[0], days[-1]) else "tab:blue" for d in days])
    axes[2].set_xticks(range(len(days))); axes[2].set_xticklabels(days.astype(int))
    axes[2].axhline(np.median(interior), color="r", ls="--", label=f"interior median {np.median(interior):.0f}%")
    axes[2].set_title("Leave-one-day-out interpolation MAPE\n(grey = endpoints = extrapolation)")
    axes[2].set_xlabel("held-out Day"); axes[2].set_ylabel("MAPE (%)"); axes[2].legend(); axes[2].grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(RESULTS / "virtual_organoid_continuous.png", dpi=600)

    res = pd.DataFrame(ks_rows)
    res.to_csv(RESULTS / "virtual_organoid_continuous.csv", index=False)
    print(f"continuous basis fit: piecewise-linear, knots {KNOTS}")
    print(f"leave-one-day-out interpolation MAPE: interior median = {np.median(interior):.1f}% "
          f"(endpoints d2={lodo[0]:.0f}%, d30={lodo[-1]:.0f}% are extrapolation)")
    print("d30 KS p (real vs virtual):")
    print(res.round(3).to_string(index=False))
    print(f"all d30 KS p>0.05: {bool((res.d30_KS_p>0.05).all())}")
    print("saved virtual_organoid_continuous.png, virtual_organoid_continuous.csv")


if __name__ == "__main__":
    main()
