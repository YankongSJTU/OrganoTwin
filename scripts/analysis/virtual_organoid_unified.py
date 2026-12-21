"""Unified VirtualOrganoid: generation (covariance) + intervention (regime).

Merges the two capabilities:
  - v2 generator: sample realistic individuals from a multivariate normal with a
    shrinkage-estimated covariance (here over the 10-feature morphology vector).
  - regime framework: an intervention (drug) is an additive shift in 'work space'
    (log for SIZE features -> multiplicative; identity for SHAPE -> additive),
    and that shift is transferable across cell lines.

One object can therefore GENERATE virtual control or treated organoids for any
(cell line, treatment, time) — including the treated response of a cell line the
drug regime was never trained on (generative cross-line transfer).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, MODEL_CELLLINE
from spheroid3d_morpho import load

MULT = ["Volume", "Area", "EquivalentDiameter", "Perimeter"]
ADD = ["Sphericity", "Circularity", "Solidity", "Compactness", "Convexity", "FeretAspectRatio"]
FEAT = MULT + ADD
TIMES = [24, 48, 96]


def to_work(df):
    W = df.copy()
    for f in MULT:
        W[f] = np.log(W[f])
    return W


def from_work(vec):
    out = vec.copy()
    out[:len(MULT)] = np.exp(out[:len(MULT)])
    return out


class VirtualOrganoid:
    def fit(self, df):
        W = to_work(df)
        # pooled within-group residual covariance (work space)
        resid = [sub[FEAT].values - sub[FEAT].values.mean(0)
                 for _, sub in W.groupby(["model", "treatment", "time_h"])]
        self.cov = LedoitWolf().fit(np.vstack(resid)).covariance_
        # group means (work space)
        self.mean = W.groupby(["model", "treatment", "time_h"])[FEAT].mean()
        self._W = W
        return self

    def regime(self, lines, time_pooled=True):
        """Drug modifier (work-space additive shift) learned from given lines."""
        shifts = []
        for m in lines:
            for t in TIMES:
                shifts.append(self.mean.loc[(m, "dox", t)].values -
                              self.mean.loc[(m, "control", t)].values)
        shifts = np.array(shifts)
        return shifts.mean(0)   # time-pooled, shared across lines

    def generate(self, line, treatment, time, n, regime_lines=None, rng=None):
        rng = rng or np.random.default_rng(0)
        mean_w = self.mean.loc[(line, "control", time)].values.copy()
        if treatment == "dox":
            src = regime_lines if regime_lines is not None else [line]
            mean_w = mean_w + self.regime(src)
        samp = rng.multivariate_normal(mean_w, self.cov, size=n)
        out = np.exp(samp[:, :len(MULT)])
        return np.column_stack([out, samp[:, len(MULT):]])   # back to natural units


def main():
    df = load()
    vo = VirtualOrganoid().fit(df)
    lines = sorted(df.model.unique())
    rng = np.random.default_rng(1)

    # ---- generative cross-line transfer: predict UNSEEN line's dox at 96h ----
    rows = []
    for held in lines:
        others = [m for m in lines if m != held]
        for t in TIMES:
            virt = vo.generate(held, "dox", t, 2000, regime_lines=others, rng=rng)
            vmean = virt.mean(0)
            real = df[(df.model == held) & (df.treatment == "dox") & (df.time_h == t)][FEAT].values
            rmean = real.mean(0)
            mape = np.mean(np.abs(vmean - rmean) / np.abs(rmean)) * 100
            lo, hi = np.percentile(virt, 10, 0), np.percentile(virt, 90, 0)
            coverage = np.mean((real >= lo) & (real <= hi)) * 100
            rows.append({"line": MODEL_CELLLINE[held].split()[0], "time_h": t,
                         "transfer_mape": mape, "band_coverage_pct": coverage})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "virtual_organoid_unified.csv", index=False)

    # ---- card: held-out A375 @96h, real dox points over virtual band ----
    held = "B"; others = [m for m in lines if m != held]; t = 96
    ctrl_mean = df[(df.model == held) & (df.treatment == "control") & (df.time_h == t)][FEAT].mean().values
    virt = vo.generate(held, "dox", t, 4000, regime_lines=others, rng=rng)
    real = df[(df.model == held) & (df.treatment == "dox") & (df.time_h == t)][FEAT].values
    vb = virt / ctrl_mean; rb = real / ctrl_mean
    xx = np.arange(len(FEAT))
    plt.rcParams.update({"font.size": 17, "axes.titlesize": 18, "axes.labelsize": 17,
                         "xtick.labelsize": 14, "ytick.labelsize": 15,
                         "legend.fontsize": 14})
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.axhline(1.0, color="k", ls=":", lw=1.2, label="control mean")
    ax.vlines(xx, np.percentile(vb, 10, 0), np.percentile(vb, 90, 0),
              color="#3b6ba5", lw=8, alpha=.35, label="virtual treated, 10-90%")
    ax.plot(xx, vb.mean(0), "_", ms=22, mew=2.8, color="#3b6ba5",
            label="virtual treated, mean")
    for k in range(rb.shape[0]):
        ax.plot(xx, rb[k], ".", ms=10, alpha=.85, color="k")
    ax.plot([], [], ".", color="k", ms=10, label="real treated spheroids (n=5)")
    ax.set_xticks(xx); ax.set_xticklabels(FEAT, rotation=40, ha="right")
    ax.set_ylabel("feature value relative to control")
    ax.set_title(f"Generate-and-intervene: virtual treated "
                 f"{MODEL_CELLLINE[held]} spheroid ({t} h, doxorubicin)\n"
                 f"(own control baseline x drug regime learned from the other "
                 f"lines; real points overlaid)")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(RESULTS / "virtual_organoid_unified.png", dpi=600)

    print(res.round(1).to_string(index=False))
    print("\nmedian over lines, by time:")
    print(res.groupby("time_h")[["transfer_mape", "band_coverage_pct"]].median().round(1).to_string())
    print("saved virtual_organoid_unified.png, virtual_organoid_unified.csv")


if __name__ == "__main__":
    main()
