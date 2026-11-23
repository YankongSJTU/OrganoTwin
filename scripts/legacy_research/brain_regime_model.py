"""Regime-aware prediction of brain-organoid growth.

The 2nd growth phase is triggered by Matrigel embedding (~d12) and is relatively
stereotyped within a clone. So instead of extrapolating one organoid's early
curve (which fails, see brain_predict_horizon), we predict its post-embedding
trajectory as:

    pred_size(day) = size(d12) * clone_template(day)

where clone_template is the mean fold-change-from-d12 curve of the OTHER
organoids of the same clone (leave-one-out -> honest evaluation).

Benchmarked on the early->late task (fit on days<=12, predict days>12) against:
  - single logistic (textbook growth curve)
  - persistence (assume no further growth after d12)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS
from brain_growth import load, logistic

ANCHOR = 12
LATE = [16, 19, 22, 25, 30]


def mape(pred, actual):
    return np.mean(np.abs(np.asarray(pred) - np.asarray(actual)) / np.asarray(actual)) * 100


def predict_logistic(s):
    t, y = s.Day.values.astype(float), s.size_mm2.values
    tr = t <= ANCHOR
    popt, _ = curve_fit(logistic, t[tr], y[tr], p0=[y.max() * 1.2, 0.2, 12],
                        bounds=([y.max() * 0.4, 0.01, -20], [y.max() * 10, 2, 60]),
                        maxfev=20000)
    return logistic(np.array(LATE, float), *popt)


def main():
    g = load()
    # fold-change-from-d12 per organoid, on the common day grid
    wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")
    clone = g.drop_duplicates("org_id").set_index("org_id")["Clone"]
    fold = wide.div(wide[ANCHOR], axis=0)            # size(day)/size(d12)

    rows = []
    for oid in wide.index:
        cl = clone[oid]
        actual = wide.loc[oid, LATE].values
        anchor_size = wide.loc[oid, ANCHOR]

        # leave-one-out clone template
        peers = clone[(clone == cl) & (clone.index != oid)].index
        template = fold.loc[peers, LATE].mean(axis=0).values
        pred_regime = anchor_size * template

        pred_persist = np.full(len(LATE), anchor_size)
        pred_log = predict_logistic(g[g.org_id == oid])

        rows.append({"org_id": oid, "clone": cl,
                     "regime_mape": mape(pred_regime, actual),
                     "logistic_mape": mape(pred_log, actual),
                     "persist_mape": mape(pred_persist, actual)})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "brain_regime_compare.csv", index=False)

    med = res[["regime_mape", "logistic_mape", "persist_mape"]].median()

    # ---- figure: boxplot comparison + example trajectories ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    labels = ["regime-aware\n(clone template)", "single\nlogistic", "persistence\n(no growth)"]
    ax1.boxplot([res.regime_mape, res.logistic_mape, res.persist_mape], labels=labels,
                showmeans=True)
    for i, k in enumerate(["regime_mape", "logistic_mape", "persist_mape"], 1):
        ax1.text(i, med[k] + 2, f"med {med[k]:.0f}%", ha="center", fontsize=9, weight="bold")
    ax1.set_ylabel("forecast MAPE on days 16-30 (%)")
    ax1.set_title("Predicting late size from data up to d12 (n=64, leave-one-out)")
    ax1.grid(alpha=.3, axis="y")

    # example: pick the organoid closest to median regime improvement
    res2 = res.assign(impr=res.logistic_mape - res.regime_mape).sort_values("impr")
    oid = int(res2.iloc[len(res2) // 2]["org_id"])
    s = g[g.org_id == oid].sort_values("Day")
    cl = clone[oid]
    peers = clone[(clone == cl) & (clone.index != oid)].index
    template = fold.loc[peers, LATE].mean(axis=0).values
    ax2.plot(s.Day, s.size_mm2, "ko-", label="actual")
    ax2.axvspan(2, ANCHOR, color="0.9"); ax2.axvline(ANCHOR, color="r", ls="--", lw=1)
    ax2.plot(LATE, wide.loc[oid, ANCHOR] * template, "g^--", ms=9, label="regime-aware pred")
    ax2.plot(LATE, predict_logistic(s), "bs--", ms=8, label="logistic pred")
    ax2.set_title(f"Example org{oid:02d} ({cl})")
    ax2.set_xlabel("Day"); ax2.set_ylabel("size (mm^2)"); ax2.legend(); ax2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RESULTS / "brain_regime_compare.png", dpi=600)

    print("median forecast MAPE (days 16-30, predicting from data up to d12):")
    print(f"  regime-aware (clone template): {med.regime_mape:.1f}%")
    print(f"  single logistic             : {med.logistic_mape:.1f}%")
    print(f"  persistence (no growth)     : {med.persist_mape:.1f}%")
    print(f"\nregime-aware beats logistic on {(res.regime_mape < res.logistic_mape).mean()*100:.0f}% of organoids")
    print("per-clone regime-aware median MAPE:")
    print(res.groupby("clone")["regime_mape"].median().round(1).to_string())
    print("saved brain_regime_compare.png, brain_regime_compare.csv")


if __name__ == "__main__":
    main()
