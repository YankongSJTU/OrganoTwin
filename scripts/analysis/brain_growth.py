"""Longitudinal brain-organoid growth: trajectories + early->late prediction.

Dataset: data/brainOrganoid (Zenodo 10301912). 64 organoids tracked by id over
10 days (d2..d30), 4 clones, imaged by 2 labs. The metadata CSV already gives a
per-image organoid size (um^2); we average the two labs per (organoid, day).

This is TRUE longitudinal data (same organoid over time), so we can:
  - fit a growth model per organoid,
  - and test dynamic prediction: fit on EARLY days, forecast LATE days.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, DATA

CSV = DATA / "brainOrganoid" / "extracted" / "data" / "dataset_overview.csv"
EARLY_MAX_DAY = 12          # fit on days <=12, forecast days >12


def load():
    df = pd.read_csv(CSV)
    df["size_mm2"] = df["org_size_mikrometer2"] / 1e6
    # average the two labs per organoid-day
    g = (df.groupby(["org_id", "Clone", "Day"], as_index=False)["size_mm2"].mean())
    return g.sort_values(["org_id", "Day"])


def logistic(t, K, r, t0):
    return K / (1 + np.exp(-r * (t - t0)))


def main():
    g = load()
    clones = sorted(g.Clone.unique())
    colors = dict(zip(clones, plt.cm.tab10(np.linspace(0, 1, len(clones)))))

    # ---- (1) trajectories: all organoids + per-clone mean ----
    plt.rcParams.update({"font.size": 21, "axes.titlesize": 23, "axes.labelsize": 21,
                         "xtick.labelsize": 18, "ytick.labelsize": 18,
                         "legend.fontsize": 17, "legend.title_fontsize": 18})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    for oid, s in g.groupby("org_id"):
        ax1.plot(s.Day, s.size_mm2, "-", color=colors[s.Clone.iloc[0]], alpha=.3, lw=.9)
    for cl in clones:
        m = g[g.Clone == cl].groupby("Day")["size_mm2"].agg(["mean", "sem"])
        ax2.errorbar(m.index, m["mean"], yerr=m["sem"], fmt="o-", color=colors[cl],
                     capsize=4, lw=2.4, markersize=9, label=cl)
    ax1.set_title("All 64 organoids (color = clone)")
    ax2.set_title("Per-clone mean growth (± sem)")
    for ax in (ax1, ax2):
        ax.set_xlabel("Day"); ax.set_ylabel("organoid size (mm$^2$)"); ax.grid(alpha=.3)
    ax2.legend(title="clone")
    fig.tight_layout(); fig.savefig(RESULTS / "brain_growth_trajectories.png", dpi=600)

    # ---- (2) per-organoid logistic fit + early->late forecast ----
    rows = []
    examples = []
    for oid, s in g.groupby("org_id"):
        s = s.sort_values("Day")
        t, y = s.Day.values.astype(float), s.size_mm2.values
        early = s.Day <= EARLY_MAX_DAY
        if early.sum() < 3 or (~early.values).sum() < 1:
            continue
        try:
            p0 = [max(y) * 1.2, 0.2, 10]
            popt, _ = curve_fit(logistic, t[early.values], y[early.values], p0=p0,
                                bounds=([y.max() * 0.5, 0.01, -20], [y.max() * 10, 2, 60]),
                                maxfev=20000)
        except Exception:
            continue
        pred = logistic(t[~early.values], *popt)
        actual = y[~early.values]
        mape = np.mean(np.abs(pred - actual) / np.maximum(actual, 1e-6)) * 100
        rows.append({"org_id": oid, "clone": s.Clone.iloc[0],
                     "K_plateau_mm2": popt[0], "r_rate": popt[1], "t0_day": popt[2],
                     "n_forecast": int((~early.values).sum()), "forecast_mape": mape})
        examples.append((oid, s.Clone.iloc[0], t, y, popt, early.values))

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "brain_growth_fit.csv", index=False)

    # ---- (3) example forecast panels ----
    pick = sorted(examples, key=lambda e: e[0])[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (oid, cl, t, y, popt, early) in zip(axes.ravel(), pick):
        ax.axvspan(t[early].min(), EARLY_MAX_DAY, color="0.9")
        ax.plot(t[early], y[early], "ko", label="fit (early)")
        ax.plot(t[~early], y[~early], "r^", ms=8, label="actual (late)")
        tt = np.linspace(t.min(), t.max(), 100)
        ax.plot(tt, logistic(tt, *popt), "b-", label="logistic")
        ax.axvline(EARLY_MAX_DAY, color="r", ls="--", lw=1)
        mape = np.mean(np.abs(logistic(t[~early], *popt) - y[~early]) / y[~early]) * 100
        ax.set_title(f"org{oid:02d} ({cl})  forecast MAPE={mape:.0f}%", fontsize=9)
        ax.set_xlabel("Day"); ax.set_ylabel("size (mm^2)"); ax.grid(alpha=.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Dynamic prediction: fit growth on days<= {EARLY_MAX_DAY} (grey), forecast later days (red)")
    fig.tight_layout(); fig.savefig(RESULTS / "brain_growth_forecast.png", dpi=600)

    print(f"organoids with usable trajectory: {len(res)}")
    print(f"median forecast MAPE (predict late days from early): {res.forecast_mape.median():.1f}%")
    print("\nper-clone median forecast MAPE:")
    print(res.groupby("clone")["forecast_mape"].median().round(1).to_string())
    print("\nper-clone plateau size K (mm^2) & growth rate r:")
    print(res.groupby("clone")[["K_plateau_mm2", "r_rate"]].median().round(3).to_string())
    print("saved brain_growth_trajectories.png, brain_growth_forecast.png, brain_growth_fit.csv")


if __name__ == "__main__":
    main()
