"""Dynamic fitting + forecasting demo.

For each clean well we fit an exponential-approach closure model to the EARLY
part of the timeseries and forecast the rest, to show the data supports
dynamic prediction of wound behaviour.

    W(t) = Winf + (W0 - Winf) * exp(-k t)

  k     closure/loss rate (1/frame)
  Winf  plateau (asymptotic cell-free fraction)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS

FIT_FRAC = 0.6          # fit on first 60% of timepoints, forecast the rest
ARTIFACT_WELLS = {"D08", "D09", "D10"}   # sharp step jumps = acquisition artifact


def model(t, w0, winf, k):
    return winf + (w0 - winf) * np.exp(-k * t)


def fit_well(t, w):
    p0 = [w[0], w[-1], 0.1]
    bounds = ([0, 0, 0], [1, 1, 5])
    popt, _ = curve_fit(model, t, w, p0=p0, bounds=bounds, maxfev=20000)
    return popt


def main():
    df = pd.read_csv(RESULTS / "wound_timeseries.csv")
    df = df[~df.well.isin(ARTIFACT_WELLS)]

    records = []
    # representative clean wells, one per remaining dose, for the figure
    rep_wells = (df.sort_values("dose_mg_ml")
                   .groupby("dose_mg_ml")["well"].first().tolist())

    plt.rcParams.update({"font.size": 17, "axes.titlesize": 18, "axes.labelsize": 17,
                         "xtick.labelsize": 14, "ytick.labelsize": 14,
                         "legend.fontsize": 13, "figure.titlesize": 19})
    reps = {}                                  # well -> (t, w, popt, dose, rmse)
    for well, g in df.groupby("well"):
        g = g.sort_values("timepoint")
        t = g.timepoint.values.astype(float)
        w = g.wound_frac.values
        n_fit = int(len(t) * FIT_FRAC)
        try:
            popt = fit_well(t[:n_fit], w[:n_fit])
        except Exception as e:
            print("fit failed", well, e); continue
        pred = model(t, *popt)
        rmse_fc = float(np.sqrt(np.mean((pred[n_fit:] - w[n_fit:]) ** 2)))
        records.append({"well": well, "dose_mg_ml": g.dose_mg_ml.iloc[0],
                        "W0": popt[0], "Winf": popt[1], "k": popt[2],
                        "forecast_rmse": rmse_fc})
        if well in rep_wells:
            reps[well] = (t, w, popt, g.dose_mg_ml.iloc[0], rmse_fc)

    # ---- single merged axes: one representative well per dose, dose-colored ----
    order = sorted(reps, key=lambda k: reps[k][3])
    cols = plt.cm.viridis(np.linspace(0.08, 0.85, len(order)))
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    t0 = reps[order[0]][0]
    n0 = int(len(t0) * FIT_FRAC)
    ax.axvspan(t0[0], t0[n0 - 1], color="0.92", label="fit window")
    ax.axvline(t0[n0 - 1], color="r", ls="--", lw=1.6, label="forecast boundary")
    for well, c in zip(order, cols):
        t, w, popt, dose, rmse = reps[well]
        tt = np.linspace(t.min(), t.max(), 200)
        ax.plot(tt, model(tt, *popt), "-", lw=2.2, color=c)
        ax.plot(t, w, "o", ms=7, color=c,
                label=f"{dose:g} mg/ml (RMSE {rmse:.3f})")
    ax.set_xlabel("timepoint"); ax.set_ylabel("wound fraction")
    ax.set_title("Scratch assay: early-frame fit (grey window) → later-frame forecast\n"
                 "(one representative well per secretome dose)")
    ax.grid(alpha=.3); ax.legend(title="dose")
    fig.tight_layout(); fig.savefig(RESULTS / "fit_forecast.png", dpi=600)

    res = pd.DataFrame(records).sort_values(["dose_mg_ml", "well"])
    res.to_csv(RESULTS / "fit_params.csv", index=False)
    print(res.round(4).to_string(index=False))
    print("\nmedian forecast RMSE:", round(res.forecast_rmse.median(), 4))
    print("saved fit_forecast.png, fit_params.csv")


if __name__ == "__main__":
    main()
