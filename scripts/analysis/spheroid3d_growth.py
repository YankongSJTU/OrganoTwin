"""3D spheroid growth dynamics from the real light-sheet morphology features.

Input: data/spheroid3D_features/Features_um.csv  (AnaSP features, physical um)
Design: models A / B / C (the three tumour lines, internal coding) x
        treatment control vs doxorubicin ('+') x timepoints 24/48/96h x 5 reps.

We treat Volume / EquivalentDiameter as the growth readout, build population
growth trajectories, and fit exponential growth  V(t) = V0 * exp(g * t)
to get a growth rate g and doubling time per group, then compare control vs dox.

NOTE: this is cross-sectional (different spheroids per timepoint), so trajectories
are population means, not single-object timelapse.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, MODEL_CELLLINE, DATA

FEAT = DATA / "spheroid3D_features" / "Features_um.csv"


def load():
    df = pd.read_csv(FEAT, sep=";", decimal=",")
    df = df.dropna(subset=["MaskName"])
    code = df["MaskName"].str.extract(r"^([ABC])(\+?)_(\d+)h_")
    df["model"] = code[0]
    df["treatment"] = np.where(code[1] == "+", "dox", "control")
    df["time_h"] = code[2].astype(int)
    return df


def expo(t, v0, g):
    return v0 * np.exp(g * t)


def main():
    df = load()
    metric = "Volume"

    # ---- growth-rate fit per (model, treatment) ----
    rows = []
    for (m, tr), g in df.groupby(["model", "treatment"]):
        t = g["time_h"].values.astype(float)
        v = g[metric].values.astype(float)
        popt, _ = curve_fit(expo, t, v, p0=[v.min(), 0.01],
                            bounds=([0, -0.2], [1e9, 0.2]), maxfev=20000)
        v0, gr = popt
        dt = np.log(2) / gr if gr > 0 else np.inf
        rows.append({"model": m, "treatment": tr, "V0": v0,
                     "growth_rate_per_h": gr,
                     "doubling_time_h": dt})
    fit = pd.DataFrame(rows)
    fit.to_csv(RESULTS / "spheroid3d_growth_fit.csv", index=False)

    # ---- figure: single standalone axes, 3 models together ----
    plt.rcParams.update({"font.size": 17, "axes.titlesize": 18, "axes.labelsize": 17,
                         "xtick.labelsize": 14, "ytick.labelsize": 14,
                         "legend.fontsize": 11})
    models = sorted(df.model.unique())
    MODEL_COLOR = {"A": "#3b6ba5", "B": "#4c9a63", "C": "#e6862e"}
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for m in models:
        ln = MODEL_CELLLINE[m].split()[0]
        for tr, mk, ls in (("control", "o", "-"), ("dox", "s", "--")):
            g = df[(df.model == m) & (df.treatment == tr)]
            agg = g.groupby("time_h")[metric].agg(["mean", "std"])
            r = fit[(fit.model == m) & (fit.treatment == tr)].iloc[0]
            tt = np.linspace(24, 96, 50)
            ax.plot(tt, expo(tt, r.V0, r.growth_rate_per_h), ls, lw=2,
                    color=MODEL_COLOR[m], alpha=.85)
            ax.errorbar(agg.index, agg["mean"], yerr=agg["std"], fmt=mk, ms=8,
                        elinewidth=1.6, capsize=4, color=MODEL_COLOR[m],
                        label=f"{ln} {tr} (Td={r.doubling_time_h:.0f}h)")
    ax.set_xlabel("time (h)")
    ax.set_ylabel("spheroid Volume ($\\mu m^3$)")
    ax.set_title("Spheroid growth: control vs doxorubicin (mean±sd, exponential fits)")
    ax.grid(alpha=.3)
    ax.legend(ncol=2, loc="upper left")
    fig.tight_layout(); fig.savefig(RESULTS / "spheroid3d_growth.png", dpi=600)

    print(fit.round(4).to_string(index=False))
    print("\nsaved spheroid3d_growth.png, spheroid3d_growth_fit.csv")


if __name__ == "__main__":
    main()
