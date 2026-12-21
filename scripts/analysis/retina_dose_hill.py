"""Dose-axis regime parameterization: Hill/EC50 on retinal-organoid data.

Gap closed here: the regime shift was previously a discrete per-dose template.
We now parameterize it as a SMOOTH FUNCTION OF DOSE and test whether it can
interpolate to a dose never seen in training.

Model: for each timepoint t, population effect
    E(d, t) = mean log-area(dose=d, t) - mean log-area(dose=0, t)   (<=0 = suppression)
fitted with the inhibitory Hill function
    E(d) = -Emax(t) * d^n / (EC50(t)^n + d^n),        E(0) = 0 by construction.

Validation (leave-one-dose-out, LODOSE): hold out dose d* in {1,2,4} nM; fit
Hill per timepoint on the remaining doses; predict each held-out individual's
late trajectory (t > 72) as
    pred_i(t) = A_i(72) * exp( m_hat(t,d*) - m_hat(72,d*) ).
Baselines: control template (ignore dose) and nearest-dose template.

Run:  cd scripts/analysis && python -I retina_dose_hill.py
Self-contained on purpose (no sibling imports) so it runs under python -I.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import DATA

CSV = DATA / "retinaOrganoid" / "Extended_Data_2.csv"
RESULTS = Path(__file__).resolve().parent.parent / "results"
GRID = np.arange(12, 145, 12)          # 12 aligned timepoints (loops 12..144)
DOSE_MAP = {"0nM": 0, "1nM": 1, "2nM": 2, "4nM": 4}
DOSES = [0, 1, 2, 4]
ANCHOR = 5                              # GRID[5] = 72, same protocol as retina_external
LATE = list(range(6, 12))               # t = 84..144


def prep():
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
        meta.append((org, s.dose.iloc[0]))
    return np.array(rows), pd.DataFrame(meta, columns=["org", "dose"])


def hill(d, emax, ec50, n=1.0):
    return -emax * d**n / (ec50**n + d**n)


def fit_hill(d, eff, n_free):
    """Fit inhibitory Hill to (nonzero doses, effects). Returns params or None."""
    if n_free:
        f = lambda d, emax, ec50, n: hill(d, emax, ec50, n)
        p0, bounds = (0.5, 2.0, 1.0), ([1e-3, 0.05, 0.3], [3.0, 50.0, 4.0])
    else:
        f = lambda d, emax, ec50: hill(d, emax, ec50, 1.0)
        p0, bounds = (0.5, 2.0), ([1e-3, 0.05], [3.0, 50.0])
    try:
        return curve_fit(f, d, eff, p0=p0, bounds=bounds, maxfev=20000)[0]
    except Exception:
        return None


def interp_effect(d, train_d, train_e):
    """Effect at dose d from training (dose, effect) points: log-dose monotone
    interpolation between bracketing doses, linear from origin below the smallest
    training dose, saturating (flat) above the largest."""
    if d <= 0:
        return 0.0
    o = np.argsort(train_d)
    td, te = np.asarray(train_d, float)[o], np.asarray(train_e, float)[o]
    if d >= td.max():
        return te[-1]
    if d <= td.min():
        return te[0] * d / td.min()
    return float(np.interp(np.log(d), np.log(td), te))


def main():
    A, M = prep()
    L = np.log(A)
    dose = M.dose.values
    print(f"organoids used: {len(A)} | doses: {dict(M.dose.value_counts().sort_index())}")

    # population mean log-area per dose, and effect vs control, per timepoint
    m = np.stack([L[dose == d].mean(0) for d in DOSES])       # (4, 12)
    eff = m - m[0]                                            # row d = E(d, t)

    # ---- (1) full-data per-timepoint Hill fits (3 nonzero doses, n free) ----
    dnz = np.array([d for d in DOSES if d > 0], float)
    P = np.full((len(GRID), 3), np.nan)                       # emax, ec50, n per t
    for j in range(len(GRID)):
        p = fit_hill(dnz, eff[1:, j], n_free=True)
        if p is not None:
            P[j] = p
    # bootstrap 95% CI (resample individuals within each dose)
    rng = np.random.default_rng(0)
    Boot = np.full((200, len(GRID), 3), np.nan)
    for b in range(200):
        idx = [rng.integers(0, (dose == d).sum(), (dose == d).sum()) for d in DOSES]
        mb = np.stack([L[dose == d][k].mean(0) for d, k in zip(DOSES, idx)])
        for j in range(len(GRID)):
            p = fit_hill(dnz, (mb - mb[0])[1:, j], n_free=True)
            if p is not None:
                Boot[b, j] = p
    lo, hi = np.nanpercentile(Boot, [2.5, 97.5], axis=0)      # (2, 12, 3)

    # ---- (2) leave-one-dose-out interpolation to an UNSEEN dose ----
    res = []
    per_ind = []
    for dstar in (1, 2, 4):
        rem = [d for d in DOSES if d != dstar and d > 0]
        rem_row = [DOSES.index(d) for d in rem]                # dose value -> row in eff/m
        n_free = len(rem) >= 3                                 # 2 nonzero -> fix n=1
        mhat = np.full(len(GRID), np.nan)                      # Hill-predicted mean log-area at d*
        for j in range(len(GRID)):
            p = fit_hill(np.array(rem, float), eff[rem_row, j], n_free=n_free)
            if p is not None:
                mhat[j] = m[0, j] + hill(dstar, *p)
        dnear = min(rem, key=lambda d: abs(d - dstar))
        nr = DOSES.index(dnear)
        minterp = np.array([m[0, j] + interp_effect(dstar, rem, eff[rem_row, j])
                            for j in range(len(GRID))])
        fold = {
            "Hill(unseen dose)": np.exp(mhat - mhat[ANCHOR]),
            "log-dose interp (saturating)": np.exp(minterp - minterp[ANCHOR]),
            "nearest-dose template": np.exp(m[nr] - m[nr, ANCHOR]),
            "control template (ignore dose)": np.exp(m[0] - m[0, ANCHOR]),
        }
        sel = dose == dstar
        for name, f in fold.items():
            pred = A[sel, ANCHOR][:, None] * f[LATE][None, :]
            mape = np.median(np.abs(pred - A[sel][:, LATE]) / A[sel][:, LATE], axis=1) * 100
            res.append({"held-out dose": f"{dstar} nM", "model": name,
                        "median MAPE": np.median(mape), "n": int(sel.sum())})
            per_ind.append(pd.DataFrame({"held-out dose": f"{dstar} nM", "model": name,
                                         "mape": mape, "org_idx": np.flatnonzero(sel)}))
    R = pd.DataFrame(res)
    piv = R.pivot(index="model", columns="held-out dose", values="median MAPE")
    piv["mean"] = piv.mean(axis=1)
    pd.concat(per_ind, ignore_index=True).to_csv(
        RESULTS / "retina_dose_hill_lodo_per_individual.csv", index=False)

    # ---- save ----
    pd.DataFrame(P, columns=["Emax", "EC50", "n"], index=GRID).rename_axis("t").to_csv(
        RESULTS / "retina_dose_hill_params.csv")
    R.to_csv(RESULTS / "retina_dose_hill_lodo.csv", index=False)

    # ---- figure: 2x2 plate + four letterless standalone panels ----
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    blues = plt.cm.Blues(np.linspace(0.45, 0.85, 4))          # ordered time = one hue, light->dark
    tshow = [5, 7, 9, 11]                                     # loops 72/96/120/144: only where the
    # dose effect is established -- earlier fits are boundary artefacts (Emax pinned, EC50>max dose)
    dd = np.linspace(0, 5, 200)

    # EC50/Emax are only identifiable once the dose effect is established at an
    # INTERIOR dose (2 nM) -- requiring signal only at the top dose admits
    # unidentifiable boundary fits (Emax pinned at its bound, huge EC50)
    supp2 = (1 - np.exp(eff[DOSES.index(2)])) * 100          # suppression at 2 nM per t
    est = supp2 > 5                                           # effect-established mask
    jj = est & ~np.isnan(P[:, 1])

    def draw_fits(ax, letter=True):
        for k, j in enumerate(tshow):
            if np.isnan(P[j]).any():
                continue
            ax.plot(dd, (1 - np.exp(hill(dd, *P[j]))) * 100, color=blues[k], lw=2,
                    label=f"loop {GRID[j]}")
            ax.plot(dnz, (1 - np.exp(eff[1:, j])) * 100, "o", color=blues[k], ms=6)
        ax.set_xlabel("morphogen dose (nM)"); ax.set_ylabel("growth suppression vs 0 nM (%)")
        ax.set_title("(a) Dose-response fits: inhibitory Hill" if letter
                     else "Dose-response fits: inhibitory Hill")
        ax.legend(title="timepoint", fontsize=12); ax.grid(alpha=.3)

    def draw_ec50(ax, letter=True):
        ax.fill_between(GRID[jj], lo[jj, 1], hi[jj, 1], alpha=.25, label="95% bootstrap CI")
        ax.plot(GRID[jj], P[jj, 1], "o-", lw=2, ms=5)
        ax.set_xlabel("timepoint (loop)"); ax.set_ylabel("EC50 (nM)")
        ax.set_title("(b) EC50(t)  [estimable where supp@2nM>5%]" if letter
                     else "EC50(t)  [estimable where suppression at 2 nM > 5%]")
        ax.legend(fontsize=12); ax.grid(alpha=.3)

    def draw_emax(ax, letter=True):
        supp = (1 - np.exp(-P[:, 0])) * 100
        SuppB = (1 - np.exp(-Boot[:, :, 0])) * 100
        slo, shi = np.nanpercentile(SuppB, [2.5, 97.5], axis=0)
        ax.fill_between(GRID[jj], slo[jj], np.minimum(shi[jj], 100), alpha=.25,
                        label="95% bootstrap CI")
        ax.plot(GRID[jj], supp[jj], "o-", lw=2, ms=5, color="tab:red")
        ax.set_ylim(0, min(100, max(30, np.nanmax(np.minimum(shi[jj], 100))) * 1.15))
        ax.set_xlabel("timepoint (loop)"); ax.set_ylabel("max suppression Emax (%)")
        ax.set_title("(c) Emax(t)  [same mask as EC50]" if letter
                     else "Max suppression Emax(t)  [same mask as EC50]")
        ax.legend(fontsize=12); ax.grid(alpha=.3)

    def draw_lodose(ax, letter=True):
        models = piv.index.tolist()
        cols = ["tab:blue", "tab:red", "tab:orange", "tab:green"]
        x = np.arange(len(piv.columns) - 1)
        w = 0.20
        for k, mo in enumerate(models):
            v = piv.loc[mo, piv.columns[:-1]].values
            bars = ax.bar(x + (k - 1.5) * w, v, w, color=cols[k], label=mo)
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, val + .3, f"{val:.1f}",
                        ha="center", fontsize=12)
        ax.set_xticks(x); ax.set_xticklabels(piv.columns[:-1])
        ax.set_ylabel("late-trajectory MAPE (%)  (median of individuals)")
        ax.set_ylim(0, piv[piv.columns[:-1]].values.max() * 1.3)
        ax.set_title("(d) Leave-one-dose-out: predicting an unseen dose" if letter
                     else "Leave-one-dose-out: predicting an unseen dose")
        ax.legend(fontsize=12, ncol=2, loc="upper left", framealpha=.9)
        ax.grid(alpha=.3, axis="y")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    draw_fits(axes[0, 0]); draw_ec50(axes[0, 1])
    draw_emax(axes[1, 0]); draw_lodose(axes[1, 1])
    fig.suptitle("Dose-axis regime: Hill/EC50 parameterization on retinal organoids "
                 f"(n={len(A)}, doses 0/1/2/4 nM)")
    fig.tight_layout()
    fig.savefig(RESULTS / "retina_dose_hill.png", dpi=600)
    plt.close(fig)

    # standalone letterless panels (compose_figures.py assembles plates)
    for name, fn in (("dose_fits.png", draw_fits), ("dose_ec50.png", draw_ec50),
                     ("dose_emax.png", draw_emax), ("dose_lodose.png", draw_lodose)):
        fig2, ax2 = plt.subplots(figsize=(7.2, 5.2))
        fn(ax2, letter=False)
        fig2.tight_layout()
        fig2.savefig(RESULTS / name, dpi=600)
        plt.close(fig2)

    fig.savefig(RESULTS / "retina_dose_hill.png", dpi=600)

    print("\n(1) Hill params by timepoint (Emax=log-unit, EC50 nM, n):")
    print(pd.DataFrame(P, columns=["Emax", "EC50", "n"], index=GRID).round(3).to_string())
    print("\n(2) Leave-one-dose-out MAPE (lower = better):")
    print(piv.round(1).to_string())
    print("\nsaved retina_dose_hill.png, retina_dose_hill_params.csv, retina_dose_hill_lodo.csv")


if __name__ == "__main__":
    main()
