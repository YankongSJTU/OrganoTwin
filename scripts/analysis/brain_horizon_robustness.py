"""Horizon-resolved error, calibration and cross-site robustness for the brain
early->late forecast: how the error grows with forecast horizon, whether the
predictive band is calibrated, and whether the regime template survives a
change of imaging site.

Same task / protocol as brain_baselines.py (fit on days <= 12, predict
{16, 19, 22, 25, 30}; leave-one-organoid-out, n = 64), but:
  (1) error is recorded PER TARGET DAY, not pooled over days 16-30
  (2) the regime model gets a predictive band (10-90% peer fold quantiles) and
      its empirical coverage is measured per target day
  (3) the 64 organoids were each imaged by two laboratories (LabA / LabB); the
      clone template learned from one site is used to forecast the OTHER site's
      measurements -> acquisition-robustness check against the site-to-site
      measurement noise floor.

Outputs (results/): brain_horizon_curve.csv, brain_horizon_curve.png,
brain_horizon_coverage.csv, brain_horizon_coverage.png,
brain_cross_site.csv, brain_cross_site.png
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.model_selection import LeaveOneOut
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS
from brain_growth import CSV, logistic

EARLY = [2, 5, 8, 10, 12]
LATE = [16, 19, 22, 25, 30]
HORIZON = [d - 12 for d in LATE]            # days ahead of the d12 anchor
MODELS = ["regime(clone)", "kNN-traj", "RandomForest", "regime(global)",
          "logistic", "persistence", "GP"]
MODEL_COLOR = {            # identical to brain_baselines.py (Fig 3d palette)
    "regime(clone)":  "#3b6ba5",
    "regime(global)": "#7fa6c9",
    "kNN-traj":       "#4c9a63",
    "RandomForest":   "#e6862e",
    "logistic":       "#7d5fc6",
    "persistence":    "#c99700",
    "GP":             "#c05a8e",
}


def load_by_lab():
    df = pd.read_csv(CSV)
    df["size_mm2"] = df["org_size_mikrometer2"] / 1e6
    return df


def pct_err(pred, actual):
    """absolute percentage error, elementwise"""
    return np.abs(pred - actual) / actual * 100


# ----------------------------------------------------------------------------
# (1) horizon-resolved error, 7 models, LOO
# ----------------------------------------------------------------------------
def horizon_curve(wide, clone):
    ids = wide.index.values
    Xe = np.log(wide[EARLY].values)
    Yl = wide[LATE].values
    Yl_log = np.log(Yl)
    foldL = (wide[LATE].div(wide[12], axis=0)).values
    err = {m: np.full((len(ids), len(LATE)), np.nan) for m in MODELS}

    for tr, te in LeaveOneOut().split(ids):
        i = te[0]
        anchor = wide.iloc[i][12]
        actual = Yl[i]
        err["persistence"][i] = pct_err(np.full(len(LATE), anchor), actual)
        t = np.array(EARLY, float); y = np.exp(Xe[i])
        try:
            p, _ = curve_fit(logistic, t, y, p0=[y.max() * 1.2, .2, 12],
                             bounds=([y.max() * .4, .01, -20], [y.max() * 10, 2, 60]),
                             maxfev=20000)
            err["logistic"][i] = pct_err(logistic(np.array(LATE, float), *p), actual)
        except Exception:
            pass
        cl = clone.iloc[i]
        same = [j for j in tr if clone.iloc[j] == cl]
        err["regime(clone)"][i] = pct_err(anchor * foldL[same].mean(0), actual)
        err["regime(global)"][i] = pct_err(anchor * foldL[tr].mean(0), actual)
        knn = KNeighborsRegressor(n_neighbors=5).fit(Xe[tr], Yl_log[tr])
        err["kNN-traj"][i] = pct_err(np.exp(knn.predict(Xe[i:i + 1])[0]), actual)
        rf = RandomForestRegressor(n_estimators=200, random_state=0).fit(Xe[tr], Yl_log[tr])
        err["RandomForest"][i] = pct_err(np.exp(rf.predict(Xe[i:i + 1])[0]), actual)
        kern = ConstantKernel(1.0) * RBF(10) + WhiteKernel(0.01)
        gp = GaussianProcessRegressor(kernel=kern, normalize_y=True, alpha=1e-6)
        gp.fit(t.reshape(-1, 1), Xe[i])
        err["GP"][i] = pct_err(np.exp(gp.predict(np.array(LATE, float).reshape(-1, 1))), actual)

    # median over organoids, per model x target day
    rows = []
    for m in MODELS:
        med = np.nanmedian(err[m], axis=0)
        q25 = np.nanpercentile(err[m], 25, axis=0)
        q75 = np.nanpercentile(err[m], 75, axis=0)
        for k, d in enumerate(LATE):
            rows.append({"model": m, "target_day": d, "horizon_days": HORIZON[k],
                         "median_APE": med[k], "q25": q25[k], "q75": q75[k]})
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "brain_horizon_curve.csv", index=False)
    return tab


# ----------------------------------------------------------------------------
# (2) regime-model predictive band (peer 10-90% fold quantiles) and coverage
# ----------------------------------------------------------------------------
def horizon_coverage(wide, clone):
    ids = wide.index.values
    foldL = (wide[LATE].div(wide[12], axis=0)).values
    lo = np.full((len(ids), len(LATE)), np.nan)
    hi = np.full((len(ids), len(LATE)), np.nan)
    inside = np.full((len(ids), len(LATE)), np.nan)
    for i, oid in enumerate(ids):
        cl = clone.iloc[i]
        same = [j for j in range(len(ids)) if j != i and clone.iloc[j] == cl]
        f = foldL[same]
        anchor = wide.iloc[i][12]
        lo[i] = anchor * np.percentile(f, 10, axis=0)
        hi[i] = anchor * np.percentile(f, 90, axis=0)
        actual = wide.loc[oid, LATE].values.astype(float)
        inside[i] = (actual >= lo[i]) & (actual <= hi[i])
    cov = np.nanmean(inside, axis=0) * 100
    width = np.nanmedian((hi - lo) / np.nanmedian(wide[LATE].values, axis=0), axis=0) * 100
    out = pd.DataFrame({"target_day": LATE, "horizon_days": HORIZON,
                        "coverage_pct": cov, "band_width_pct_of_median_size": width,
                        "nominal_pct": 80})
    out.to_csv(RESULTS / "brain_horizon_coverage.csv", index=False)
    return out


# ----------------------------------------------------------------------------
# (3) cross-site robustness: template from site X -> forecast site Y
# ----------------------------------------------------------------------------
def cross_site(df):
    clone = df.drop_duplicates("org_id").set_index("org_id")["Clone"]
    labs = ["LabA", "LabB"]
    W = {L: df[df.Imaging == L].pivot_table(index="org_id", columns="Day", values="size_mm2")
         for L in labs}
    ids = sorted(set(W["LabA"].dropna().index) & set(W["LabB"].dropna().index))

    def loo_err(Wtpl, Wanc, Wtgt):
        """template+anchor from Wtpl/Wanc, scored on Wtgt (same organoid ids)"""
        fold = Wtpl[LATE].div(Wtpl[12], axis=0)
        errs = np.full((len(ids), len(LATE)), np.nan)
        for i, oid in enumerate(ids):
            cl = clone[oid]
            same = [o for o in ids if o != oid and clone[o] == cl]
            tpl = fold.loc[same].mean(axis=0).values
            pred = Wanc.loc[oid, 12] * tpl
            act = Wtgt.loc[oid, LATE].values.astype(float)
            errs[i] = pct_err(pred, act)
        return errs

    rows = []
    combos = {"A→A (within site)": ("LabA", "LabA", "LabA"),
              "B→B (within site)": ("LabB", "LabB", "LabB"),
              "A→B (cross site)": ("LabA", "LabA", "LabB"),
              "B→A (cross site)": ("LabB", "LabB", "LabA")}
    per_org = {}
    for name, (t, a, g) in combos.items():
        e = loo_err(W[t], W[a], W[g])
        per = np.nanmedian(e, axis=1)
        per_org[name] = per
        rows.append({"setting": name,
                     "median_APE_days16_30": np.nanmedian(e),
                     "median_of_organoid_medians": np.nanmedian(per),
                     "d16": np.nanmedian(e[:, 0]), "d19": np.nanmedian(e[:, 1]),
                     "d22": np.nanmedian(e[:, 2]), "d25": np.nanmedian(e[:, 3]),
                     "d30": np.nanmedian(e[:, 4])})
    tab = pd.DataFrame(rows)
    # site-to-site measurement noise floor: |A-B| / mean per organoid-day
    a = W["LabA"].loc[ids, LATE].values; b = W["LabB"].loc[ids, LATE].values
    floor = np.abs(a - b) / np.nanmean(np.stack([a, b]), axis=0) * 100
    tab.attrs["noise_floor_all_late"] = float(np.nanmedian(floor))
    tab.attrs["noise_floor_by_day"] = np.nanmedian(floor, axis=0).tolist()
    tab.to_csv(RESULTS / "brain_cross_site.csv", index=False)
    pd.DataFrame(per_org).to_csv(RESULTS / "brain_cross_site_per_organoid.csv", index=False)
    return tab


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(alpha=.3, axis="y")


def draw_a(ax, tab):
    show = ["regime(clone)", "kNN-traj", "RandomForest", "regime(global)", "logistic"]
    ls = {"regime(clone)": "-", "kNN-traj": "--", "RandomForest": "--",
          "regime(global)": ":", "logistic": "-."}
    mk = {"regime(clone)": "o", "kNN-traj": "s", "RandomForest": "^",
          "regime(global)": "v", "logistic": "D"}
    for m in show:
        s = tab[tab.model == m]
        ax.plot(s.horizon_days, s.median_APE, ls=ls[m], marker=mk[m], ms=10, lw=2.4,
                color=MODEL_COLOR[m], label=m)
    ax.set_yscale("log")
    ax.set_yticks([4, 5, 7, 10, 15, 20, 30, 50])
    ax.set_yticklabels(["4", "5", "7", "10", "15", "20", "30", "50"])
    ax.set_ylim(3, 80)
    ax.set_xlabel("Forecast horizon (days after day-12 anchor)")
    ax.set_ylabel("Median error at target day (%)")
    ax.set_title("Error vs. horizon (brain, LOO, n = 64)")
    ax.set_xticks(HORIZON); ax.set_xlim(3, 27)
    ax.legend(loc="lower right", framealpha=.95)
    _style(ax)


def draw_b(ax, cov):
    ax.plot(cov.horizon_days, cov.coverage_pct, "o-", lw=2.4, color=MODEL_COLOR["regime(clone)"],
            label="empirical coverage")
    ax.axhline(80, color="0.35", ls="--", lw=1.6, label="nominal 80%")
    ax.set_xlabel("Forecast horizon (days after day-12 anchor)")
    ax.set_ylabel("Coverage of 10-90% band (%)")
    ax.set_ylim(40, 100)
    ax.set_title("Regime model: band calibration")
    ax.set_xticks(HORIZON)
    ax.legend(loc="lower left")
    _style(ax)


def draw_c(ax, cs):
    def row(name):
        r = cs[cs.setting == name].iloc[0]
        return np.array([r.d16, r.d19, r.d22, r.d25, r.d30])
    within = (row("A→A (within site)") + row("B→B (within site)")) / 2
    cross = (row("A→B (cross site)") + row("B→A (cross site)")) / 2
    nf = np.array(cs.attrs["noise_floor_by_day"])
    ax.plot(HORIZON, within, "o-", lw=2.4, color=MODEL_COLOR["regime(clone)"],
            label="within site (A→A, B→B)")
    ax.plot(HORIZON, cross, "^--", lw=2.4, color=MODEL_COLOR["RandomForest"],
            label="cross site (A→B, B→A)")
    ax.plot(HORIZON, nf, "s:", lw=1.8, color="0.35",
            label="two sites, same organoid")
    ax.set_xlabel("Forecast horizon (days after day-12 anchor)")
    ax.set_ylabel("Median error at target day (%)")
    ax.set_ylim(0, 18)
    ax.set_title("Imaging-site robustness")
    ax.set_xticks(HORIZON)
    ax.legend(loc="upper left", fontsize=13)
    _style(ax)


def plot_all(tab, cov, cs):
    rc = {"font.size": 20, "axes.titlesize": 22, "axes.labelsize": 20,
          "xtick.labelsize": 17, "ytick.labelsize": 17, "legend.fontsize": 15}
    plt.rcParams.update(rc)
    drawers = [draw_a, draw_b, draw_c]
    args = [(tab,), (cov,), (cs,)]
    # combined 3-panel plate
    fig, axes = plt.subplots(1, 3, figsize=(24, 6.6))
    for ax, d, a in zip(axes, drawers, args):
        d(ax, *a)
    fig.tight_layout()
    fig.savefig(RESULTS / "brain_horizon_robustness.png", dpi=300,
                bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    # standalone 600-dpi letterless panels
    for k, (d, a) in enumerate(zip(drawers, args)):
        fig, ax = plt.subplots(figsize=(9, 6.4))
        d(ax, *a)
        fig.tight_layout()
        fig.savefig(RESULTS / f"brain_robust_panel_{chr(97 + k)}.png", dpi=600,
                    bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)


def main():
    df = load_by_lab()
    g = (df.groupby(["org_id", "Clone", "Day"], as_index=False)["size_mm2"].mean()).sort_values(["org_id", "Day"])
    wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")
    clone = g.drop_duplicates("org_id").set_index("org_id")["Clone"]

    tab = horizon_curve(wide, clone)
    print("=== median APE per target day (brain, LOO n=64) ===")
    print(tab.pivot(index="model", columns="target_day", values="median_APE").loc[MODELS].round(1).to_string())

    cov = horizon_coverage(wide, clone)
    print("\n=== regime(clone) 10-90% band: coverage / width per target day ===")
    print(cov.round(1).to_string(index=False))

    cs = cross_site(df)
    print("\n=== cross-site (LabA/LabB) regime(clone) forecast error ===")
    print(cs.round(1).to_string(index=False))
    print(f"site-to-site measurement noise floor (median |A-B|/mean, late days): "
          f"{cs.attrs['noise_floor_all_late']:.1f}%  by day {np.round(cs.attrs['noise_floor_by_day'],1).tolist()}")

    plot_all(tab, cov, cs)
    print("\nsaved brain_horizon_robustness.png (+ panels a-c), brain_horizon_curve.csv, "
          "brain_horizon_coverage.csv, brain_cross_site.csv")


if __name__ == "__main__":
    main()
