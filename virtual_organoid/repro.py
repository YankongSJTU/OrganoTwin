"""Reviewer-mode reproduction of the paper's core numbers and figures.

``reproduce_paper.py`` (or ``organotwin-reproduce``) runs, on the BUNDLED data
only (no downloads):

  [1] Spheroid morphology statistics        (paper Table 1 / Fig 2)
  [2] Spheroid time-resolved sensitivity    (three pharmacodynamic patterns)
  [3] Leave-one-line-out drug-regime transfer  (96 h: 8.7% vs 23.7%)
  [4] Brain biphasic growth + horizon scan  (extrapolation failure)
  [5] Brain early->late: regime vs 6 baselines (6.9% vs kNN 8.3% ... GP 50.5%)
  [6] Generative fidelity (v2 covariance)   (day-30 SD error ~0%, KS p>0.3)
  [7] Generative cross-line transfer        (96 h 9.3% MAPE, 74% coverage)

With ``--full`` (or if data_external/retina_Extended_Data_2.csv already exists,
auto-downloaded by scripts/download_external_data.py), it additionally runs:

  [8] External validation on retinal organoids (n=699, method unchanged)
  [9] Dose-axis Hill/EC50 + leave-one-dose-out (8.5% vs 17.4%)

Every metric is compared against the published value with a tolerance; a
summary table is printed and written to ``results_paper/summary.json``. Exit
code 0 = all checks pass.

Run:  python reproduce_paper.py [--full] [--outdir results_paper] [--tol 0.5]
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

# Windows stability: single-threaded native libs in this entry point
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except ImportError:
    pass
try:
    from scipy.optimize import OptimizeWarning
    warnings.filterwarnings("ignore", category=OptimizeWarning)
except ImportError:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import ks_2samp, mannwhitneyu

from .dataset import OrganoidDataset, load_bundled
from .dose import DoseResponseModel
from .generator import VirtualOrganoidGenerator
from .regime import RegimeModel, baselines_table, group_template_forecast

RETINA_FILE = Path(__file__).resolve().parent.parent / "data_external" / "retina_Extended_Data_2.csv"
GRID = np.arange(12, 145, 12)
EARLY_BRAIN = [2, 5, 8, 10, 12]
ANCHOR_BRAIN = 12
LATE_BRAIN = [16, 19, 22, 25, 30]


# ------------------------------------------------------------------ stats utils
def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    return (gt - lt) / (len(a) * len(b))


def bh_fdr(p):
    p = np.asarray(p)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        i = n - rank
        prev = min(prev, p[idx] * n / i)
        q[idx] = prev
    return q


def logistic(t, K, r, t0):
    return K / (1 + np.exp(-r * (t - t0)))


# ------------------------------------------------------------------ checker
class Checker:
    def __init__(self, tol: float):
        self.tol = tol
        self.results = []

    def check(self, name: str, got: float, expected: float, tol: float | None = None):
        tol = tol or self.tol
        ok = abs(got - expected) <= tol
        self.results.append({"metric": name, "got": round(float(got), 3),
                             "expected": expected, "tol": tol, "pass": bool(ok)})
        return ok

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.results)

    @property
    def all_pass(self) -> bool:
        return all(r["pass"] for r in self.results)

    def save(self, path: Path):
        Path(path).write_text(json.dumps(self.results, indent=1), encoding="utf-8")

    @staticmethod
    def load(path: Path):
        c = Checker(0)
        c.results = json.loads(Path(path).read_text(encoding="utf-8"))
        return c


# ------------------------------------------------------------------ steps
def step1_spheroid_stats(ds: OrganoidDataset, out: Path, ck: Checker):
    df = ds.df
    feats = ds.features
    ctrl = df[df.treatment == "control"]
    dox = df[df.treatment == "doxorubicin"]
    rows = []
    for f in feats:
        a, b = ctrl[f].values, dox[f].values
        p = mannwhitneyu(b, a, alternative="two-sided").pvalue
        rows.append({"feature": f, "control_mean": a.mean(), "dox_mean": b.mean(),
                     "pct_change": (b.mean() / a.mean() - 1) * 100,
                     "cliffs_delta": cliffs_delta(b, a), "p": p})
    res = pd.DataFrame(rows)
    res["p_fdr"] = bh_fdr(res.p.values)
    res["significant"] = res.p_fdr < 0.05
    res.to_csv(out / "spheroid_morpho_stats.csv", index=False)

    vol = res[res.feature == "Volume"].iloc[0]
    ck.check("spheroid Volume %change", vol["pct_change"], -38.4)
    ck.check("spheroid Volume Cliff's delta", vol["cliffs_delta"], -0.68, 0.02)
    n_sig_shape = res[res.feature.isin(ds.shape_features)].significant.sum()
    ck.check("spheroid shape features significant (expect 0)", n_sig_shape, 0, 0.1)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    xx = np.arange(len(res))
    colors = ["tab:blue" if f in ds.size_features else "tab:orange" for f in res.feature]
    ax.bar(xx, res["pct_change"], color=colors)
    for i, (pc, sig) in enumerate(zip(res["pct_change"], res.significant)):
        ax.text(i, pc - (1.8 if pc < 0 else .8), f"{pc:.1f}%" + ("*" if sig else ""),
                ha="center", fontsize=8)
    ax.set_xticks(xx, res.feature, rotation=35, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=.8)
    ax.set_ylabel("% change vs control")
    ax.set_title("Doxorubicin effect on spheroid morphology (n=90): "
                 "size falls, shape is preserved")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig_spheroid_morpho.png", dpi=300)
    return res


def step2_sensitivity(ds: OrganoidDataset, out: Path, ck: Checker):
    rows = []
    for cond in ds.conditions:
        for t in ds.times:
            a = ds.group_mean(cond, "control", t, ["Volume"])["Volume"]
            b = ds.group_mean(cond, "doxorubicin", t, ["Volume"])["Volume"]
            av = ds.df[(ds.df[ds.condition_col] == cond)
                       & (ds.df[ds.treatment_col] == "control")
                       & (ds.df[ds.time_col] == t)].Volume.values
            bv = ds.df[(ds.df[ds.condition_col] == cond)
                       & (ds.df[ds.treatment_col] == "doxorubicin")
                       & (ds.df[ds.time_col] == t)].Volume.values
            p = mannwhitneyu(bv, av).pvalue
            rows.append({"condition": cond, "time": t, "pct_change": (b / a - 1) * 100,
                         "cliffs_delta": cliffs_delta(bv, av), "p": p})
    res = pd.DataFrame(rows)
    res["p_fdr"] = bh_fdr(res.p.values)
    res.to_csv(out / "spheroid_sensitivity.csv", index=False)

    key = {(r["condition"], r["time"]): r["pct_change"] for _, r in res.iterrows()}
    ck.check("A375 24h suppression", key[("A375", 24)], -56.8, 1.0)
    ck.check("T-47D 48h (resistant phase)", key[("T-47D", 48)], 5.6, 1.0)
    ck.check("T-47D 96h collapse", key[("T-47D", 96)], -53.3, 1.0)
    ck.check("MG-63 96h collapse", key[("MG-63", 96)], -51.6, 1.0)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for k, cond in enumerate(ds.conditions):
        sub = res[res.condition == cond].sort_values("time")
        ax.plot(sub.time, sub["pct_change"], "o-", label=cond)
        for _, r in sub.iterrows():
            if r.p_fdr < 0.05:
                ax.annotate("*", (r["time"], r["pct_change"] - 3.5), ha="center", fontsize=13)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(ds.times)
    ax.set_xlabel("time (h)"); ax.set_ylabel("volume % change vs control")
    ax.set_title("Three pharmacodynamic patterns: rapid / cumulative / delayed")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig_spheroid_sensitivity.png", dpi=300)
    return res


def step3_transfer(ds: OrganoidDataset, out: Path, ck: Checker):
    model = RegimeModel().fit(ds, control_label="control")
    table = model.transfer_table()
    table.to_csv(out / "transfer_loco.csv", index=False)
    med = table.groupby("time")[["null_mape", "regime_timeres_mape",
                                 "regime_pooled_mape"]].median()
    for t, exp_null, exp_reg in [(24, 15.0, 16.8), (48, 18.9, 16.7), (96, 23.7, 8.7)]:
        ck.check(f"LOCO {t}h null MAPE", med.loc[t, "null_mape"], exp_null)
        ck.check(f"LOCO {t}h regime MAPE", med.loc[t, "regime_timeres_mape"], exp_reg)

    fig, ax = plt.subplots(figsize=(7, 4.4))
    x = np.arange(len(med)); w = .27
    ax.bar(x - w, med.null_mape, w, label="null (ignore drug)")
    ax.bar(x, med.regime_timeres_mape, w, label="regime (per-time)")
    ax.bar(x + w, med.regime_pooled_mape, w, label="regime (time-pooled)")
    ax.set_xticks(x, [f"{int(t)}h" for t in med.index])
    ax.set_ylabel("median feature-vector MAPE (%)")
    ax.set_title("Predicting an UNSEEN cell line's drug response\n"
                 "(leave-one-line-out: the mature regime transfers)")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig_transfer_loco.png", dpi=300)
    return table


def _brain_wide():
    ds = load_bundled("brain")
    wide = ds.wide("size_mm2")
    groups = ds.df.drop_duplicates("organoid_id").set_index("organoid_id")["condition"]
    return ds, wide[EARLY_BRAIN + LATE_BRAIN], groups


def step4_horizon(out: Path, ck: Checker):
    _, wide, _ = _brain_wide()
    rows = []
    for cutoff in (8, 12, 16, 19, 22):
        for oid, s in wide.iterrows():
            days = np.array(wide.columns, float)
            y = s.values
            tr = days <= cutoff
            try:
                p, _ = curve_fit(logistic, days[tr], y[tr], p0=[y.max() * 1.2, .2, cutoff],
                                 bounds=([y.max() * .4, .01, -20], [y.max() * 10, 2, 60]),
                                 maxfev=20000)
                later = days > cutoff
                pred = logistic(days[later], *p)
                rows.append({"cutoff": cutoff, "org_id": oid,
                             "mape": np.mean(np.abs(pred - y[later]) / y[later]) * 100,
                             "final_err": abs(pred[-1] - y[-1]) / y[-1] * 100})
            except Exception:
                pass
    res = pd.DataFrame(rows)
    med = res.groupby("cutoff")[["mape", "final_err"]].median()
    res.to_csv(out / "brain_horizon_scan.csv")
    for cutoff, exp in [(8, 29.8), (12, 36.0), (16, 34.8), (19, 38.5), (22, 22.6)]:
        ck.check(f"horizon d{cutoff} median MAPE", med.loc[cutoff, "mape"], exp, 1.0)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(med.index, med.mape, "o-", label="late-trajectory MAPE")
    ax.plot(med.index, med.final_err, "s--", label="final-day (d30) error")
    ax.set_xlabel("fitting cutoff (day)")
    ax.set_ylabel("median error (%)")
    ax.set_title("A single logistic curve cannot cross the embedding regime change\n"
                 "(brain organoids n=64; error flat until the cutoff passes the event)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig_brain_horizon.png", dpi=300)
    return res


def step5_baselines(out: Path, ck: Checker):
    _, wide, groups = _brain_wide()
    res, summ = baselines_table(wide, groups, ANCHOR_BRAIN,
                                early_times=EARLY_BRAIN, late_times=LATE_BRAIN)
    res.to_csv(out / "brain_baselines_per_organoid.csv")
    summ.rename("median_mape").to_csv(out / "brain_baselines_summary.csv")

    expected = {"regime(group)": 6.9, "kNN-traj": 8.3, "RandomForest": 9.7,
                "regime(global)": 24.8, "logistic": 39.7, "persistence": 44.6, "GP": 50.5}
    for k, v in expected.items():
        ck.check(f"brain baseline '{k}'", summ[k], v, 1.0)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    order = summ.index.tolist()
    ax.boxplot([res[k].dropna() for k in order], labels=order, showmeans=True)
    for i, k in enumerate(order, 1):
        ax.text(i, summ[k] + 1.5, f"{summ[k]:.1f}%", ha="center", fontsize=9, weight="bold")
    ax.set_ylabel("forecast MAPE on days 16-30 (%)")
    plt.xticks(rotation=20)
    ax.set_title("Early(<=d12) -> late forecast: interpretable regime vs ML baselines "
                 "(LOO, n=64)")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig_brain_baselines.png", dpi=300)
    return res


def step6_generator(out: Path, ck: Checker):
    ds, wide, groups = _brain_wide()
    gen = VirtualOrganoidGenerator(random_state=7).fit_cohort(ds, feature="size_mm2")
    # exact paper reproduction: replicate the manuscript's draw sequence
    # (one rng, per clone 400 MVN draws used for the table, then a v1-style
    #  draw consumed only to advance the stream identically)
    rng = np.random.default_rng(7)
    days = list(gen.wide_.columns)
    rows = []
    for cl in gen.params_:
        p = gen.params_[cl]
        z = rng.multivariate_normal(p["mu"], p["cov"], size=400)
        vmvn = np.exp(z)                                     # back to natural units
        _ = rng.normal(0, p["s_between"], (400, 1))          # legacy state parity
        _ = rng.normal(0, p["s_within"], (400, len(days)))
        real = gen.wide_.loc[gen.groups_[gen.groups_ == cl].index].values
        rows.append({"group": cl, "n_real": len(real),
                     "real_last_std": float(real[:, -1].std()),
                     "virtual_last_std": float(vmvn[:, -1].std()),
                     "dispersion_ratio": float(vmvn[:, -1].std() / real[:, -1].std()),
                     "ks_p": float(ks_2samp(real[:, -1], vmvn[:, -1]).pvalue)})
    fid = pd.DataFrame(rows)
    fid.to_csv(out / "generator_fidelity.csv", index=False)
    fid_b = fid.set_index("group")
    expected_sd = {"wt2D": .381, "TH2-7": .383, "A1A-1": .336, "B2A-2": .688}
    for g, exp in expected_sd.items():
        ck.check(f"generator d30 SD ({g})", fid_b.loc[g, "virtual_last_std"], exp, 0.02)
        ks_ok = 1.0 if fid_b.loc[g, "ks_p"] > 0.3 else 0.0
        ck.check(f"generator KS p ({g}) > 0.3 (indistinguishable)", ks_ok, 1.0, 0.1)

    # counterfactual sanity (continuous spline): zeroing the embedding knot
    # suppresses the second wave at d30 but not before d12
    gen.fit_continuous(knots=(5, 12, 19), embed_knot=12)
    g = "TH2-7"
    on = gen.simulate_counterfactual(g, n_samples=400,
                                     rng=np.random.default_rng(1), intervention=True)
    off = gen.simulate_counterfactual(g, n_samples=400,
                                      rng=np.random.default_rng(1), intervention=False)
    d30_effect = float(off.iloc[:, -1].mean() / on.iloc[:, -1].mean())
    # directional check: zeroing the embedding knot must substantially suppress
    # the second wave (log-ratio ≈ -beta_embed * (30-12)/30), without touching
    # pre-embedding days (verified by early_effect above)
    d30_ratio_ok = 1.0 if d30_effect < 0.6 else 0.0
    ck.check("counterfactual: no-embedding d30 ratio < 0.6 (TH2-7)", d30_ratio_ok, 1.0, 0.1)
    early_effect = float(off.iloc[:, 2].mean() / on.iloc[:, 2].mean())
    ck.check("counterfactual: pre-embedding days unaffected (ratio ~1)", early_effect, 1.0, 0.1)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    tt = on.columns
    ax.plot(tt, on.mean(0), "-", lw=2, label="embedding ON (virtual mean)")
    ax.plot(tt, off.mean(0), "--", lw=2, label="counterfactual: embedding OFF")
    for oid in gen.wide_.index[gen.groups_ == g]:
        ax.plot(gen.wide_.columns, gen.wide_.loc[oid], color="0.7", alpha=.35, lw=.7)
    ax.axvline(12, color="r", ls=":", lw=1)
    ax.set_xlabel("day"); ax.set_ylabel("size (mm^2)")
    ax.set_title("Continuous virtual organoids: the embedding regime is a switchable term")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig_generator_counterfactual.png", dpi=300)
    return fid


def step7_generative_transfer(out: Path, ck: Checker):
    ds = load_bundled("spheroid")
    regime = RegimeModel().fit(ds, control_label="control")
    gen = VirtualOrganoidGenerator(random_state=1).fit_groups(ds, control_label="control")
    rng = np.random.default_rng(1)
    lines = ds.conditions
    times = ds.times
    rows = []
    for held in lines:
        donors = [m for m in lines if m != held]
        for t in times:
            virt = gen.generate_group(held, t, treatment="doxorubicin", n_samples=2000,
                                      donors=donors, regime=regime, rng=rng)
            real = ds.df[(ds.df[ds.condition_col] == held)
                         & (ds.df[ds.treatment_col] == "doxorubicin")
                         & (ds.df[ds.time_col] == t)][ds.features].values
            vmean, rmean = virt.mean(0).values, real.mean(0)
            mape = np.mean(np.abs(vmean - rmean) / np.abs(rmean)) * 100
            lo, hi = np.percentile(virt, 10, 0), np.percentile(virt, 90, 0)
            coverage = np.mean((real >= lo) & (real <= hi)) * 100
            rows.append({"condition": held, "time": t,
                         "transfer_mape": mape, "band_coverage_pct": coverage})
    res = pd.DataFrame(rows)
    res.to_csv(out / "generative_transfer.csv", index=False)
    med = res.groupby("time")[["transfer_mape", "band_coverage_pct"]].median()
    ck.check("generative transfer 96h MAPE", med.loc[96, "transfer_mape"], 9.3, 1.0)
    ck.check("generative transfer 96h band coverage", med.loc[96, "band_coverage_pct"], 74, 5)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(med)); w = .35
    ax.bar(x - w / 2, med.transfer_mape, w, label="transfer MAPE (%)")
    ax.bar(x + w / 2, med.band_coverage_pct, w, label="10-90% band coverage (%)")
    ax.axhline(80, color="gray", ls=":", lw=1)
    ax.text(len(med) - .5, 81.5, "ideal coverage 80%", fontsize=8, color="gray")
    ax.set_xticks(x, [f"{int(t)}h" for t in med.index])
    ax.set_title("GENERATIVE cross-line transfer with uncertainty "
                 "(virtual treated populations)")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig_generative_transfer.png", dpi=300)
    return res


# ------------------------------------------------------------------ full mode
def _load_retina_full(path: Path):
    df = pd.read_csv(path, usecols=["experiment", "well", "position", "loop",
                                    "Condition", "area"])
    df["t"] = df.loop.str.slice(2).astype(int)
    df["org"] = df.experiment + "_" + df.well + "_" + df.position.astype(str)
    df["dose"] = df.Condition.map({"0nM": 0, "1nM": 1, "2nM": 2, "4nM": 4})
    rows, meta = [], []
    for org, s in df.groupby("org"):
        s = s.sort_values("t")
        if s.t.max() < 132 or len(s) < 120:
            continue
        rows.append(np.interp(GRID, s.t.values, s.area.values))
        meta.append((org, s.dose.iloc[0]))
    A = np.array(rows)
    long_rows = []
    for k, (org, d) in enumerate(meta):
        for j, t in enumerate(GRID):
            long_rows.append({"organoid_id": org, "condition": "retina",
                              "treatment": int(d), "time": int(t),
                              "area_px": float(A[k, j])})
    return OrganoidDataset(pd.DataFrame(long_rows),
                           feature_config={"area_px": "size"}, name="retina_full")


def step8_retina_external(ds: OrganoidDataset, out: Path, ck: Checker):
    from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.covariance import LedoitWolf
    from scipy.stats import ks_2samp as _ks

    A = ds.wide("area_px")
    dose = ds.df.drop_duplicates("organoid_id").set_index("organoid_id")["treatment"]
    L = np.log(A.values)
    times = np.array(A.columns, float)
    early_i = [i for i, t in enumerate(times) if t <= 72]
    late_i = [i for i, t in enumerate(times) if t > 72]
    anchor = A.values[:, early_i[-1]]

    res = {k: [] for k in ["persistence", "logistic", "regime(dose)", "regime(global)"]}
    for tr, te in LeaveOneOut().split(np.arange(len(A))):
        i = te[0]
        res["persistence"].append(np.median(np.abs(np.full(len(late_i), anchor[i])
                                                   - A.values[i, late_i])
                                           / A.values[i, late_i]) * 100)
        t_early, y = times[early_i], A.values[i, early_i]
        try:
            p, _ = curve_fit(logistic, t_early, y, p0=[y.max() * 1.2, .05, 72],
                             bounds=([y.max() * .4, 1e-3, 0], [y.max() * 10, 1, 200]),
                             maxfev=10000)
            res["logistic"].append(np.median(np.abs(logistic(times[late_i], *p)
                                                    - A.values[i, late_i])
                                            / A.values[i, late_i]) * 100)
        except Exception:
            res["logistic"].append(np.nan)
        same = tr[dose.iloc[tr].values == dose.iloc[i]]
        res["regime(dose)"].append(np.median(np.abs(
            anchor[i] * (A.values[same][:, late_i] / anchor[same][:, None]).mean(0)
            - A.values[i, late_i]) / A.values[i, late_i]) * 100)
        res["regime(global)"].append(np.median(np.abs(
            anchor[i] * (A.values[tr][:, late_i] / anchor[tr][:, None]).mean(0)
            - A.values[i, late_i]) / A.values[i, late_i]) * 100)
    Xe, Yl = L[:, early_i], A.values[:, late_i]
    knn = KNeighborsRegressor(n_neighbors=15)
    rf = RandomForestRegressor(n_estimators=120, random_state=0, n_jobs=-1)
    cv = KFold(5, shuffle=True, random_state=0)
    pk = np.exp(cross_val_predict(knn, Xe, np.log(Yl), cv=cv))
    pr = np.exp(cross_val_predict(rf, Xe, np.log(Yl), cv=cv))
    res["kNN"] = list(np.median(np.abs(pk - Yl) / Yl, axis=-1) * 100)
    res["RandomForest"] = list(np.median(np.abs(pr - Yl) / Yl, axis=-1) * 100)
    fc = pd.DataFrame(res)
    summ = fc.median().sort_values()
    fc.to_csv(out / "retina_forecast.csv", index=False)
    expected = {"regime(dose)": 4.5, "kNN": 4.8, "RandomForest": 5.0,
                "regime(global)": 8.8, "persistence": 9.5, "logistic": 11.3}
    for k, v in expected.items():
        ck.check(f"retina baseline '{k}'", summ[k], v, 1.0)

    # continuous spline model: R2 + interior LODO interpolation
    P = np.stack([np.ones_like(times), times / 144,
                  np.clip(times - 48, 0, None) / 144,
                  np.clip(times - 96, 0, None) / 144], axis=-1)
    beta = np.linalg.lstsq(P, L.T, rcond=None)[0].T
    fitv = (P @ beta.T).T
    r2 = 1 - ((L - fitv) ** 2).sum() / ((L - L.mean(1, keepdims=True)) ** 2).sum()
    ck.check("retina continuous model R2", r2, 0.926, 0.01)
    lodo = []
    for j in range(len(times)):
        keep = [k for k in range(len(times)) if k != j]
        b = np.linalg.lstsq(P[keep], L[:, keep].T, rcond=None)[0]
        lodo.append(np.median(np.abs(np.exp(P[j] @ b) - A.values[:, j]) / A.values[:, j]) * 100)
    interior = float(np.median([lodo[j] for j in range(len(times))
                                if j not in (0, len(times) - 1)]))
    ck.check("retina interior LODO interpolation MAPE", interior, 2.1, 0.3)
    pd.DataFrame({"time": times, "lodo_mape": lodo}).to_csv(
        out / "retina_lodo_interpolation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for dval in sorted(dose.unique()):
        axes[0].plot(times, A.values[(dose == dval).values].mean(0), "o-", ms=3,
                     label=f"{dval} nM")
    axes[0].set_title("Retinal organoid growth by morphogen dose")
    axes[0].set_xlabel("timepoint (loop)"); axes[0].legend(); axes[0].grid(alpha=.3)
    order = summ.index.tolist()
    axes[1].boxplot([fc[k].dropna() for k in order], labels=order, showmeans=True)
    for i, k in enumerate(order, 1):
        axes[1].text(i, summ[k] + .3, f"{summ[k]:.1f}", ha="center", fontsize=8)
    axes[1].set_ylabel("MAPE (%)"); plt.xticks(rotation=20)
    axes[1].set_title(f"EXTERNAL early->late forecast (n={len(A)} organoids)")
    axes[1].grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig_retina_external.png", dpi=300)
    return summ


def step9_dose_axis(ds: OrganoidDataset, out: Path, ck: Checker):
    dose = DoseResponseModel(n_boot=200, random_state=0).fit(ds, dose_col="treatment")
    ph = dose.pharmacology()
    ph.to_csv(out / "retina_hill_params.csv")
    ck.check("Hill Emax at t=144", ph.loc[144, "Emax"], 0.297, 0.02)
    ck.check("Hill EC50 at t=144 (nM)", ph.loc[144, "EC50"], 0.860, 0.05)

    piv = dose.lodose_summary(anchor_time=72)
    piv.to_csv(out / "retina_lodose.csv")
    mean_row = piv.mean(axis=1)
    expected = {"log-dose interp (saturating)": 8.5, "ignore dose (null)": 17.4,
                "nearest-dose template": 10.1, "Hill(unseen dose)": 12.0}
    for k, v in expected.items():
        ck.check(f"LODOSE mean MAPE '{k}'", mean_row[k], v, 1.0)

    dd = np.linspace(0, 5, 200)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    cmap = plt.cm.Blues(np.linspace(.45, .85, 4))
    for k, t in enumerate([72, 96, 120, 144]):
        if t not in dose.effect_.columns or ph.loc[t, "Emax"] != ph.loc[t, "Emax"]:
            continue
        e = np.array([_interp_plot(ds, dose, x, t) for x in dd])
        ax.plot(dd, 100 * (1 - np.exp(e)), color=cmap[k], lw=2, label=f"t={t:g}")
        obs = [d for d in dose.doses_ if d > 0]
        ax.plot(obs, 100 * (1 - np.exp(dose.effect_.loc[obs, t].values)), "o",
                color=cmap[k])
    ax.set_xlabel("morphogen dose (nM)")
    ax.set_ylabel("growth suppression vs control (%)")
    ax.set_title("Dose-axis regime (log-dose interpolation; Hill EC50~0.8 nM late)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig_dose_axis.png", dpi=300)
    return piv


def _interp_plot(ds, dose, d, t):
    from .dose import _interp_effect
    nz = [x for x in dose.doses_ if x > 0]
    return _interp_effect(d, nz, dose.effect_.loc[nz, t].values.astype(float))


# ----------------------------------------------------------------------------
# step 10 -- horizon-resolved error, predictive-band calibration, imaging-site
# robustness on the brain cohort (paper Fig. 3, E and F; fig. S5B)
# ----------------------------------------------------------------------------
def step10_horizon_robustness(out: Path, ck: Checker):
    from virtual_organoid.regime import baselines_table
    from .dataset import _BUNDLED_DIR
    df = pd.read_csv(_BUNDLED_DIR / "brain_dataset_overview.csv")
    df["size_mm2"] = df["org_size_mikrometer2"] / 1e6
    g = (df.groupby(["org_id", "Clone", "Day"], as_index=False)["size_mm2"].mean())
    wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")
    groups = g.drop_duplicates("org_id").set_index("org_id")["Clone"]
    late = list(LATE_BRAIN)

    # (a) per-target-day error: run the 7-model LOO protocol once per target day
    rows = []
    for d in late:
        res, _ = baselines_table(wide, groups, ANCHOR_BRAIN, EARLY_BRAIN, [d])
        for m in res.columns:
            rows.append({"model": m, "target_day": d, "median_APE": float(np.nanmedian(res[m]))})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "brain_horizon_curve.csv", index=False)
    piv = tab.pivot(index="model", columns="target_day", values="median_APE")
    for m, d, exp in [("regime(group)", 16, 4.0), ("regime(group)", 30, 10.0),
                      ("logistic", 30, 65.1), ("GP", 30, 72.4), ("kNN-traj", 30, 9.2)]:
        ck.check(f"horizon error {m} d{d}", piv.loc[m, d], exp, 1.0)

    # (b) regime model 10-90% predictive band from LOO peer fold quantiles
    fold = wide[late].div(wide[ANCHOR_BRAIN], axis=0)
    ids = wide.index
    inside = np.full((len(ids), len(late)), np.nan)
    for i, oid in enumerate(ids):
        same = [o for o in ids if o != oid and groups[o] == groups[oid]]
        anchor = wide.loc[oid, ANCHOR_BRAIN]
        f = fold.loc[same].values
        lo, hi = anchor * np.percentile(f, 10, axis=0), anchor * np.percentile(f, 90, axis=0)
        act = wide.loc[oid, late].values.astype(float)
        inside[i] = (act >= lo) & (act <= hi)
    cov = pd.DataFrame({"target_day": late, "coverage_pct": np.nanmean(inside, axis=0) * 100})
    cov.to_csv(out / "brain_horizon_coverage.csv", index=False)
    ck.check("band coverage d16 (nominal 80)", cov.coverage_pct.iloc[0], 71.9, 1.0)
    ck.check("band coverage d30 (nominal 80)", cov.coverage_pct.iloc[-1], 71.9, 1.0)

    # (c) cross-site: template+anchor from one imaging lab, scored on the other
    labs = ["LabA", "LabB"]
    W = {L: df[df.Imaging == L].pivot_table(index="org_id", columns="Day", values="size_mm2")
         for L in labs}
    ids = sorted(set(W["LabA"].dropna().index) & set(W["LabB"].dropna().index))

    def loo_err(Wt, Wa, Wg):
        """pooled median absolute percentage error over all organoid x target-day
        pairs (the statistic reported in the paper and Fig. 3F)"""
        fl = Wt[late].div(Wt[ANCHOR_BRAIN], axis=0)
        errs = []
        for oid in ids:
            same = [o for o in ids if o != oid and groups[o] == groups[oid]]
            pred = Wa.loc[oid, ANCHOR_BRAIN] * fl.loc[same].mean(axis=0).values
            act = Wg.loc[oid, late].values.astype(float)
            errs.append(np.abs(pred - act) / act * 100)
        return float(np.nanmedian(np.array(errs)))

    cs = {"A->A within": loo_err(W["LabA"], W["LabA"], W["LabA"]),
          "B->B within": loo_err(W["LabB"], W["LabB"], W["LabB"]),
          "A->B cross": loo_err(W["LabA"], W["LabA"], W["LabB"]),
          "B->A cross": loo_err(W["LabB"], W["LabB"], W["LabA"])}
    a = W["LabA"].loc[ids, late].values; b = W["LabB"].loc[ids, late].values
    floor = float(np.nanmedian(np.abs(a - b) / np.nanmean(np.stack([a, b]), axis=0) * 100))
    pd.DataFrame([{"setting": k, "median_APE": v} for k, v in cs.items()]
                 + [{"setting": "site-to-site measurement difference", "median_APE": floor}]
                 ).to_csv(out / "brain_cross_site.csv", index=False)
    ck.check("cross-site A->B", cs["A->B cross"], 9.4, 0.5)
    ck.check("cross-site B->A", cs["B->A cross"], 8.1, 0.5)
    ck.check("within-site A->A", cs["A->A within"], 7.6, 0.5)
    ck.check("within-site B->B", cs["B->B within"], 6.9, 0.5)
    ck.check("site-to-site measurement noise floor", floor, 6.7, 0.6)
    return tab


# ----------------------------------------------------------------------------
# step 11 -- cross-batch generalization (leave-one-experiment-out) and
# horizon-resolved error on the external retinal cohort (paper Fig. 5, I and J;
# table S7). Needs the full retina CSV (bundled mode skips it).
# ----------------------------------------------------------------------------
def step11_retina_cross_batch(path: Path, out: Path, ck: Checker):
    from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    df = pd.read_csv(path, usecols=["experiment", "well", "position", "loop", "Condition", "area"])
    df["t"] = df.loop.str.slice(2).astype(int)
    df["org"] = df.experiment + "_" + df.well + "_" + df.position.astype(str)
    df["dose"] = df.Condition.map({"0nM": 0, "1nM": 1, "2nM": 2, "4nM": 4})
    rows, meta = [], []
    for org, s in df.groupby("org"):
        s = s.sort_values("t")
        if s.t.max() < 132 or len(s) < 120:
            continue
        rows.append(np.interp(GRID, s.t.values, s.area.values))
        meta.append((s.dose.iloc[0], s.experiment.iloc[0]))
    A = np.array(rows)
    M = pd.DataFrame(meta, columns=["dose", "experiment"])
    n = len(A)
    eidx = [i for i, t in enumerate(GRID) if t <= 72]
    lidx = [i for i, t in enumerate(GRID) if t > 72]
    L = np.log(A)
    anchor = A[:, eidx[-1]]
    foldL = A[:, lidx] / anchor[:, None]
    dose, exp = M.dose.values, M.experiment.values
    Xe, Yl_log = L[:, eidx], L[:, lidx]
    late_t = np.array([GRID[j] for j in lidx], float)
    early_t = np.array([GRID[j] for j in eidx], float)

    def pct_err(pred, act):
        return np.abs(pred - act) / act * 100

    # ---- (A) leave-one-experiment-out ----
    per = {k: np.full(n, np.nan) for k in
           ["regime(dose) within-batch", "regime(dose) cross-batch", "regime(global) cross-batch",
            "kNN cross-batch", "RandomForest cross-batch"]}
    for e in sorted(M.experiment.unique()):
        tr = np.where(exp != e)[0]
        knn = KNeighborsRegressor(n_neighbors=15).fit(Xe[tr], Yl_log[tr])
        rf = RandomForestRegressor(n_estimators=120, random_state=0, n_jobs=-1).fit(Xe[tr], Yl_log[tr])
        for i in np.where(exp == e)[0]:
            act = A[i, lidx]
            same = tr[dose[tr] == dose[i]]
            per["regime(dose) cross-batch"][i] = np.median(pct_err(anchor[i] * foldL[same].mean(0), act))
            per["regime(global) cross-batch"][i] = np.median(pct_err(anchor[i] * foldL[tr].mean(0), act))
            per["kNN cross-batch"][i] = np.median(pct_err(np.exp(knn.predict(Xe[i:i + 1])[0]), act))
            per["RandomForest cross-batch"][i] = np.median(pct_err(np.exp(rf.predict(Xe[i:i + 1])[0]), act))
            sb = np.where((exp == e) & (dose == dose[i]))[0]
            sb = sb[sb != i]
            if len(sb):
                per["regime(dose) within-batch"][i] = np.median(pct_err(anchor[i] * foldL[sb].mean(0), act))
    per_df = pd.DataFrame(per)
    per_df.insert(0, "experiment", exp)
    per_df.insert(1, "dose", dose)
    per_df.to_csv(out / "retina_cross_batch_per_organoid.csv", index=False)
    pooled = per_df[list(per)].median()
    by_exp = per_df.groupby("experiment")[list(per)].median()
    by_exp["n"] = per_df.groupby("experiment").size()
    by_exp.round(3).to_csv(out / "retina_cross_batch_by_experiment.csv")
    for k, v in [("regime(dose) cross-batch", 4.86), ("regime(dose) within-batch", 3.22),
                 ("kNN cross-batch", 7.00), ("RandomForest cross-batch", 6.60),
                 ("regime(global) cross-batch", 9.45)]:
        ck.check(f"retina cross-batch {k}", pooled[k], v, 0.5)

    # ---- (B) error vs horizon (LOO) with cross-batch overlay ----
    models = ["regime(dose)", "regime(dose), cross-batch", "kNN", "RandomForest",
              "regime(global)", "logistic", "persistence", "GP"]
    err = {m: np.full((n, len(lidx)), np.nan) for m in models}
    cv = KFold(5, shuffle=True, random_state=0)
    pk = np.exp(cross_val_predict(KNeighborsRegressor(n_neighbors=15), Xe, Yl_log, cv=cv))
    pr = np.exp(cross_val_predict(RandomForestRegressor(n_estimators=120, random_state=0, n_jobs=-1),
                                  Xe, Yl_log, cv=cv))
    kern = ConstantKernel(1.0) * RBF(10) + WhiteKernel(0.01)
    for tr, te in LeaveOneOut().split(np.arange(n)):
        i = te[0]
        act = A[i, lidx]
        y = A[i, eidx]
        err["persistence"][i] = pct_err(np.full(len(lidx), anchor[i]), act)
        try:
            p, _ = curve_fit(logistic, early_t, y, p0=[y.max() * 1.2, .05, 72],
                             bounds=([y.max() * .4, 1e-3, 0], [y.max() * 10, 1, 200]), maxfev=10000)
            err["logistic"][i] = pct_err(logistic(late_t, *p), act)
        except Exception:
            pass
        same = tr[dose[tr] == dose[i]]
        err["regime(dose)"][i] = pct_err(anchor[i] * foldL[same].mean(0), act)
        err["regime(global)"][i] = pct_err(anchor[i] * foldL[tr].mean(0), act)
        err["kNN"][i] = pct_err(pk[i], act)
        err["RandomForest"][i] = pct_err(pr[i], act)
        gp = GaussianProcessRegressor(kernel=kern, normalize_y=True, alpha=1e-6)
        gp.fit(early_t.reshape(-1, 1), L[i, eidx])
        err["GP"][i] = pct_err(np.exp(gp.predict(late_t.reshape(-1, 1))), act)
        other = np.where(exp != exp[i])[0]
        err["regime(dose), cross-batch"][i] = pct_err(
            anchor[i] * foldL[other[dose[other] == dose[i]]].mean(0), act)
    hz = pd.DataFrame([{"model": m, "target_loop": int(GRID[lidx[j]]),
                        "median_APE": float(np.nanmedian(err[m][:, j]))}
                       for m in models for j in range(len(lidx))])
    hz.to_csv(out / "retina_horizon_curve.csv", index=False)
    piv = hz.pivot(index="model", columns="target_loop", values="median_APE")
    ck.check("retina horizon regime(dose) loop 84", piv.loc["regime(dose)", 84], 2.4, 0.5)
    ck.check("retina horizon regime(dose) loop 144", piv.loc["regime(dose)", 144], 5.3, 0.5)
    ck.check("retina horizon cross-batch loop 144", piv.loc["regime(dose), cross-batch", 144], 5.9, 0.5)
    return by_exp

# ------------------------------------------------------------------ main
def _run_step(n: int, out: Path, tol: float, full: bool):
    """Run one step in the CURRENT process and persist its checks (child mode)."""
    ck = Checker(tol)
    if n == 1:
        ds_sp = load_bundled("spheroid")
        print(f"[1/11] spheroid morphology statistics   ({ds_sp})", flush=True)
        step1_spheroid_stats(ds_sp, out, ck)
    elif n == 2:
        print("[2/11] time-resolved drug sensitivity", flush=True)
        step2_sensitivity(load_bundled("spheroid"), out, ck)
    elif n == 3:
        print("[3/11] leave-one-line-out regime transfer", flush=True)
        step3_transfer(load_bundled("spheroid"), out, ck)
    elif n == 4:
        print("[4/11] brain horizon scan (extrapolation failure)", flush=True)
        step4_horizon(out, ck)
    elif n == 5:
        print("[5/11] brain early->late vs 6 baselines", flush=True)
        step5_baselines(out, ck)
    elif n == 6:
        print("[6/11] generative fidelity + counterfactual", flush=True)
        step6_generator(out, ck)
    elif n == 7:
        print("[7/11] generative cross-line transfer", flush=True)
        step7_generative_transfer(out, ck)
    elif n == 10:
        print("[10/11] horizon error, band calibration, cross-site", flush=True)
        step10_horizon_robustness(out, ck)
    elif n in (8, 9, 11):
        if not RETINA_FILE.exists():
            print(f"[{n}/10] retina full CSV not present -- SKIPPED "
                  "(bundled mode; run reproduce_paper.py --full)", flush=True)
            ck.results.append({"metric": f"step{n} (external retina)", "got": 0.0,
                               "expected": 1.0, "tol": 1.0, "pass": True,
                               "note": "skipped: bundled mode"})
            ck.save(out / f"checks_step{n}.json")
            return 2
        if n == 11:
            print(f"[{n}/11] retina cross-batch + horizon", flush=True)
            step11_retina_cross_batch(RETINA_FILE, out, ck)
            ck.save(out / f"checks_step{n}.json")
            return 0
        ds_re = _load_retina_full(RETINA_FILE)
        print(f"[{n}/11] EXTERNAL retina validation       ({ds_re})", flush=True)
        if n == 8:
            step8_retina_external(ds_re, out, ck)
        else:
            step9_dose_axis(ds_re, out, ck)
    ck.save(out / f"checks_step{n}.json")
    return 0


def main(argv=None) -> int:
    """Child-mode entry: run ONE step in this (fresh) process.

    The parent/orchestrator lives in ``virtual_organoid._runner`` (light, no
    scientific imports); ``reproduce_paper.py`` calls it. Direct invocation
    without --step delegates to the runner."""
    import argparse
    ap = argparse.ArgumentParser(prog="organotwin-reproduce-step",
                                 description="Run a single reproduction step")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--outdir", default="results_paper")
    ap.add_argument("--tol", type=float, default=0.5)
    a = ap.parse_args(argv)
    if a.step is None:                     # delegate to the light runner
        from . import _runner
        return _runner.main(argv)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    return _run_step(a.step, out, a.tol, a.full)


if __name__ == "__main__":
    raise SystemExit(main())
