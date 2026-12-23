"""Patient-derived colorectal tumor organoids (3 patients x 3 drugs x 9 doses x 3 wells,
brightfield days 0-12 + day-12 CTG): dose-resolved pharmacodynamics, imaging-vs-CTG
concordance, and leave-one-patient-out forecasting.  -> Fig. 5 (K-O), table S8.

Inputs  : data/pdo_crc/pdo_crc_well_area.csv, data/pdo_crc/pdo_crc_ctg.csv
Data    : the two tables are NOT distributed with the code (patient-derived; available from
          the corresponding author on reasonable request). Place them in <ROOT>/data/pdo_crc/
          or point ORGANOTWIN_PDO_DIR at the folder. Tables written to OrganoTwin/source_data
          carry per-well values and are kept out of the repository (.gitignore).
Outputs : results/pdo_*.png/.csv/.json, OrganoTwin/source_data/pdo_*.csv
Run     : python pdo_longitudinal.py && python pdo_decision_calls.py   (decision-level calls, step 2)
"""
from __future__ import annotations
import json, os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import spearmanr, pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "OrganoTwin"))
from virtual_organoid import OrganoidDataset, DoseResponseModel          # noqa: E402
from virtual_organoid.dose import _fit_hill                               # noqa: E402

DATA, RES, SRC = ROOT / "data" / "pdo_crc", ROOT / "results", ROOT / "OrganoTwin" / "source_data"
DATA = Path(os.environ.get("ORGANOTWIN_PDO_DIR", DATA))
if not (DATA / "pdo_crc_well_area.csv").exists():          # not bundled: see the Data note above
    sys.exit(f"patient-derived tables not found in {DATA}: request them from the corresponding "
             "author and place pdo_crc_well_area.csv and pdo_crc_ctg.csv there "
             "(or set ORGANOTWIN_PDO_DIR)")
for d in (RES, SRC): d.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b2"
DRUGS = ["5-FU", "CIS", "CPT-11"]; DCOL = dict(zip(DRUGS, [BLUE, ORANGE, AQUA]))
DRUG_LABEL = {"5-FU": "5-FU", "CIS": "Cisplatin", "CPT-11": "Irinotecan"}
DAYS = [0, 3, 6, 9, 12]
EXCLUDE = {("CIS", 5.0)}          # dosing-error arm (see data/pdo_crc/README.md)
KEY = {}

# ----------------------------------------------------------------- data
W = pd.read_csv(DATA / "pdo_crc_well_area.csv")
C = pd.read_csv(DATA / "pdo_crc_ctg.csv")
W["la"] = np.log(W.area_px2.clip(lower=1))
wide = W.pivot_table(index=["patient", "drug", "dose_uM", "well"], columns="day", values="la").reset_index()
PATIENTS = sorted(W.patient.unique())

# per-well area relative to the mean of the three control wells of the SAME plate on the SAME day
_os = []
for (p, d, t), g in W[W.day > 0].groupby(["patient", "drug", "day"]):
    ctrl = np.exp(g[g.dose_uM == 0].la).mean(); gg = g.copy(); gg["os"] = np.exp(gg.la) / ctrl; _os.append(gg)
OS = pd.concat(_os)

# ----------------------------------------------------------------- 1. pharmacology from imaging
def hill_table(sub, label):
    """sub: rows of W (one feature: area). Returns pharmacology per timepoint via the package."""
    df = sub.copy()
    df["organoid_id"] = df.patient + "|" + df.drug + "|" + df.well
    df["condition"] = df.patient; df["treatment"] = df.dose_uM.map(lambda v: f"{v:g}uM")
    df["time"] = df.day; df["area_px2"] = df.area_px2
    ds = OrganoidDataset(df[["organoid_id", "condition", "treatment", "time", "area_px2"]])
    m = DoseResponseModel(n_boot=200).fit(ds)
    ph = m.pharmacology().reset_index().rename(columns={"index": "day"})
    ph.insert(0, "cohort", label); ph.insert(1, "drug", sub.drug.iloc[0])
    eff = m.effect_.copy(); eff.index.name = "dose_uM"; eff = eff.reset_index().melt(id_vars="dose_uM", var_name="day", value_name="effect_log")
    eff.insert(0, "cohort", label); eff.insert(1, "drug", sub.drug.iloc[0])
    return ph, eff

keep = ~W.apply(lambda r: (r.drug, r.dose_uM) in EXCLUDE, axis=1)
WK = W[keep].copy()
ph_rows, eff_rows = [], []
for drug in DRUGS:
    ph, eff = hill_table(WK[WK.drug == drug], "pooled"); ph_rows.append(ph); eff_rows.append(eff)
    for p in PATIENTS:
        ph, eff = hill_table(WK[(WK.drug == drug) & (WK.patient == p)], p); ph_rows.append(ph); eff_rows.append(eff)
PH = pd.concat(ph_rows, ignore_index=True); EFF = pd.concat(eff_rows, ignore_index=True)
# sensitivity: CIS with the 5 uM arm included
ph_inc, _ = hill_table(W[W.drug == "CIS"], "pooled_incl5uM"); ph_inc["drug"] = "CIS"
PH = pd.concat([PH, ph_inc], ignore_index=True)
PH.to_csv(RES / "pdo_pharmacology.csv", index=False); PH.to_csv(SRC / "pdo_pharmacology.csv", index=False)
eff_rows
EFF.to_csv(SRC / "pdo_dose_response_curves.csv", index=False)

# Hill on the day-12 CTG endpoint (relative to control mean; same functional form and bounds)
def ctg_hill(sub, n_boot=200, seed=0):
    doses = sorted(sub.dose_uM.unique()); nz = [d for d in doses if d > 0]
    logs = {d: np.log(sub[sub.dose_uM == d].ctg_raw.values) for d in doses}
    E = np.array([logs[d].mean() - logs[0].mean() for d in nz])
    p = _fit_hill(np.array(nz, float), E, n_free=len(nz) >= 3)
    rng = np.random.default_rng(seed); boot = []
    for _ in range(n_boot):
        m = np.array([logs[d][rng.integers(0, len(logs[d]), len(logs[d]))].mean() for d in doses])
        pb = _fit_hill(np.array(nz, float), (m - m[0])[1:], n_free=True)
        if pb is not None: boot.append(pb)
    boot = np.array(boot); lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return dict(Emax=p[0], EC50=p[1], n=p[2], Emax_lo=lo[0], EC50_lo=lo[1], n_lo=lo[2], Emax_hi=hi[0], EC50_hi=hi[1], n_hi=hi[2])
ctg_rows, ctg_eff = [], []
for drug in DRUGS:
    CK = C[~C.apply(lambda r: (r.drug, r.dose_uM) in EXCLUDE, axis=1)]
    sub = CK[CK.drug == drug]; r = ctg_hill(sub); r.update(cohort="pooled", drug=drug); ctg_rows.append(r)
    for p in PATIENTS:
        r = ctg_hill(sub[sub.patient == p]); r.update(cohort=p, drug=drug); ctg_rows.append(r)
    for p in PATIENTS + ["pooled"]:
        s = sub if p == "pooled" else sub[sub.patient == p]
        logs = {d: np.log(s[s.dose_uM == d].ctg_raw.values) for d in sorted(s.dose_uM.unique())}
        for d in sorted(logs):
            if d > 0: ctg_eff.append(dict(cohort=p, drug=drug, dose_uM=d, effect_log=logs[d].mean() - logs[0].mean()))
CTGH = pd.DataFrame(ctg_rows); CTGH.to_csv(RES / "pdo_pharmacology_ctg.csv", index=False); CTGH.to_csv(SRC / "pdo_pharmacology_ctg.csv", index=False)
pd.DataFrame(ctg_eff).to_csv(SRC / "pdo_ctg_dose_response.csv", index=False)

# ----------------------------------------------------------------- 2. imaging vs CTG at day 12
d12 = OS[OS.day == 12].groupby(["patient", "drug", "dose_uM"]).os.mean().rename("img_os").reset_index()
ctg_d = C.groupby(["patient", "drug", "dose_uM"]).ctg_rel.mean().rename("ctg_rel").reset_index()
IV = d12.merge(ctg_d, on=["patient", "drug", "dose_uM"])
IV["excluded"] = IV.apply(lambda r: (r.drug, r.dose_uM) in EXCLUDE, axis=1)
IVm = IV[~IV.excluded]
KEY["img_vs_ctg_rho_pooled"] = spearmanr(IVm.img_os, IVm.ctg_rel).correlation
KEY["img_vs_ctg_r_pooled"] = pearsonr(IVm.img_os, IVm.ctg_rel)[0]
KEY["img_vs_ctg_rho_incl"] = spearmanr(IV.img_os, IV.ctg_rel).correlation
per = IVm.groupby(["patient", "drug"]).apply(lambda g: pd.Series(dict(rho=spearmanr(g.img_os, g.ctg_rel).correlation, r=pearsonr(g.img_os, g.ctg_rel)[0], slope_theil=np.median([(g.ctg_rel.values[j] - g.ctg_rel.values[i]) / max(g.img_os.values[j] - g.img_os.values[i], 1e-9) for i in range(len(g)) for j in range(i + 1, len(g))])))).reset_index()
IV.to_csv(SRC / "pdo_img_vs_ctg.csv", index=False); per.to_csv(RES / "pdo_img_vs_ctg_per_plate.csv", index=False)
KEY["img_vs_ctg_rho_per_plate_min"] = per.rho.min(); KEY["img_vs_ctg_rho_per_plate_max"] = per.rho.max()
KEY["img_vs_ctg_n_dose_pairs"] = int(len(IVm))
# deviation (imaging minus CTG) by dose band
IVm["band"] = pd.cut(IVm.dose_uM, [-1, 0.01, 2.5, 80.1], labels=["CTR", "0.31-2.5", "5-80"])
KEY["img_minus_ctg_by_band"] = IVm.groupby("band", observed=True).apply(lambda g: float((g.img_os - g.ctg_rel).median())).round(3).to_dict()

# ----------------------------------------------------------------- 3. leave-one-patient-out forecasting
WKD = wide[~wide.apply(lambda r: (r.drug, r.dose_uM) in EXCLUDE, axis=1)].reset_index(drop=True)
def ctrl_change(df, drug, a, t):
    c = df[(df.drug == drug) & (df.dose_uM == 0)]; return (c[t] - c[a]).mean()
def donor_template(df, drug, dose, a, t, by_dose=True):
    sel = df[(df.drug == drug) & (df.dose_uM == dose)] if by_dose else df[df.drug == drug]
    return (sel[t] - sel[a]).mean()
def f_regime_dose(test, donors, a, t):   # anchor x same-drug same-dose change learned from the donor patients
    return np.array([r[a] + donor_template(donors, r.drug, r.dose_uM, a, t) for _, r in test.iterrows()])
def f_regime_split(test, donors, a, t):  # own control growth + donor (treated minus control) regime
    return np.array([r[a] + ctrl_change(test, r.drug, a, t) + (donor_template(donors, r.drug, r.dose_uM, a, t) - ctrl_change(donors, r.drug, a, t)) for _, r in test.iterrows()])
def f_regime_nodose(test, donors, a, t):
    return np.array([r[a] + donor_template(donors, r.drug, r.dose_uM, a, t, by_dose=False) for _, r in test.iterrows()])
def f_control_only(test, donors, a, t):
    return np.array([r[a] + ctrl_change(test, r.drug, a, t) for _, r in test.iterrows()])
def f_persist(test, donors, a, t): return test[a].values
def logistic(t, L_, k, t0): return L_ / (1 + np.exp(-k * (t - t0)))
def f_logistic(test, donors, a, t):
    out = []
    for _, r in test.iterrows():
        x = np.array([d for d in DAYS if d <= a], float); y = np.exp(r[[d for d in DAYS if d <= a]].values.astype(float))
        try:
            popt, _ = curve_fit(logistic, x, y, p0=[max(y) * 2, 0.3, a], maxfev=4000, bounds=([max(y) * 0.5, 0.01, -50], [max(y) * 1e4, 5, 100]))
            out.append(np.log(logistic(t, *popt)))
        except Exception:
            out.append(r[a])
    return np.array(out)
MODELS = [("regime(dose)", f_regime_dose), ("regime(dose), own baseline", f_regime_split), ("regime, dose-ignorant", f_regime_nodose),
          ("control only (drug-ignorant)", f_control_only), ("persistence", f_persist), ("logistic extrapolation", f_logistic)]

def metrics(pred, true):
    ape = np.abs(np.exp(pred) - np.exp(true)) / np.exp(true)
    return dict(median_APE=np.median(ape) * 100, mean_APE=np.mean(ape) * 100, median_dlog2=np.median(np.abs(pred - true) / np.log(2)), rho=spearmanr(pred, true).correlation,
                ctrl_APE=np.median(ape[CTRL_MASK]) * 100 if CTRL_MASK.any() else np.nan, treated_APE=np.median(ape[~CTRL_MASK]) * 100 if (~CTRL_MASK).any() else np.nan)

rows, per_well = [], []
for a, t in [(3, 12), (6, 9), (6, 12), (9, 12)]:
    for p in PATIENTS:
        test = WKD[WKD.patient == p].reset_index(drop=True); donors = WKD[WKD.patient != p]
        for name, fn in MODELS:
            pred = fn(test, donors, a, t); true = test[t].values
            global CTRL_MASK; CTRL_MASK = (test.dose_uM == 0).values
            m = metrics(pred, true); m.update(anchor=a, target=t, patient=p, model=name); rows.append(m)
            for (_, r), pr, tr in zip(test.iterrows(), pred, true):
                per_well.append(dict(anchor=a, target=t, patient=p, model=name, drug=r.drug, dose_uM=r.dose_uM, well=r.well, pred=np.exp(pr), actual=np.exp(tr)))
LOPO = pd.DataFrame(rows); PW = pd.DataFrame(per_well)
LOPO.to_csv(RES / "pdo_lopo_forecast.csv", index=False); PW.to_csv(SRC / "pdo_lopo_per_well.csv", index=False)
SUMM = LOPO.groupby(["anchor", "target", "model"])[["median_APE", "mean_APE", "median_dlog2", "rho", "ctrl_APE", "treated_APE"]].median().reset_index()
# bootstrap CI (resample wells within each fold) for the median APE, pooled over folds
rng = np.random.default_rng(0); ci = {}
for (a, t), g in PW.groupby(["anchor", "target"]):
    for name, _ in MODELS:
        meds = []
        for _ in range(500):
            fold_meds = []
            for p in PATIENTS:
                s = g[(g.model == name) & (g.patient == p)]; s = s.iloc[rng.integers(0, len(s), len(s))]
                fold_meds.append(np.median(np.abs(s.pred - s.actual) / s.actual) * 100)
            meds.append(np.median(fold_meds))          # same statistic as the point estimate: median of fold medians
        lo, hi = np.percentile(meds, [2.5, 97.5]); ci[(a, t, name)] = (round(lo, 1), round(hi, 1))
SUMM["APE_CI"] = [f"{ci[(a, t, m)][0]}-{ci[(a, t, m)][1]}" for a, t, m in zip(SUMM.anchor, SUMM.target, SUMM.model)]
SUMM.to_csv(SRC / "pdo_lopo_summary.csv", index=False)
# by drug and by dose band (D6 -> D12, regime(dose))
g6 = PW[(PW.anchor == 6) & (PW.target == 12) & (PW.model == "regime(dose)")].copy(); g6["ape"] = np.abs(g6.pred - g6.actual) / g6.actual * 100
g6["band"] = pd.cut(g6.dose_uM, [-1, 0.01, 1.3, 10.1, 80.1], labels=["CTR", "0.31-1.25", "2.5-10", "20-80"])
BY = g6.groupby(["drug", "band"], observed=True).ape.median().unstack().round(1); BY.to_csv(RES / "pdo_lopo_by_band.csv")
band_cmp = []
for name in ["regime(dose)", "regime(dose), own baseline"]:
    s = PW[(PW.anchor == 6) & (PW.target == 12) & (PW.model == name)].copy(); s["ape"] = np.abs(s.pred - s.actual) / s.actual * 100
    s["band"] = pd.cut(s.dose_uM, [-1, 0.01, 1.3, 80.1], labels=["CTR", "0.31-1.25", "2.5-80"])
    for b, v in s.groupby("band", observed=True).ape.median().items(): band_cmp.append(dict(model=name, band=str(b), median_APE=round(v, 1)))
pd.DataFrame(band_cmp).to_csv(SRC / "pdo_lopo_by_band.csv", index=False)
def S(a, t, m, col="median_APE"): return float(SUMM[(SUMM.anchor == a) & (SUMM.target == t) & (SUMM.model == m)][col].iloc[0])
for a, t in [(3, 12), (6, 9), (6, 12), (9, 12)]:
    for m, _ in MODELS: KEY[f"lopo_D{a}_to_D{t}_{m}_medianAPE"] = round(S(a, t, m), 1); KEY[f"lopo_D{a}_to_D{t}_{m}_dlog2"] = round(S(a, t, m, "median_dlog2"), 2)
KEY["lopo_D6_to_D12_regime_CI"] = ci[(6, 12, "regime(dose)")]; KEY["lopo_D6_to_D12_regime_ctrl_APE"] = round(S(6, 12, "regime(dose)", "ctrl_APE"), 1)
KEY["lopo_D6_to_D12_split_ctrl_APE"] = round(S(6, 12, "regime(dose), own baseline", "ctrl_APE"), 1)
KEY["lopo_D6_to_D12_regime_rho"] = round(S(6, 12, "regime(dose)", "rho"), 2)
KEY["lopo_by_band"] = {f"{m}|{b}": v for m, b, v in zip(pd.DataFrame(band_cmp).model, pd.DataFrame(band_cmp).band, pd.DataFrame(band_cmp).median_APE)}
# per-patient regime(dose) D6->D12
pp = LOPO[(LOPO.anchor == 6) & (LOPO.target == 12) & (LOPO.model == "regime(dose)")].set_index("patient").median_APE.round(1)
KEY["lopo_D6_to_D12_regime_per_patient"] = pp.to_dict()
# imaging-derived vs CTG-derived EC50 at day 12 (pooled, per drug)
ec = PH[(PH.cohort == "pooled") & (PH.day == 12)].set_index("drug").EC50.round(2); ecc = CTGH[CTGH.cohort == "pooled"].set_index("drug").EC50.round(2)
KEY["EC50_D12_imaging"] = ec.to_dict(); KEY["EC50_D12_ctg"] = ecc.to_dict()
KEY["EC50_t_pooled"] = {d: PH[(PH.cohort == "pooled") & (PH.drug == d)].set_index("day").EC50.round(2).to_dict() for d in DRUGS}
KEY["EC50_t_pooled_CI"] = {d: {int(t): (round(r.EC50_lo, 2), round(r.EC50_hi, 2)) for t, r in PH[(PH.cohort == "pooled") & (PH.drug == d)].set_index("day").iterrows()} for d in DRUGS}
KEY["Emax_t_pooled"] = {d: {int(t): (round(r.Emax, 2), round(r.Emax_lo, 2), round(r.Emax_hi, 2)) for t, r in PH[(PH.cohort == "pooled") & (PH.drug == d)].set_index("day").iterrows()} for d in DRUGS}
KEY["hill_n_pooled"] = {d: PH[(PH.cohort == "pooled") & (PH.drug == d)].set_index("day")["n"].round(2).to_dict() for d in DRUGS}
KEY["EC50_D12_per_patient"] = {d: PH[(PH.cohort.isin(PATIENTS)) & (PH.drug == d) & (PH.day == 12)].set_index("cohort").EC50.round(2).to_dict() for d in DRUGS}
KEY["max_suppression_pct_D12"] = {d: round(float((1 - np.exp(-PH[(PH.cohort == "pooled") & (PH.drug == d) & (PH.day == 12)].Emax.iloc[0])) * 100), 1) for d in DRUGS}
KEY["day3_os_by_drug"] = {d: OS[(OS.drug == d) & (OS.day == 3)].groupby("dose_uM").os.mean().round(2).to_dict() for d in DRUGS}
KEY["day12_os_by_drug"] = {d: OS[(OS.drug == d) & (OS.day == 12)].groupby("dose_uM").os.mean().round(3).to_dict() for d in DRUGS}
KEY["EC50_within_range"] = {d: {int(t): bool(r.EC50 < 45) for t, r in PH[(PH.cohort == "pooled") & (PH.drug == d)].set_index("day").iterrows()} for d in DRUGS}

# ----------------------------------------------------------------- 4. figures (Fig. 5 K-O), 600 dpi
def save(fig, name): fig.savefig(RES / f"{name}.png", dpi=600); plt.close(fig)
# (k) dose-response over time, one subplot per drug
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
dayc = {3: "#9ec5f4", 6: "#3987e5", 9: "#1c5cab", 12: "#0d366b"}
for ax, drug in zip(axes, DRUGS):
    s = OS[(OS.drug == drug) & ~OS.apply(lambda r: (r.drug, r.dose_uM) in EXCLUDE, axis=1)]
    for day in [3, 6, 9, 12]:
        g = s[s.day == day].groupby("dose_uM").os.agg(["mean", "std"])
        x = np.log10(g.index.values + 0.15)
        ax.errorbar(x, g["mean"], yerr=g["std"], marker="o", ms=2.5, lw=1.2, color=dayc[day], label=f"Day {day}", capsize=0)
    ticks = [0, 0.3125, 2.5, 20, 80]; ax.set_xticks(np.log10(np.array(ticks) + 0.15)); ax.set_xticklabels(["0", "0.31", "2.5", "20", "80"])
    ax.set_xlabel("Dose (µM)"); ax.set_title(DRUG_LABEL[drug], fontsize=9); ax.axhline(1, color="grey", lw=0.5, ls=":"); ax.set_ylim(-0.05, 1.65)
axes[0].set_ylabel("Area relative to control")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=7, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, "pdo_dose_time")
# (l) EC50(t) and suppression at the top dose: pooled (thick) + per patient (thin). No bootstrap bands:
#     with three wells per dose the bounded Hill bootstrap is unstable (bands often exclude the point estimate).
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
TOP = 80.0
for drug in DRUGS:
    ph = PH[(PH.cohort == "pooled") & (PH.drug == drug)].set_index("day").loc[[3, 6, 9, 12]]
    ok = (ph.EC50 < 45).values
    axes[0].plot(ph.index[ok], ph.EC50.values[ok], marker="o", ms=3.5, lw=1.6, color=DCOL[drug], label=DRUG_LABEL[drug])
    for pp in PATIENTS:
        php = PH[(PH.cohort == pp) & (PH.drug == drug)].set_index("day").loc[[3, 6, 9, 12]]; okp = (php.EC50 < 45).values
        axes[0].plot(php.index[okp], php.EC50.values[okp], marker=".", ms=2.5, lw=0.7, color=DCOL[drug], alpha=0.45)
    s_ = OS[OS.drug == drug]; pooled = s_.groupby("day").apply(lambda g: 100 * (1 - g[g.dose_uM == TOP].os.mean()))
    axes[1].plot(pooled.loc[[3, 6, 9, 12]].index, pooled.loc[[3, 6, 9, 12]].values, marker="o", ms=3.5, lw=1.6, color=DCOL[drug], label=DRUG_LABEL[drug])
    for pp in PATIENTS:
        sp = s_[s_.patient == pp].groupby("day").apply(lambda g: 100 * (1 - g[g.dose_uM == TOP].os.mean())).loc[[3, 6, 9, 12]]
        axes[1].plot(sp.index, sp.values, marker=".", ms=2.5, lw=0.7, color=DCOL[drug], alpha=0.45)
    KEY[f"top_dose_suppression_{drug}"] = pooled.loc[[3, 6, 9, 12]].round(1).to_dict()
axes[0].set_yscale("log"); axes[0].set_ylabel("EC$_{50}$ (µM), Hill fit"); axes[0].set_ylim(0.1, 100); axes[0].set_xticks([3, 6, 9, 12])
axes[0].axhline(80, color="grey", lw=0.5, ls=":"); axes[0].text(3.1, 88, "not reached within dose range", fontsize=6, color="grey")
axes[1].set_ylabel("Suppression at 80 µM (%)"); axes[1].set_ylim(0, 105); axes[1].set_xticks([3, 6, 9, 12])
for ax in axes: ax.set_xlabel("Imaging day")
axes[1].legend(fontsize=7, frameon=False, loc="lower right")
axes[0].text(0.02, 0.02, "thin: individual patients; bold: pooled", transform=axes[0].transAxes, fontsize=6, color="grey")
fig.tight_layout(); save(fig, "pdo_pharmacology_t")
# (m) imaging vs CTG
fig, ax = plt.subplots(figsize=(4.6, 4.6))
for drug in DRUGS:
    s = IVm[IVm.drug == drug]; ax.scatter(s.img_os, s.ctg_rel, s=14 + 26 * np.log10(s.dose_uM + 1), color=DCOL[drug], edgecolor="white", lw=0.4, label=DRUG_LABEL[drug], alpha=0.9)
ax.plot([0, 1.3], [0, 1.3], color="grey", lw=0.6, ls="--"); ax.set_xlim(-0.03, 1.3); ax.set_ylim(-0.03, 1.3)
ax.set_xlabel("Day-12 area relative to control (imaging)"); ax.set_ylabel("Day-12 CTG relative to control")
ax.text(0.04, 0.95, f"Spearman ρ = {KEY['img_vs_ctg_rho_pooled']:.2f}\nPearson r = {KEY['img_vs_ctg_r_pooled']:.2f}\nn = {len(IVm)} dose means", transform=ax.transAxes, fontsize=7.5, va="top")
ax.legend(fontsize=7, frameon=False, loc="lower right", markerscale=0.6); fig.tight_layout(); save(fig, "pdo_img_vs_ctg")
# (n) LOPO forecast scatter D6 -> D12 (regime(dose)), log-log
fig, ax = plt.subplots(figsize=(4.6, 4.6))
g = PW[(PW.anchor == 6) & (PW.target == 12) & (PW.model == "regime(dose)")]
for drug in DRUGS:
    s = g[g.drug == drug]; ax.scatter(s.actual, s.pred, s=9, color=DCOL[drug], edgecolor="white", lw=0.3, alpha=0.85, label=DRUG_LABEL[drug])
ax.set_xscale("log"); ax.set_yscale("log"); lim = (300, 6e5); ax.plot(lim, lim, color="grey", lw=0.6, ls="--"); ax.set_xlim(*lim); ax.set_ylim(*lim)
ax.set_xlabel("Observed day-12 area (px²)"); ax.set_ylabel("Forecast day-12 area (px²)\nanchor day 6 × donor-patient regime(dose)")
ax.text(0.04, 0.96, f"median APE {KEY['lopo_D6_to_D12_regime(dose)_medianAPE']:.0f}%\nρ = {KEY['lopo_D6_to_D12_regime_rho']:.2f}\nn = {len(g)} wells, 3 held-out patients", transform=ax.transAxes, fontsize=7.5, va="top")
ax.legend(fontsize=7, frameon=False, loc="lower right", markerscale=0.8); fig.tight_layout(); save(fig, "pdo_lopo_scatter")
# (o) comparator bars + horizon
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
order = [m for m, _ in MODELS]; lab = {"regime(dose)": "regime\n(dose)", "regime(dose), own baseline": "regime +\nown\nbaseline", "regime, dose-ignorant": "regime,\ndose-\nignorant", "control only (drug-ignorant)": "control\nonly\n(drug-\nignorant)", "persistence": "persistence", "logistic extrapolation": "logistic\nextrapolation"}
vals = [S(6, 12, m) for m in order]; errs = [(max(0.0, S(6, 12, m) - ci[(6, 12, m)][0]), max(0.0, ci[(6, 12, m)][1] - S(6, 12, m))) for m in order]
cols = [AQUA] + [GREY] * (len(order) - 1)
axes[0].bar(range(len(order)), vals, color=cols, yerr=np.array(errs).T, capsize=2, error_kw=dict(lw=0.8))
for k, v in enumerate(vals): axes[0].text(k, v + max(vals) * 0.02, f"{v:.0f}", ha="center", fontsize=7)
axes[0].set_xticks(range(len(order))); axes[0].set_xticklabels([lab[m] for m in order], fontsize=6.5); axes[0].set_ylabel("Median APE of day-12 area (%)"); axes[0].set_ylim(0, max(vals) * 1.18)
hz = [S(a, 12, "regime(dose)") for a in (3, 6, 9)]; hzc = [ci[(a, 12, "regime(dose)")] for a in (3, 6, 9)]
axes[1].errorbar([3, 6, 9], hz, yerr=[[h - c[0] for h, c in zip(hz, hzc)], [c[1] - h for h, c in zip(hz, hzc)]], marker="o", ms=3.5, lw=1.3, color=AQUA, capsize=2, label="regime(dose)")
axes[1].plot([3, 6, 9], [S(a, 12, "persistence") for a in (3, 6, 9)], marker="s", ms=3, lw=1, color=GREY, ls="--", label="persistence")
axes[1].set_xticks([3, 6, 9]); axes[1].set_xlabel("Anchor (imaging day)"); axes[1].set_ylabel("Median APE of day-12 area (%)"); axes[1].legend(fontsize=7, frameon=False)
fig.tight_layout(); save(fig, "pdo_lopo_models")

json.dump(KEY, open(RES / "pdo_key_numbers.json", "w"), indent=1, default=str)
pd.set_option("display.width", 220)
print(SUMM[["anchor", "target", "model", "median_APE", "APE_CI", "median_dlog2", "rho", "ctrl_APE", "treated_APE"]].round(2).to_string(index=False))
print("\nEC50(t) pooled:"); print(PH[PH.cohort == "pooled"].pivot(index="drug", columns="day", values="EC50").round(2).to_string())
print("\nEC50 day 12 imaging vs CTG:"); print(pd.DataFrame(dict(imaging=ec, ctg=ecc)).to_string())
print(f"\nimaging vs CTG rho={KEY['img_vs_ctg_rho_pooled']:.3f} (incl. 5uM CIS {KEY['img_vs_ctg_rho_incl']:.3f}); per plate {KEY['img_vs_ctg_rho_per_plate_min']:.2f}-{KEY['img_vs_ctg_rho_per_plate_max']:.2f}")
print("by band:", KEY["lopo_by_band"]); print("key numbers -> results/pdo_key_numbers.json")
