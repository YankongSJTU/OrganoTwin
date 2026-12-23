"""Decision-level evaluation of the patient-derived day-6 -> day-12 forecast (step 2 of pdo_longitudinal.py):
does the forecast call each well / dose "responsive" (area relative to control < threshold) at day 12 as the
observation does?  Reference = the FORECAST control wells of the same patient x drug (no day-12 information used).
Inputs  : OrganoTwin/source_data/pdo_lopo_per_well.csv, results/pdo_key_numbers.json
          (both written by pdo_longitudinal.py, which needs the non-distributed patient-derived
          tables -- available from the corresponding author on reasonable request)
Outputs : results/pdo_decision_calls.csv (+ source_data), key numbers appended to results/pdo_key_numbers.json
Run     : cd src && python pdo_decision_calls.py
"""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent; RES, SRC = ROOT / "results", ROOT / "OrganoTwin" / "source_data"
PW = pd.read_csv(SRC / "pdo_lopo_per_well.csv")
g = PW[(PW.anchor == 6) & (PW.target == 12) & (PW.model == "regime(dose)")].copy()
dec, pool = [], []
for (p, d), gg in g.groupby(["patient", "drug"]):
    fctrl = gg[gg.dose_uM == 0].pred.mean()
    gg = gg.assign(fos=gg.pred / fctrl, aos=gg.actual / gg[gg.dose_uM == 0].actual.mean()); pool.append(gg)
    dz = gg.groupby("dose_uM").agg(fos=("fos", "mean"), aos=("aos", "mean"))
    for thr in (0.3, 0.5):
        lab, call = (gg.aos < thr).astype(int), (gg.fos < thr).astype(int)
        dl, dc = (dz.aos < thr).astype(int), (dz.fos < thr).astype(int)
        dec.append(dict(patient=p, drug=d, threshold=thr, well_AUC=roc_auc_score(lab, -gg.fos) if lab.nunique() == 2 else np.nan,
                        well_acc=(call == lab).mean(), n_wells=len(gg), dose_acc=(dl == dc).mean(), n_doses=len(dz),
                        n_responsive_wells=int(lab.sum()), n_responsive_doses=int(dl.sum())))
DEC = pd.DataFrame(dec); DEC.to_csv(RES / "pdo_decision_calls.csv", index=False); DEC.to_csv(SRC / "pdo_decision_calls.csv", index=False)
POOL = pd.concat(pool); g["ape"] = np.abs(g.pred - g.actual) / g.actual * 100
KEY = json.load(open(RES / "pdo_key_numbers.json", encoding="utf-8"))
KEY["decision_median"] = {str(t): {k: round(float(v), 3) for k, v in r.items()} for t, r in DEC.groupby("threshold")[["well_AUC", "well_acc", "dose_acc"]].median().to_dict("index").items()}
KEY["decision_AUC_range"] = {str(t): [round(x.well_AUC.min(), 2), round(x.well_AUC.max(), 2)] for t, x in DEC.groupby("threshold")}
KEY["decision_dose_acc_range"] = {str(t): [round(x.dose_acc.min(), 2), round(x.dose_acc.max(), 2)] for t, x in DEC.groupby("threshold")}
KEY["decision_pooled_well_acc"] = {str(t): round(float(((POOL.fos < t).astype(int) == (POOL.aos < t).astype(int)).mean()), 3) for t in (0.3, 0.5)}
KEY["decision_pooled_wells"] = int(len(POOL)); KEY["decision_plates"] = int(DEC[DEC.threshold == 0.5].shape[0])
# pooled over all dose arms: a dose arm counts as correct when the majority of its wells is called correctly
_arms = []
for (p_, d_), gg in POOL.groupby(["patient", "drug"]):
    for thr in (0.3, 0.5):
        dz = gg.groupby("dose_uM").agg(fos=("fos", "mean"), aos=("aos", "mean"))
        _arms.append(dict(thr=thr, ok=int(((dz.fos < thr).astype(int) == (dz.aos < thr).astype(int)).sum()), n=len(dz)))
A = pd.DataFrame(_arms); KEY["decision_pooled_dose_acc"] = {str(t): round(float(g.ok.sum() / g.n.sum()), 3) for t, g in A.groupby("thr")}
KEY["decision_dose_arms_correct"] = {str(t): f"{int(g.ok.sum())} of {int(g.n.sum())}" for t, g in A.groupby("thr")}
KEY["wells_within_25pct"] = round(float((g.ape < 25).mean()), 3); KEY["wells_within_50pct"] = round(float((g.ape < 50).mean()), 3)
KEY["median_fold_error"] = round(float(2 ** np.median(np.abs(np.log2(g.pred / g.actual)))), 2)
json.dump(KEY, open(RES / "pdo_key_numbers.json", "w"), indent=1, default=str)
pd.set_option("display.width", 200); print(DEC.round(2).to_string(index=False))
for k in ["decision_median", "decision_AUC_range", "decision_dose_acc_range", "decision_pooled_well_acc", "decision_pooled_wells", "wells_within_25pct", "wells_within_50pct", "median_fold_error"]:
    print(k, "=", KEY[k])
