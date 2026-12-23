"""Robustness checks for the patient-derived cohort that reviewers ask for.

A. Leave-one-patient-out forecast with the 5 uM cisplatin arm RETAINED (the arm is excluded
   in the main analysis as a probable dosing error): how much do the day-12 cisplatin EC50
   and the 35% forecast error move?
B. Responsive-versus-resistant calls (day 6 -> day 12) without the trivial arms: excluding
   the vehicle controls (78 arms / 234 wells) and within the steep transition zone
   (0.625-10 uM); accuracy and balanced accuracy at the 50% and 30% cutoffs.
C. Fold error on the same statistic as the headline 35% (median over wells, then over
   patients), so that the log2 and fold statements in the text agree.

Inputs : OrganoTwin/source_data/pdo_lopo_per_well.csv (written by pdo_longitudinal.py; raw px2
         areas) and a re-run of pdo_longitudinal.py with EXCLUDE emptied in a temporary folder
         (child process, retried: this machine segfaults intermittently on scipy).
Output : results/pdo_sensitivity.json  (numbers quoted in the manuscript and table S8)
Run    : python src/pdo_sensitivity.py     (after pdo_longitudinal.py and pdo_decision_calls.py)
"""
from __future__ import annotations
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC, RES = ROOT / "OrganoTwin" / "source_data", ROOT / "results"
sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
OUT = {}


def balanced(y, call):
    y, call = np.asarray(y, bool), np.asarray(call, bool)
    sens = (call & y).sum() / max(y.sum(), 1); spec = (~call & ~y).sum() / max((~y).sum(), 1)
    return float((sens + spec) / 2), float(sens), float(spec)


# ---- B. decision calls without the easy arms -----------------------------------------------
PW = pd.read_csv(SRC / "pdo_lopo_per_well.csv")
g = PW[(PW.anchor == 6) & (PW.target == 12) & (PW.model == "regime(dose)")].copy()
plates = []
for (p, d), gg in g.groupby(["patient", "drug"]):
    gg = gg.assign(fos=gg.pred / gg[gg.dose_uM == 0].pred.mean(), aos=gg.actual / gg[gg.dose_uM == 0].actual.mean())
    plates.append(dict(wells=gg, arms=gg.groupby("dose_uM").agg(fos=("fos", "mean"), aos=("aos", "mean"))))
subsets = [("all arms", lambda x: np.ones(len(x), bool)), ("no vehicle", lambda x: np.asarray(x > 0)),
           ("transition 0.625-10 uM", lambda x: np.asarray((x >= 0.6) & (x <= 10.1)))]
for name, keep in subsets:
    W = pd.concat([pl["wells"].assign(keep=keep(pl["wells"].dose_uM)) for pl in plates])
    A = pd.concat([pl["arms"].assign(keep=keep(pl["arms"].index.to_series())) for pl in plates])
    W, A = W[W.keep], A[A.keep]
    res = {}
    for thr in (0.5, 0.3):
        lab, call = (W.aos < thr).astype(int), (W.fos < thr).astype(int)
        al, ac = (A.aos < thr).astype(int), (A.fos < thr).astype(int)
        ba, se, sp = balanced(lab, call)
        res[str(thr)] = dict(wells=f"{int((call == lab).sum())}/{len(lab)}", well_acc=round(float((call == lab).mean()), 3),
                             arms=f"{int((ac == al).sum())}/{len(al)}", arm_acc=round(float((ac == al).mean()), 3),
                             balanced_acc=round(ba, 3), sensitivity=round(se, 3), specificity=round(sp, 3),
                             n_responsive_wells=int(lab.sum()), n_responsive_arms=int(al.sum()))
    OUT[name] = dict(n_arms=int(len(A)), n_wells=int(len(W)), by_threshold=res)
    print(f"B | {name}: {len(A)} arms / {len(W)} wells ->", {t: (v["well_acc"], v["arm_acc"], v["balanced_acc"]) for t, v in res.items()})

# ---- C. fold error on the headline statistic (per-well table holds raw px2 areas) ---------------
dlog2 = (g.pred / g.actual).abs().pipe(np.log2).abs()
fold_meds = dlog2.groupby(g.patient).median()
OUT["fold_error_same_statistic"] = dict(median_dlog2_over_patients=round(float(fold_meds.median()), 3),
                                        fold=round(float(2 ** fold_meds.median()), 3),
                                        per_patient_dlog2={k: round(float(v), 3) for k, v in fold_meds.items()})
print("C |", OUT["fold_error_same_statistic"])

# ---- A. LOPO with the 5 uM cisplatin arm retained (child process, retried) -------------------
src_path = ROOT / "src" / "pdo_longitudinal.py"
code = src_path.read_text(encoding="utf-8")
assert 'EXCLUDE = {("CIS", 5.0)}' in code, "EXCLUDE definition changed; update the patch below"
tmp = Path(tempfile.mkdtemp(prefix="pdo_incl_"))
code = code.replace('EXCLUDE = {("CIS", 5.0)}', 'EXCLUDE = set()')
code = code.replace('ROOT = Path(__file__).resolve().parent.parent', f'ROOT = Path(r"{ROOT}")')
code = code.replace('DATA, RES, SRC = ROOT / "data" / "pdo_crc", ROOT / "results", ROOT / "OrganoTwin" / "source_data"',
                    f'DATA, RES, SRC = ROOT / "data" / "pdo_crc", Path(r"{tmp}") / "results", Path(r"{tmp}") / "source_data"')
(tmp / "pdo_longitudinal_incl.py").write_text(code, encoding="utf-8")
env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
for attempt in range(1, 5):
    r = subprocess.run([sys.executable, str(tmp / "pdo_longitudinal_incl.py")], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    ok = (tmp / "results" / "pdo_key_numbers.json").exists() and r.returncode == 0
    print(f"A | attempt {attempt}: exit={r.returncode} {'ok' if ok else 'retry'}")
    if ok:
        break
if not ok:
    raise SystemExit("with-arm run failed after retries:\n" + r.stderr[-2000:])
K = json.load(open(tmp / "results" / "pdo_key_numbers.json", encoding="utf-8"))
pw = pd.read_csv(tmp / "source_data" / "pdo_lopo_per_well.csv")
ph = pd.read_csv(tmp / "results" / "pdo_pharmacology.csv")
pick = lambda a, t, m: K[f"lopo_D{a}_to_D{t}_{m}_medianAPE"]
cis = ph[(ph.cohort == "pooled") & (ph.drug == "CIS") & (ph.day.isin([9, 12]))].sort_values("day")
OUT["with_5uM_arm"] = dict(
    wells_in_lopo=int(len(pw[(pw.anchor == 6) & (pw.target == 12) & (pw.model == "regime(dose)")])),
    lopo_D6_to_D12_regime_dose=pick(6, 12, "regime(dose)"), lopo_D6_to_D12_dose_ignorant=pick(6, 12, "regime, dose-ignorant"),
    lopo_D6_to_D12_persistence=pick(6, 12, "persistence"), lopo_D6_to_D12_own_baseline=pick(6, 12, "regime(dose), own baseline"),
    lopo_D6_to_D12_rho=K.get("lopo_D6_to_D12_regime_rho"), lopo_D6_to_D12_regime_CI=K.get("lopo_D6_to_D12_regime_CI"),
    lopo_D3_to_D12_regime_dose=pick(3, 12, "regime(dose)"), lopo_D9_to_D12_regime_dose=pick(9, 12, "regime(dose)"),
    cisplatin_EC50_day9_day12_uM_with_arm=[float(v) for v in cis.EC50],
    cisplatin_top_dose_suppression_by_day_with_arm=K.get("top_dose_suppression_CIS"),
    img_vs_ctg_rho_with_arm=K.get("img_vs_ctg_rho_pooled"))
print("A |", json.dumps(OUT["with_5uM_arm"], indent=1, default=str))

json.dump(OUT, open(RES / "pdo_sensitivity.json", "w", encoding="utf-8"), indent=1, default=str)
print("saved results/pdo_sensitivity.json")
