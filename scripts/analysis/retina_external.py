"""EXTERNAL VALIDATION on an independent dataset (retinal organoids).

Dataset: Zenodo 18198347 Extended_Data_2.csv (PLOS Biology retinal-organoid
pipeline). 988 organoids tracked over up to 144 timepoints under 4 morphogen
doses (0/1/2/4 nM). Completely independent lab / organ / modality from the brain
and spheroid data used to develop the framework.

We re-run, unchanged, the two headline methods of the project:
  (A) early->late forecast: regime(dose template) vs persistence / logistic /
      kNN / RandomForest  -> does the regime advantage replicate?
  (B) continuous-time generative model (spline-coeff MVN): leave-one-timepoint-out
      interpolation + generated-trajectory distribution check.
Plus dose-response of growth (treating dose as the regime axis).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import LeaveOneOut
from scipy.stats import ks_2samp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, DATA
from brain_growth import logistic

CSV = DATA / "retinaOrganoid" / "Extended_Data_2.csv"
GRID = np.arange(12, 145, 12)            # 12,24,...,144  (12 aligned timepoints)
EARLY = GRID[GRID <= 72]                 # first 6
LATE = GRID[GRID > 72]                   # last 6
DOSE_MAP = {"0nM": 0, "1nM": 1, "2nM": 2, "4nM": 4}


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
        area = np.interp(GRID, s.t.values, s.area.values)   # align onto common grid
        rows.append(area); meta.append((org, s.dose.iloc[0]))
    A = np.array(rows)
    M = pd.DataFrame(meta, columns=["org", "dose"])
    return A, M


def mape(pred, actual):
    return np.median(np.abs(pred - actual) / actual, axis=-1) * 100


# ---- continuous spline basis on t in [12,144] ----
def Phi(t):
    t = np.asarray(t, float)
    return np.stack([np.ones_like(t), t / 144,
                     np.clip(t - 48, 0, None) / 144,
                     np.clip(t - 96, 0, None) / 144], axis=-1)


def main():
    A, M = prep()
    L = np.log(A)
    dose = M.dose.values
    print(f"organoids used: {len(A)} | doses: {dict(M.dose.value_counts().sort_index())}")

    # ============ (A) early->late forecast: regime vs baselines ============
    eidx = [i for i, t in enumerate(GRID) if t in EARLY]
    lidx = [i for i, t in enumerate(GRID) if t in LATE]
    anchor = A[:, eidx[-1]]                       # last early point
    foldL = A[:, lidx] / anchor[:, None]
    Xe, Yl = L[:, eidx], A[:, lidx]
    res = {k: [] for k in ["persistence", "logistic", "regime(dose)", "regime(global)", "kNN", "RandomForest"]}
    # subsample for speed on RF/kNN LOO if large
    rng = np.random.default_rng(0)
    idx = np.arange(len(A))
    for tr, te in LeaveOneOut().split(idx):
        i = te[0]
        res["persistence"].append(mape(np.full(len(lidx), anchor[i]), Yl[i]))
        t = EARLY.astype(float); y = A[i, eidx]
        try:
            p, _ = curve_fit(logistic, t, y, p0=[y.max()*1.2, .05, 72],
                             bounds=([y.max()*.4, 1e-3, 0], [y.max()*10, 1, 200]), maxfev=10000)
            res["logistic"].append(mape(logistic(LATE.astype(float), *p), Yl[i]))
        except Exception:
            res["logistic"].append(np.nan)
        same = tr[dose[tr] == dose[i]]
        res["regime(dose)"].append(mape(anchor[i] * foldL[same].mean(0), Yl[i]))
        res["regime(global)"].append(mape(anchor[i] * foldL[tr].mean(0), Yl[i]))
    # kNN / RF once (fast, vectorized LOO via fit-on-all is cheating; use a held-out split sample)
    # honest but cheap: 5-fold-ish via single kNN with leave-self-out not trivial -> use train=others approx by large k
    knn = KNeighborsRegressor(n_neighbors=15)
    rf = RandomForestRegressor(n_estimators=120, random_state=0, n_jobs=-1)
    from sklearn.model_selection import cross_val_predict, KFold
    cv = KFold(5, shuffle=True, random_state=0)
    pk = np.exp(cross_val_predict(knn, Xe, np.log(Yl), cv=cv))
    pr = np.exp(cross_val_predict(rf, Xe, np.log(Yl), cv=cv))
    res["kNN"] = list(mape(pk, Yl)); res["RandomForest"] = list(mape(pr, Yl))
    fc = pd.DataFrame({k: pd.Series(v) for k, v in res.items()})
    summ = fc.median().sort_values()
    fc.to_csv(RESULTS / "retina_forecast.csv", index=False)

    # ============ (B) continuous generative + LODO interpolation ============
    P = Phi(GRID)
    beta = np.linalg.lstsq(P, L.T, rcond=None)[0].T          # (n_org, 4)
    fit = (P @ beta.T).T
    r2 = 1 - ((L - fit)**2).sum() / ((L - L.mean(1, keepdims=True))**2).sum()
    lodo = []
    for j in range(len(GRID)):
        keep = [k for k in range(len(GRID)) if k != j]
        b = np.linalg.lstsq(P[keep], L[:, keep].T, rcond=None)[0]
        lodo.append(np.median(np.abs(np.exp(P[j] @ b) - A[:, j]) / A[:, j]) * 100)
    interior = np.median([lodo[j] for j in range(len(GRID)) if j not in (0, len(GRID)-1)])
    # generate per dose, KS at final timepoint
    ks = {}
    for dval in sorted(M.dose.unique()):
        B = beta[dose == dval]
        mu, cov = B.mean(0), LedoitWolf().fit(B).covariance_
        gen = np.exp(np.random.default_rng(0).multivariate_normal(mu, cov, 400) @ P.T)
        ks[dval] = ks_2samp(A[dose == dval][:, -1], gen[:, -1]).pvalue

    # ---- figures: standalone letterless panels (compose_figures.py assembles) ----
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for dval in sorted(M.dose.unique()):
        m = A[dose == dval].mean(0)
        ax.plot(GRID, m, "o-", ms=4, label=f"{dval} nM (n={int((dose==dval).sum())})")
    ax.set_title("Retinal organoid growth by morphogen dose")
    ax.set_xlabel("timepoint (loop)"); ax.set_ylabel("area (px)"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RESULTS / "ext_growth.png", dpi=600); plt.close(fig)

    order = summ.index.tolist()
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.boxplot([fc[k].dropna() for k in order], labels=order, showmeans=True)
    for i, k in enumerate(order, 1):
        ax.text(i, summ[k]+1, f"{summ[k]:.0f}%", ha="center", fontsize=11, weight="bold")
    ax.set_title("External validation: univariate (area) early→late forecast (n=%d)" % len(A))
    ax.set_ylabel("MAPE (%)"); ax.grid(alpha=.3, axis="y"); ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(RESULTS / "ext_forecast.png", dpi=600); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.bar(range(len(GRID)), lodo,
           color=["0.7" if j in (0, len(GRID)-1) else "tab:blue" for j in range(len(GRID))])
    ax.axhline(interior, color="r", ls="--", label=f"interior median {interior:.0f}%")
    ax.set_xticks(range(len(GRID))); ax.set_xticklabels(GRID)
    ax.set_title(f"Continuous model: leave-one-timepoint-out\ninterpolation ($R^2$ = {r2:.3f})")
    ax.set_xlabel("held-out timepoint"); ax.set_ylabel("MAPE (%)"); ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(RESULTS / "ext_lodo.png", dpi=600); plt.close(fig)

    print("\n(A) early->late forecast median MAPE (independent data):")
    print(summ.round(1).to_string())
    print(f"\n(B) continuous model: R2={r2:.3f}, interior LODO interp MAPE={interior:.1f}%")
    print("    final-timepoint KS p (real vs generated) by dose:", {k: round(v, 3) for k, v in ks.items()})
    print("saved retina_external.png, retina_forecast.csv")


if __name__ == "__main__":
    main()
