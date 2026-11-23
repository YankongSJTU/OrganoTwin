"""DoseResponseModel: the dose axis of the regime, as a smooth function of dose.

Effect per timepoint (log work space, SIZE feature, e.g. area):
    E(d, t) = mean log(feature | dose d, t) - mean log(feature | dose 0, t)   (<= 0)

Two parameterizations:
  * a saturating **log-dose monotone interpolator** between bracketing observed
    doses (linear from the origin below the smallest training dose, flat above
    the largest) -- this is the predictor (LODOSE: 8.5% vs 17.4% MAPE);
  * an **inhibitory Hill** fit E(d) = -Emax(t) * d^n / (EC50(t)^n + d^n) with
    bootstrap CIs -- descriptive pharmacology only (with 3 nonzero doses the
    Hill slope is not identified; Emax/EC50 are reported, n is flagged).

``predict_dose`` interpolates within the observed range, saturates beyond it,
and flags every out-of-range request.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .dataset import OrganoidDataset


def _hill(d, emax, ec50, n=1.0):
    return -emax * d ** n / (ec50 ** n + d ** n)


def _fit_hill(d, eff, n_free: bool):
    if n_free:
        f = lambda dd, emax, ec50, n: _hill(dd, emax, ec50, n)
        p0, bounds = (0.5, 2.0, 1.0), ([1e-3, 0.05, 0.3], [3.0, 50.0, 4.0])
    else:
        f = lambda dd, emax, ec50: _hill(dd, emax, ec50, 1.0)
        p0, bounds = (0.5, 2.0), ([1e-3, 0.05], [3.0, 50.0])
    try:
        return curve_fit(f, d, eff, p0=p0, bounds=bounds, maxfev=20000)[0]
    except Exception:
        return None


def _interp_effect(d, train_d, train_e) -> float:
    """Saturating log-dose monotone interpolation (legacy-faithful)."""
    if d <= 0:
        return 0.0
    o = np.argsort(train_d)
    td, te = np.asarray(train_d, float)[o], np.asarray(train_e, float)[o]
    if d >= td.max():
        return float(te[-1])
    if d <= td.min():
        return float(te[0] * d / td.min())
    return float(np.interp(np.log(d), np.log(td), te))


class DoseResponseModel:
    def __init__(self, feature: str | None = None, n_boot: int = 200, random_state: int = 0):
        self.feature = feature
        self.n_boot = n_boot
        self.random_state = random_state
        self.effect_ = None          # DataFrame (dose x time): E(d, t)
        self.hill_ = None            # DataFrame (time x [Emax, EC50, n])
        self.hill_ci_ = None         # DataFrame (time x [Emax_lo, Emax_hi, EC50_lo, EC50_hi])
        self.doses_ = None
        self.times_ = None
        self.dataset_ = None

    # ---------------- fit ----------------
    def fit(self, dataset: OrganoidDataset, dose_col: str | None = None):
        ds = self.dataset_ = dataset
        df = ds.df
        self.dose_col = dose_col or ds.treatment_col
        self.feature = self.feature or (ds.size_features[0] if ds.size_features else
                                        ds.features[0])
        # numeric dose from the treatment column (labels like "2nM" -> 2)
        dose_num = df[self.dose_col].astype(str).str.extract(r"([\d.]+)")[0].astype(float)
        if dose_num.isna().all():
            dose_num = pd.to_numeric(df[self.dose_col], errors="coerce")
        if dose_num.isna().any():
            raise ValueError("treatment column is not dose-like; DoseResponseModel needs "
                             "numeric doses (e.g. 0/1/2/4 or labels '0nM'...'4nM')")
        df = df.assign(_dose=dose_num)
        self.doses_ = sorted(df._dose.unique())
        self.times_ = sorted(ds.times)

        # per-time mean log-feature per dose (individual level)
        m = df.groupby(["_dose", ds.time_col])[self.feature].apply(
            lambda s: np.log(s).mean()).unstack()          # (dose x time)
        self.effect_ = m.sub(m.loc[self.doses_[0]])        # E(d,t), E(0,t)=0
        self._individual_log = df[["_dose", ds.time_col, self.feature]].copy()

        # Hill per timepoint (n free with >=3 nonzero doses)
        nz = [d for d in self.doses_ if d > 0]
        rows, ci = [], []
        rng = np.random.default_rng(self.random_state)
        boot = {t: [] for t in self.times_}
        for t in self.times_:
            eff = self.effect_.loc[nz, t].values.astype(float)
            p = _fit_hill(np.array(nz, float), eff, n_free=len(nz) >= 3)
            rows.append(p if p is not None else [np.nan] * (3 if len(nz) >= 3 else 2))
            for _ in range(self.n_boot):
                idx = [rng.integers(0, (df._dose == d).sum(), (df._dose == d).sum())
                       for d in self.doses_]
                means = []
                for d, k in zip(self.doses_, idx):
                    sub = np.log(df.loc[df._dose == d, self.feature].values)
                    means.append(sub[k].mean())
                mb = np.array(means)
                nz_pos = [self.doses_.index(d) for d in nz]
                effb = (mb - mb[0])[nz_pos]
                pb = _fit_hill(np.array(nz, float), effb, n_free=len(nz) >= 3)
                if pb is not None:
                    boot[t].append(pb)
        kmax = 3 if len(nz) >= 3 else 2
        self.hill_ = pd.DataFrame([r[:kmax] for r in rows], index=self.times_,
                                  columns=["Emax", "EC50", "n"][:kmax])
        ci_rows = []
        for t in self.times_:
            b = np.array(boot[t])
            if len(b) == 0:
                ci_rows.append([np.nan] * (2 * kmax))
            else:
                lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
                ci_rows.append(np.concatenate([lo[:kmax], hi[:kmax]]))
        cols = (["Emax_lo", "EC50_lo", "n_lo"][:kmax] + ["Emax_hi", "EC50_hi", "n_hi"][:kmax])
        self.hill_ci_ = pd.DataFrame(ci_rows, index=self.times_, columns=cols)
        return self

    # ---------------- predict ----------------
    def predict_dose(self, dose: float) -> pd.DataFrame:
        """Effect / fold-factor trajectory at an arbitrary dose.

        Columns: effect (log units), fold_factor = exp(effect) (relative to
        control), saturated (True if the request is beyond the largest observed
        nonzero dose), warning (string or '').
        """
        nz = [d for d in self.doses_ if d > 0]
        out = []
        for t in self.times_:
            eff = _interp_effect(dose, nz, self.effect_.loc[nz, t].values.astype(float))
            sat = dose > max(nz)
            out.append({"time": t, "dose": dose, "effect": eff,
                        "fold_factor": np.exp(eff), "saturated": bool(sat),
                        "warning": (f"dose {dose} exceeds the largest observed dose "
                                    f"{max(nz)}: prediction is the saturating flat "
                                    f"extrapolation, NOT a true dose response"
                                    if sat else "")})
        return pd.DataFrame(out)

    def pharmacology(self) -> pd.DataFrame:
        """EC50/Emax (+ bootstrap CIs) per timepoint. Descriptive only."""
        ph = self.hill_.join(self.hill_ci_)
        ph["hill_slope_identified"] = self.hill_.shape[1] == 3 and not (
            self.hill_["n"].round(3) == 4.0).all()
        return ph

    # ---------------- leave-one-dose-out evaluation ----------------
    def leave_one_dose_out(self, anchor_time=None, late_times=None) -> pd.DataFrame:
        """Predict each held-out dose's late trajectory from the remaining doses.

        Comparators: Hill fit on remaining doses / log-dose interpolation /
        nearest-dose template / ignore-dose (control). Per-held-dose MAPE is the
        median across individuals of the mean over late timepoints.
        """
        ds = self.dataset_
        df0 = ds.df
        df = df0.assign(_dose=df0[self.dose_col].astype(str)
                        .str.extract(r"([\d.]+)")[0].astype(float))
        wide = df.pivot_table(index=ds.id_col, columns=ds.time_col, values=self.feature)
        dose_of = df.groupby(ds.id_col)._dose.first()
        grid = np.array(sorted(wide.columns), float)
        anchor = anchor_time or grid[len(grid) // 2 - 1]
        late = late_times or [t for t in grid if t > anchor]
        a_i = int(np.where(grid == anchor)[0][0])
        l_i = [int(np.where(grid == t)[0][0]) for t in late]

        L = np.log(wide.values)
        rows = []
        for dstar in sorted({d for d in dose_of.unique() if d > 0}):
            sel = (dose_of == dstar).values
            rem = [d for d in sorted(dose_of.unique()) if d != dstar and d > 0]
            ctrl = [d for d in sorted(dose_of.unique()) if d == 0][0]
            nz_all = [d for d in sorted(dose_of.unique()) if d > 0]
            m = np.stack([L[(dose_of == d).values].mean(0) for d in [0] + nz_all])
            eff = m[1:] - m[0]                        # rows follow nz_all order
            n_free = len(rem) >= 3
            mhat = np.full(len(grid), np.nan)
            minterp = np.full(len(grid), np.nan)
            for j in range(len(grid)):
                e = eff[[nz_all.index(d) for d in rem], j]
                p = _fit_hill(np.array(rem, float), e, n_free=n_free)
                if p is not None:
                    mhat[j] = m[0, j] + _hill(dstar, *p)
                minterp[j] = m[0, j] + _interp_effect(dstar, rem, e)
            dnear = min(rem, key=lambda d: abs(d - dstar))
            m_near = m[0] + eff[nz_all.index(dnear)]
            m_ctrl = m[0]
            folds = {"Hill(unseen dose)": np.exp(mhat - mhat[a_i]),
                     "log-dose interp (saturating)": np.exp(minterp - minterp[a_i]),
                     "nearest-dose template": np.exp(m_near - m_near[a_i]),
                     "ignore dose (null)": np.exp(m_ctrl - m_ctrl[a_i])}
            for name, f in folds.items():
                pred = wide.values[np.ix_(np.where(sel)[0], [a_i])] * f[l_i][None, :]
                actual = wide.values[np.ix_(np.where(sel)[0], l_i)]
                mape = np.median(np.abs(pred - actual) / actual, axis=1) * 100
                rows.append({"held_out_dose": dstar, "model": name,
                             "median_mape": float(np.median(mape)), "n": int(sel.sum())})
        return pd.DataFrame(rows)

    def lodose_summary(self, **kwargs) -> pd.DataFrame:
        t = self.leave_one_dose_out(**kwargs)
        return t.pivot(index="model", columns="held_out_dose", values="median_mape")
