"""RegimeModel: the baseline ⊗ regime decomposition and cross-system transfer.

    x̂(system*, intervention, t) = B(system*, t) ⊗ R̂(intervention, t)

* ``B``  -- the control-condition mean feature vector of the target system.
* ``R̂`` -- the intervention effect, learned from DONOR systems as a mean
  work-space shift (log for SIZE features -> multiplicative; identity for
  SHAPE features -> additive), either per timepoint or time-pooled.
* ``⊗`` -- element-wise composition (multiply size, shift shape).

Primary use cases (each reproduces a paper result, see reproduce_paper.py):

1. ``fit`` + ``predict``/``transfer_table`` -- leave-one-cell-line-out
   prediction of an unseen line's treated morphology on cross-sectional
   spheroid data (96 h: 8.7% vs 23.7% MAPE for a drug-ignorant null).
2. ``group_template_forecast`` -- longitudinal early->late forecasting: an
   anchor measurement scaled by the same-group relative-growth template
   (brain organoids, day 12 -> days 16-30: 6.9% vs 39.7% for logistic, where
   the error is each organoid's median APE over the target days and then the
   median across organoids; the per-organoid mean APE gives 7.6% for the same
   forecasts).  ``baselines_table`` adds the persistence / logistic / kNN / RF
   / GP comparators for the same task.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .dataset import OrganoidDataset


def mape_vector(pred, actual) -> float:
    """Mean absolute percentage error across a feature vector (%)."""
    pred = np.asarray(pred, float)
    actual = np.asarray(actual, float)
    return float(np.mean(np.abs(pred - actual) / np.abs(actual)) * 100)


def _logistic(t, K, r, t0):
    return K / (1 + np.exp(-r * (t - t0)))


class RegimeModel:
    """Baseline ⊗ regime model for cross-sectional (grouped) feature tables."""

    def __init__(self, size_features=None, shape_features=None):
        self.size_features = list(size_features) if size_features else None
        self.shape_features = list(shape_features) if shape_features else None
        self.baseline_ = None       # {(condition, time): mean feature vector}
        self.regime_ = None         # {(treatment, time): work-space shift vector}
        self.regime_pooled_ = None  # {treatment: time-pooled shift vector}
        self.dataset_ = None
        self.features_ = None

    # ---------------- fit ----------------
    def fit(self, dataset: OrganoidDataset, control_label: str = "control"):
        """Learn baselines (per condition/time, control group) and regimes
        (per treatment/time, averaged across conditions)."""
        self.dataset_ = dataset
        self.control_label_ = control_label
        size = self.size_features or dataset.size_features
        shape = self.shape_features or dataset.shape_features
        self.size_features, self.shape_features = list(size), list(shape)
        self.features_ = self.size_features + self.shape_features
        df, cc, tc, tm = dataset.df, dataset.condition_col, dataset.treatment_col, dataset.time_col

        self.baseline_ = {}
        for (cond, t), sub in df[df[tc] == control_label].groupby([cc, tm]):
            self.baseline_[(cond, t)] = sub[self.features_].mean()

        # regimes from every condition that has control+treated at this time
        treatments = [t for t in dataset.treatments if t != control_label]
        self.regime_, self.regime_pooled_ = {}, {}
        for tr in treatments:
            per_time = {}
            for (cond, t), sub in df[df[tc] == tr].groupby([cc, tm]):
                if (cond, t) not in self.baseline_:
                    continue
                d = np.log(sub[self.size_features].mean()) - np.log(self.baseline_[(cond, t)][self.size_features])
                a = sub[self.shape_features].mean() - self.baseline_[(cond, t)][self.shape_features]
                per_time[(cond, t)] = np.concatenate([d.values, a.values])
            if not per_time:
                continue
            for (cond, t), vec in per_time.items():
                self.regime_.setdefault((tr, t), []).append(vec)
            for t in sorted({k[1] for k in per_time}):
                self.regime_[(tr, t)] = np.mean(self.regime_[(tr, t)], axis=0)
            self.regime_pooled_[tr] = np.mean(list(per_time.values()), axis=0)
        return self

    # ---------------- predict ----------------
    def _work_to_natural(self, work: np.ndarray) -> pd.Series:
        out = np.asarray(work, float).copy()
        n = len(self.size_features)
        out[:n] = np.exp(out[:n])
        return pd.Series(out, index=self.features_)

    def _to_work(self, vec: pd.Series) -> np.ndarray:
        w = vec[self.features_].to_numpy(float).copy()
        w[:len(self.size_features)] = np.log(w[:len(self.size_features)])
        return w

    def predict(self, condition, time, treatment=None, donor_conditions=None,
                time_pooled=False) -> pd.Series:
        """Predict a system's treated state from its own baseline plus the regime
        learned from ``donor_conditions`` (default: every other condition with a
        fitted regime). ``treatment=None`` returns the pure baseline (null)."""
        if (condition, time) not in self.baseline_:
            raise KeyError(f"no control baseline for ({condition}, {time})")
        base_w = self._to_work(self.baseline_[(condition, time)])
        if treatment is None or treatment == self.control_label_:
            return self._work_to_natural(base_w)
        tr = treatment
        if time_pooled or (tr, time) not in self.regime_:
            if tr not in self.regime_pooled_:
                raise KeyError(f"no regime learned for treatment '{tr}'")
            shift = self.regime_pooled_[tr]
        else:
            shift = self.regime_[(tr, time)]
        return self._work_to_natural(base_w + shift)

    # ---------------- evaluation ----------------
    def transfer_table(self, treatment=None, times=None, time_pooled_col=True) -> pd.DataFrame:
        """Leave-one-condition-out transfer test (the paper's LOCO table).

        For each held-out condition and time: MAPE of (a) the drug-ignorant null
        (its own control baseline) vs (b) the regime learned from the other
        conditions (per-time), vs (c) the time-pooled regime.
        """
        tr = treatment or next(iter(self.regime_pooled_))
        ds = self.dataset_
        conds = [c for c in ds.conditions if any((c, t) in self.baseline_ for t in ds.times)]
        rows = []
        for held in conds:
            donors = [c for c in conds if c != held]
            # refit the regime WITHOUT the held-out condition's treated rows,
            # but KEEP its control rows (the protocol uses the held-out line's
            # own control baseline + the donors' drug effect)
            sub = ds.df[(ds.df[ds.condition_col] != held)
                        | (ds.df[ds.treatment_col] == self.control_label_)]
            tmp = OrganoidDataset(sub, id_col=ds.id_col, condition_col=ds.condition_col,
                                  treatment_col=ds.treatment_col, time_col=ds.time_col,
                                  feature_config=ds.feature_types, name="loco")
            m = RegimeModel(self.size_features, self.shape_features).fit(tmp, self.control_label_)
            for t in (times or ds.times):
                if (held, t) not in self.baseline_:
                    continue
                actual = ds.group_mean(held, tr, t, self.features_)
                null = self.baseline_[(held, t)]
                try:
                    pred = m.predict(held, t, tr, time_pooled=False)
                    pred_pool = m.predict(held, t, tr, time_pooled=True)
                except KeyError:
                    continue
                rows.append({
                    "condition": held, "time": t,
                    "null_mape": mape_vector(null, actual),
                    "regime_timeres_mape": mape_vector(pred, actual),
                    "regime_pooled_mape": mape_vector(pred_pool, actual)})
        return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Longitudinal helpers: early->late forecasting by group templates
# ------------------------------------------------------------------

def group_template_forecast(wide: pd.DataFrame, groups: pd.Series, anchor_time,
                            late_times=None, exclude_self: bool = True):
    """Anchor × same-group relative-growth template (leave-self-out).

    Parameters
    ----------
    wide : DataFrame (organoid x time) of sizes (natural units).
    groups : Series indexed like wide -- clone / dose label per organoid.
    anchor_time : the last "early" timepoint (column of ``wide``).
    late_times : columns to forecast (default: all columns > anchor).

    Returns DataFrame indexed like ``wide`` with columns = late times
    (predictions in natural units).
    """
    late_times = late_times or [c for c in wide.columns if c > anchor_time]
    fold = wide[late_times].div(wide[anchor_time], axis=0)
    preds = {}
    for oid in wide.index:
        g = groups.loc[oid]
        peers = groups[(groups == g) & (groups.index != oid)] if exclude_self else groups[groups == g]
        if len(peers) == 0:                       # no peers -> global template
            peers = groups[groups.index != oid]
        template = fold.loc[peers.index].mean(axis=0)
        preds[oid] = wide.loc[oid, anchor_time] * template
    return pd.DataFrame(preds, index=late_times).T


def _mape_rows(pred, actual):
    return np.mean(np.abs(np.asarray(pred, float) - np.asarray(actual, float))
                   / np.asarray(actual, float)) * 100


def baselines_table(wide: pd.DataFrame, groups: pd.Series, anchor_time,
                    early_times=None, late_times=None, random_state: int = 0):
    """Early->late forecast with 7 comparators (the paper's Table 2 protocol).

    persistence / logistic / regime(group) / regime(global) / kNN-traj /
    RandomForest / per-organoid GP -- honest leave-one-organoid-out.

    Returns (per_organoid DataFrame, median summary Series).
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.model_selection import LeaveOneOut
    try:                                  # Windows: avoid OpenMP/MKL thread clashes
        from threadpoolctl import threadpool_limits
    except ImportError:                   # pragma: no cover
        import contextlib
        threadpool_limits = lambda n: contextlib.nullcontext()

    early = early_times or [c for c in wide.columns if c <= anchor_time]
    late = late_times or [c for c in wide.columns if c > anchor_time]
    ids = wide.index.values
    Xe = np.log(wide[early].values)               # early log-sizes
    Yl = wide[late].values                        # late sizes
    Yl_log = np.log(Yl)
    foldL = wide[late].div(wide[anchor_time], axis=0).values

    models = ["persistence", "logistic", "regime(group)", "regime(global)",
              "kNN-traj", "RandomForest", "GP"]
    per_model = {k: [] for k in models}
    median_mape = lambda pred, actual: np.median(
        np.abs(pred - actual) / actual, axis=-1) * 100

    with threadpool_limits(1):
        return _baselines_loop(ids, wide, groups, early, late, Xe, Yl, Yl_log,
                               foldL, per_model, median_mape, random_state,
                               anchor_time)


def _baselines_loop(ids, wide, groups, early, late, Xe, Yl, Yl_log, foldL,
                    per_model, median_mape, random_state, anchor_time):
    from scipy.optimize import curve_fit
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.model_selection import LeaveOneOut

    for tr_idx, te_idx in LeaveOneOut().split(ids):
        i = te_idx[0]
        anchor = wide.iloc[i][anchor_time]
        actual = Yl[i]
        per_model["persistence"].append(median_mape(np.full(len(late), anchor), actual))

        t = np.array(early, float)
        y = np.exp(Xe[i])
        try:
            p, _ = curve_fit(_logistic, t, y, p0=[y.max() * 1.2, .2, float(anchor)],
                             bounds=([y.max() * .4, .01, -20], [y.max() * 10, 2, 200]),
                             maxfev=20000)
            per_model["logistic"].append(median_mape(
                _logistic(np.array(late, float), *p), actual))
        except Exception:
            per_model["logistic"].append(np.nan)

        g = groups.iloc[i]
        same = [j for j in tr_idx if groups.iloc[j] == g]
        per_model["regime(group)"].append(median_mape(anchor * foldL[same].mean(0), actual))
        per_model["regime(global)"].append(median_mape(anchor * foldL[tr_idx].mean(0), actual))

        knn = KNeighborsRegressor(n_neighbors=5).fit(Xe[tr_idx], Yl_log[tr_idx])
        per_model["kNN-traj"].append(median_mape(np.exp(knn.predict(Xe[i:i + 1])[0]), actual))
        rf = RandomForestRegressor(n_estimators=200, random_state=random_state).fit(
            Xe[tr_idx], Yl_log[tr_idx])
        per_model["RandomForest"].append(median_mape(np.exp(rf.predict(Xe[i:i + 1])[0]), actual))
        kern = ConstantKernel(1.0) * RBF(10) + WhiteKernel(0.01)
        gp = GaussianProcessRegressor(kernel=kern, normalize_y=True, alpha=1e-6)
        gp.fit(np.array(early).reshape(-1, 1), Xe[i])
        per_model["GP"].append(median_mape(np.exp(gp.predict(np.array(late).reshape(-1, 1))),
                                           actual))

    res = pd.DataFrame({k: np.array(v) for k, v in per_model.items()}, index=ids)
    return res, res.median().sort_values()
