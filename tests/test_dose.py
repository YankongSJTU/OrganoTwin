"""DoseResponseModel: Hill recovery, interpolation, saturation, LODOSE protocol."""
import numpy as np
import pandas as pd

from virtual_organoid.dataset import OrganoidDataset
from virtual_organoid.dose import DoseResponseModel, _hill, _interp_effect


def _synthetic_dose_ds(emax=.30, ec50=.8, n_h=2.0, n_per=40, seed=0):
    """Longitudinal individuals whose log-area follows a known inhibitory Hill
    effect with a DEVELOPMENTALLY GROWING Emax(t) (as in the retinal cohort:
    suppression deepens over time -- otherwise the anchor-fold protocol is
    insensitive to the dose level, which cancels between anchor and late)."""
    rng = np.random.default_rng(seed)
    doses = [0, 1, 2, 4]
    times = [24, 72, 144]
    rows = []
    for d in doses:
        for k in range(n_per):
            level = np.log(1000) + rng.normal(0, .04)
            slope = rng.normal(.002, .0003)
            for t in times:
                emax_t = emax * min(1.0, t / 144) ** 1.5
                effect = -emax_t * d ** n_h / (ec50 ** n_h + d ** n_h)
                rows.append({"organoid_id": f"d{d}_{k}", "condition": "line",
                             "treatment": f"{d}nM", "dose_nM": d, "time": t,
                             "area_px": float(np.exp(level + slope * t + effect))})
    return OrganoidDataset(pd.DataFrame(rows),
                           feature_config={"area_px": "size", "dose_nM": "shape"})


def test_interp_effect_monotone_and_saturating():
    train_d = [1, 2, 4]
    train_e = [-.05, -.15, -.25]
    assert _interp_effect(0, train_d, train_e) == 0.0
    assert np.isclose(_interp_effect(1, train_d, train_e), -.05)
    assert _interp_effect(1.5, train_d, train_e) < 0
    lo, hi = _interp_effect(1, train_d, train_e), _interp_effect(2, train_d, train_e)
    assert min(lo, hi) < _interp_effect(1.5, train_d, train_e) < max(lo, hi)  # monotone
    assert np.isclose(_interp_effect(8, train_d, train_e), -.25)    # saturating flat
    assert np.isclose(_interp_effect(0.5, train_d, train_e), -.025)  # linear from origin


def test_hill_recovery_on_synthetic():
    ds = _synthetic_dose_ds()
    m = DoseResponseModel(n_boot=30, random_state=0).fit(ds, dose_col="treatment")
    ph = m.pharmacology()
    late = ph.loc[144]
    assert abs(late["Emax"] - .30) < .12
    assert abs(late["EC50"] - .8) < .3
    assert m.effect_.loc[0].abs().max() < 1e-9      # E(0, t) = 0 by construction


def test_predict_dose_interpolates_and_warns():
    ds = _synthetic_dose_ds()
    m = DoseResponseModel(n_boot=10, random_state=0).fit(ds, dose_col="treatment")
    pred = m.predict_dose(1.5)
    assert (pred.effect <= 0).all()
    assert (pred.fold_factor <= 1).all()
    got = pred.set_index("time").loc[144, "effect"]
    # between the 1nM and 2nM observed late effects
    e1, e2 = m.effect_.loc[1, 144], m.effect_.loc[2, 144]
    assert min(e1, e2) <= got <= max(e1, e2)
    beyond = m.predict_dose(10)
    assert beyond.saturated.all()
    assert beyond.warning.iloc[0] != ""


def test_lodose_interpolation_beats_null():
    ds = _synthetic_dose_ds()
    m = DoseResponseModel(n_boot=10, random_state=0).fit(ds, dose_col="treatment")
    piv = m.lodose_summary()
    interp = piv.loc["log-dose interp (saturating)"].mean()
    null = piv.loc["ignore dose (null)"].mean()
    nearest = piv.loc["nearest-dose template"].mean()
    assert interp < null                       # dose axis beats ignoring it
    assert interp <= nearest + 0.5             # and matches/beats nearest-dose
