"""RegimeModel: the baseline ⊗ regime decomposition and paper-exact transfer."""
import numpy as np
import pandas as pd

from virtual_organoid.dataset import load_bundled
from virtual_organoid.regime import (RegimeModel, baselines_table,
                                     group_template_forecast, mape_vector)


def test_synthetic_regime_recovers_shift():
    """Exact recovery on a linear synthetic world."""
    rows = []
    for cond in ("A", "B", "C"):
        for t in (24, 48):
            for tr, factor, delta in (("control", 1.0, 0.0), ("drug", 0.5, 0.1)):
                for k in range(5):
                    rows.append({"organoid_id": f"{cond}{tr}{t}_{k}",
                                 "condition": cond, "treatment": tr, "time": t,
                                 "Vol": 100 * factor * (1 + .02 * k),
                                 "Shape": 5 + delta})
    from virtual_organoid.dataset import OrganoidDataset
    ds = OrganoidDataset(pd.DataFrame(rows),
                         feature_config={"Vol": "size", "Shape": "shape"})
    m = RegimeModel().fit(ds, control_label="control")
    # drug regime: log(0.5) on Vol (multiplicative), +0.1 on Shape (additive)
    shift = m.regime_pooled_["drug"]
    assert np.isclose(shift[0], np.log(0.5), atol=1e-9)
    assert np.isclose(shift[1], 0.1, atol=1e-9)
    # leave-A-out regime is identical (all donors share the same effect)
    pred = m.predict("A", 24, "drug")
    assert np.isclose(pred["Vol"], 52.0, rtol=.01)   # control mean 104 * factor 0.5
    assert np.isclose(pred["Shape"], 5.1, atol=1e-6)


def test_loco_transfer_matches_paper():
    ds = load_bundled("spheroid")
    table = RegimeModel().fit(ds, control_label="control").transfer_table()
    med = table.groupby("time")[["null_mape", "regime_timeres_mape",
                                 "regime_pooled_mape"]].median()
    assert np.isclose(med.loc[96, "null_mape"], 23.7, atol=.5)
    assert np.isclose(med.loc[96, "regime_timeres_mape"], 8.7, atol=.5)
    assert np.isclose(med.loc[96, "regime_pooled_mape"], 9.5, atol=.5)
    assert med.loc[96, "regime_timeres_mape"] < med.loc[96, "null_mape"]
    assert np.isclose(med.loc[24, "regime_timeres_mape"], 16.8, atol=.5)


def test_group_template_forecast_brain():
    ds = load_bundled("brain")
    wide = ds.wide("size_mm2")
    groups = ds.df.drop_duplicates("organoid_id").set_index("organoid_id")["condition"]
    late = [c for c in wide.columns if c > 12]
    pred = group_template_forecast(wide, groups, 12, late)
    assert pred.shape[0] == wide.shape[0]
    assert np.allclose(pred.index, wide.index)
    actual = wide[late]
    ape = np.abs(pred.values - actual.values) / actual.values * 100
    # per-organoid median APE over the target days -> the statistic reported in the paper
    assert np.isclose(np.median(np.median(ape, axis=1)), 6.9, atol=.6)
    # per-organoid mean APE (MAPE) over the target days, kept as a second guard
    mape = np.mean(ape, axis=1)
    assert np.isclose(np.median(mape), 7.6, atol=.6)


EARLY = [2, 5, 8, 10, 12]


def test_baselines_table_brain_paper_numbers():
    ds = load_bundled("brain")
    wide = ds.wide("size_mm2")
    groups = ds.df.drop_duplicates("organoid_id").set_index("organoid_id")["condition"]
    _, summ = baselines_table(wide, groups, 12, early_times=EARLY,
                              late_times=[16, 19, 22, 25, 30])
    expected = {"regime(group)": 6.9, "kNN-traj": 8.3, "RandomForest": 9.7,
                "regime(global)": 24.8, "logistic": 39.7, "persistence": 44.6,
                "GP": 50.5}
    for k, v in expected.items():
        assert np.isclose(summ[k], v, atol=1.0), f"{k}: {summ[k]:.1f} vs {v}"


def test_mape_vector():
    assert np.isclose(mape_vector([100, 50], [100, 100]), 25.0)
