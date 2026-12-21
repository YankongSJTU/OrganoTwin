"""OrganoidDataset: schema detection, feature classification, QC rules."""
import numpy as np
import pandas as pd
import pytest

from virtual_organoid.dataset import OrganoidDataset, classify_feature, load_bundled


def _long_df(n_org=12, days=(2, 5, 8, 11, 14, 17, 20, 23, 26, 29),
             jump_org=None, jump_day=None):
    rows = []
    rng = np.random.default_rng(0)
    for i in range(n_org):
        for d in days:
            size = 1.0 + 0.12 * d + rng.normal(0, .02)
            if jump_org is not None and i == jump_org and jump_day is not None and d >= jump_day:
                size = 40.0 + rng.normal(0, .01)         # injected artifact: jumps to 10x cohort
            rows.append({"organoid_id": f"o{i}", "condition": "clone_A",
                         "treatment": "control", "time": d,
                         "volume_um3": size * 1000, "area_um2": size * 100,
                         "sphericity": 0.7 + rng.normal(0, .01)})
    return pd.DataFrame(rows)


def test_feature_classification():
    assert classify_feature("Volume") == "size"
    assert classify_feature("EquivalentDiameter") == "size"
    assert classify_feature("FeretAspectRatio") == "shape"     # aspect beats feret
    assert classify_feature("Sphericity") == "shape"
    assert classify_feature("UnknownMetric") == "shape"        # additive is the safe default


def test_column_aliases_and_mode():
    df = _long_df().rename(columns={"organoid_id": "org_id", "condition": "Clone",
                                    "treatment": "drug", "time": "Day"})
    ds = OrganoidDataset(df)
    assert ds.id_col == "org_id" and ds.condition_col == "Clone"
    assert ds.treatment_col == "drug" and ds.time_col == "Day"
    assert ds.mode == "longitudinal"

    cross = _long_df(n_org=25, days=(24,))
    ds2 = OrganoidDataset(cross)
    assert ds2.mode == "cross_sectional"


def test_qc_detects_step_jump():
    ds = OrganoidDataset(_long_df(jump_org=3, jump_day=12))
    rep = ds.qc(recompute=True)
    codes = {i.code for i in rep.items}
    assert "W002-artifact" in codes


def test_qc_clean_data_no_stepjump():
    ds = OrganoidDataset(_long_df())
    codes = {i.code for i in ds.qc(recompute=True).items}
    assert "W002-artifact" not in codes
    # the same organoid at several timepoints is NOT a duplicate observation key
    assert "W004-duplicates" not in codes
    # ... whereas a genuinely repeated (organoid, treatment, time) row is
    df = pd.concat([_long_df(), _long_df().iloc[[0, 1]]], ignore_index=True)
    rep = OrganoidDataset(df).qc(recompute=True)
    assert [i.message for i in rep.items if i.code == "W004-duplicates"] == \
        ["2 duplicate (id, treatment, time) rows"]


def test_qc_power_warning_on_small_groups():
    df = _long_df(n_org=4)
    ds = OrganoidDataset(df)
    rep = ds.qc(recompute=True)
    assert any(i.code == "W001-power" for i in rep.items)


def test_qc_error_on_nonpositive_size():
    df = _long_df()
    df.loc[0, "volume_um3"] = -5.0
    ds = OrganoidDataset(df)
    rep = ds.qc(recompute=True)
    assert any(i.code == "E002-nonpositive" and i.level == "error" for i in rep.items)
    assert not rep.ok


def test_missing_required_column_raises():
    df = _long_df().drop(columns=["time"])
    with pytest.raises(ValueError, match="time"):
        OrganoidDataset(df)


def test_optional_condition_and_treatment():
    """Single-arm longitudinal culture: missing condition/treatment become constants."""
    df = _long_df().drop(columns=["condition", "treatment"])
    ds = OrganoidDataset(df)
    assert ds.conditions == ["sample"] and ds.treatments == ["culture"]
    assert ds.mode == "longitudinal"


def test_bundled_loaders():
    sp = load_bundled("spheroid")
    assert sp.mode == "cross_sectional"
    assert len(sp.df) == 90
    assert sp.size_features[:2] == ["Volume", "EquivalentDiameter"]
    assert set(sp.conditions) == {"T-47D", "A375", "MG-63"}

    br = load_bundled("brain")
    assert br.mode == "longitudinal"
    assert br.df.organoid_id.nunique() == 64
    assert br.df["time"].nunique() == 10

    rd = load_bundled("retina_demo")
    assert rd.df.organoid_id.nunique() == 120
    assert sorted(rd.treatments) == ["0nM", "1nM", "2nM", "4nM"]
