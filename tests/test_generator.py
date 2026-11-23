"""VirtualOrganoidGenerator: covariance fidelity, counterfactuals, cross-sectional mode."""
import numpy as np
import pandas as pd

from virtual_organoid.dataset import OrganoidDataset, load_bundled
from virtual_organoid.generator import VirtualOrganoidGenerator, adversarial_auc


def _synthetic_longitudinal(n_per_group=16, seed=0):
    """Hierarchical log-growth cohorts with realistic fan-out."""
    rng = np.random.default_rng(seed)
    days = [2, 5, 8, 12, 16, 19, 22, 25, 30]
    rows = []
    for g in ("cloneA", "cloneB"):
        for i in range(n_per_group):
            slope = rng.normal(.10, .015)             # individual growth force
            level = rng.normal(0, .10)                # individual offset
            for d in days:
                base = np.log(0.2) + slope * (d - 2) / 28 + level * d / 30
                rows.append({"organoid_id": f"{g}_{i}", "condition": g,
                             "treatment": "culture", "time": d,
                             "size_mm2": float(np.exp(base + rng.normal(0, .01)))})
    return OrganoidDataset(pd.DataFrame(rows),
                           feature_config={"size_mm2": "size"})


def test_fit_cohort_and_generate_shapes():
    ds = _synthetic_longitudinal()
    gen = VirtualOrganoidGenerator(random_state=0).fit_cohort(ds, feature="size_mm2")
    assert gen.mode == "longitudinal"
    samp = gen.generate("cloneA", n_samples=300, rng=np.random.default_rng(1))
    assert samp.shape == (300, len(ds.times))
    assert (samp.values > 0).all()
    # generated dispersion close to real dispersion (shrinkage covariance)
    fid = gen.fidelity_report(n_gen=300, rng=np.random.default_rng(1))
    assert ((fid.dispersion_ratio - 1).abs() < 0.2).all()
    assert (fid.ks_p > 0.05).all()


def test_generated_trajectories_are_time_correlated():
    ds = _synthetic_longitudinal()
    gen = VirtualOrganoidGenerator(random_state=3).fit_cohort(ds, feature="size_mm2")
    samp = gen.generate("cloneA", n_samples=200, rng=np.random.default_rng(3))
    corr = np.corrcoef(np.log(samp.iloc[:, 2]), np.log(samp.iloc[:, -1]))[0, 1]
    assert corr > 0.5          # an organoid big early stays big late (v1 failed this)


def test_counterfactual_zeroes_intervention_knot():
    ds = load_bundled("brain")
    gen = VirtualOrganoidGenerator(random_state=0).fit_cohort(ds, feature="size_mm2")
    gen.fit_continuous(knots=(5, 12, 19), embed_knot=12)
    on = gen.simulate_counterfactual("TH2-7", n_samples=400,
                                     rng=np.random.default_rng(1), intervention=True)
    off = gen.simulate_counterfactual("TH2-7", n_samples=400,
                                      rng=np.random.default_rng(1), intervention=False)
    # before the knot (d5): identical distributions
    assert np.isclose(on.iloc[:, 1].mean(), off.iloc[:, 1].mean(), rtol=.05)
    # after the knot (d30): the OFF counterfactual is substantially smaller
    assert off.iloc[:, -1].mean() < .8 * on.iloc[:, -1].mean()


def test_cross_sectional_generative_transfer():
    ds = load_bundled("spheroid")
    from virtual_organoid.regime import RegimeModel
    regime = RegimeModel().fit(ds, control_label="control")
    gen = VirtualOrganoidGenerator(random_state=1).fit_groups(ds, control_label="control")
    virt = gen.generate_group("A375", 96, treatment="doxorubicin", n_samples=2000,
                              donors=["T-47D", "MG-63"], regime=regime,
                              rng=np.random.default_rng(1))
    real = ds.df[(ds.df[ds.condition_col] == "A375")
                 & (ds.df[ds.treatment_col] == "doxorubicin")
                 & (ds.df[ds.time_col] == 96)][ds.features].values
    mape = np.mean(np.abs(virt.mean(0).values - real.mean(0)) / real.mean(0)) * 100
    assert mape < 12.0          # paper: 5.4% for A375@96h


def test_adversarial_auc_ideal_is_half():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (100, 5))
    b = rng.normal(0, 1, (100, 5))
    assert abs(adversarial_auc(a, b) - 0.5) < 0.15
