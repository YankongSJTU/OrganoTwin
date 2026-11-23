"""OrganoTwin core library -- 4 classes, scikit-learn style API.

    from virtual_organoid import (OrganoidDataset, RegimeModel,
                                  DoseResponseModel, VirtualOrganoidGenerator,
                                  load_bundled)

    ds = OrganoidDataset.from_csv("my_features.csv")   # validate + QC
    print(ds.qc())
    model = RegimeModel().fit(ds)
    table = model.transfer_table()                     # cross-system transfer
    dose = DoseResponseModel().fit(ds).predict_dose(3)
    gen = VirtualOrganoidGenerator().fit_cohort(ds)    # or .fit_groups(ds)
    samples = gen.generate("clone_A", n_samples=200)
"""
from .dataset import OrganoidDataset, QCReport, QCItem, classify_feature, load_bundled
from .regime import RegimeModel, group_template_forecast, baselines_table, mape_vector
from .dose import DoseResponseModel
from .generator import VirtualOrganoidGenerator, adversarial_auc

__version__ = "0.1.0"

__all__ = [
    "OrganoidDataset", "QCReport", "QCItem", "classify_feature", "load_bundled",
    "RegimeModel", "group_template_forecast", "baselines_table", "mape_vector",
    "DoseResponseModel", "VirtualOrganoidGenerator", "adversarial_auc",
    "__version__",
]
