"""OrganoidDataset: the data contract, feature classification and automatic QC.

Standard input (long format, one row = one organoid at one timepoint):

    organoid_id, condition, treatment, time, <feature columns...>

* ``organoid_id``  -- unique per physical organoid. If an id appears at several
  timepoints the dataset is LONGITUDINAL; otherwise CROSS-SECTIONAL (population
  trajectories, as in the spheroid benchmark).
* ``condition``    -- cell line / clone / strain (the "system" axis).
* ``treatment``    -- drug label or numeric dose (the "intervention" axis).
* ``time``         -- hours / days / loop index (numeric).

Column aliases are auto-detected (e.g. ``org_id``, ``Clone``, ``time_h``,
``Day``, ``loop`` ...). Feature columns are every remaining numeric column.

Features are classified into
  SIZE  -- multiplicative effects, analysed in log space
          (volume, area, diameter, perimeter, ...)
  SHAPE -- additive effects, analysed on the natural scale
          (sphericity, circularity, solidity, compactness, convexity,
           aspect ratios, ...)

QC rules encode the pitfalls hit while developing the framework:
step-jump acquisition artifacts (the scratch assay's focus-drift well),
misaligned time grids, per-group n < 5 statistical-power warnings,
non-positive size features, duplicate keys, near-zero-variance features.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np
import pandas as pd

ID_ALIASES = ("organoid_id", "org_id", "organoid", "sample_id", "sample", "id",
              "maskname", "mask_name", "well")
CONDITION_ALIASES = ("condition", "clone", "cell_line", "cellline", "line",
                     "model", "group", "strain", "batch")
TREATMENT_ALIASES = ("treatment", "dose", "drug", "intervention", "condition2",
                     "perturbation")
TIME_ALIASES = ("time", "time_h", "time_hrs", "hours", "hour", "day", "days",
                "loop", "timepoint", "t")

SHAPE_PATTERNS = ("sphericity", "circularity", "solidity", "compactness",
                  "convexity", "aspect", "roundness", "elongation", "ellipticity",
                  "feretaspect")
SIZE_PATTERNS = ("volume", "area", "diameter", "perimeter", "length", "width",
                 "height", "surface", "radius", "feret", "majoraxis", "minoraxis",
                 "count", "intensity", "pixels", "size")


@dataclass
class QCItem:
    level: str            # "error" | "warning" | "info"
    code: str
    message: str
    detail: str = ""


@dataclass
class QCReport:
    items: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.level == "error" for i in self.items)

    def add(self, level, code, message, detail=""):
        self.items.append(QCItem(level, code, message, detail))

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([vars(i) for i in self.items] or
                            [{"level": "", "code": "-", "message": "no issues", "detail": ""}])

    def summary(self) -> dict:
        return {"errors": sum(i.level == "error" for i in self.items),
                "warnings": sum(i.level == "warning" for i in self.items),
                "infos": sum(i.level == "info" for i in self.items)}

    def __str__(self):
        lines = [f"[{i.level.upper():7s}] {i.code}: {i.message}"
                 + (f" -- {i.detail}" if i.detail else "") for i in self.items]
        return "\n".join(lines) or "QC: no issues."


def _find_col(df: pd.DataFrame, aliases):
    low = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    for a in aliases:
        key = a.replace("_", "")
        if key in low:
            return low[key]
    return None


def classify_feature(name: str, default: str = "shape") -> str:
    n = name.lower().replace("_", "").replace(" ", "")
    if any(p in n for p in SHAPE_PATTERNS):
        return "shape"
    if any(p in n for p in SIZE_PATTERNS):
        return "size"
    return default


class OrganoidDataset:
    """Validated container for organoid feature tables (long format)."""

    def __init__(self, df: pd.DataFrame, id_col=None, condition_col=None,
                 treatment_col=None, time_col=None, feature_config=None,
                 name: str = "dataset"):
        self.name = name
        self.id_col = id_col or _find_col(df, ID_ALIASES)
        self.condition_col = condition_col or _find_col(df, CONDITION_ALIASES)
        self.treatment_col = treatment_col or _find_col(df, TREATMENT_ALIASES)
        self.time_col = time_col or _find_col(df, TIME_ALIASES)
        missing = [lbl for lbl, c in
                   [("organoid_id", self.id_col), ("time", self.time_col)] if c is None]
        if missing:
            raise ValueError(
                f"could not detect standard column(s) {missing}; pass id_col=..., "
                f"time_col=... explicitly. Found columns: {list(df.columns)}")

        # condition / treatment are optional: single-cohort, single-arm designs
        # (e.g. a longitudinal culture without a control group) get constants
        self.df = df.copy()
        if self.condition_col is None:
            self.df["condition"] = "sample"
            self.condition_col = "condition"
        if self.treatment_col is None:
            self.df["treatment"] = "culture"
            self.treatment_col = "treatment"
        self.df[self.time_col] = pd.to_numeric(self.df[self.time_col], errors="coerce")

        reserved = {self.id_col, self.condition_col, self.treatment_col, self.time_col}
        # numeric metadata (a numeric dose/concentration column that duplicates the
        # treatment label) is not a morphological feature
        _meta_like = re.compile(r"^(dose|conc|concentration|conc_?nM|dose_?nM)", re.I)
        num_cols = [c for c in df.columns if c not in reserved
                    and pd.api.types.is_numeric_dtype(df[c])
                    and not _meta_like.match(str(c))]
        self.features = list(num_cols)
        if feature_config:
            self.feature_types = {f: feature_config.get(f, classify_feature(f))
                                  for f in self.features}
        else:
            self.feature_types = {f: classify_feature(f) for f in self.features}
        self.size_features = [f for f in self.features if self.feature_types[f] == "size"]
        self.shape_features = [f for f in self.features if self.feature_types[f] == "shape"]

        self._qc = None

    # ---------------- constructors ----------------
    @classmethod
    def from_csv(cls, path, **kwargs):
        path = Path(path)
        name = kwargs.pop("name", path.stem)
        sep = kwargs.pop("sep", None) or (";" if path.suffix.lower() in (".csv",) and ";" in
                                          path.read_text(errors="ignore")[:4000] else ",")
        decimal = kwargs.pop("decimal", None) or ("," if sep == ";" else ".")
        col_kwargs = {k: kwargs.pop(k) for k in list(kwargs)
                      if k in ("id_col", "condition_col", "treatment_col",
                               "time_col", "feature_config")}
        df = pd.read_csv(path, sep=sep, decimal=decimal, **kwargs)
        return cls(df, name=name, **col_kwargs)

    # ---------------- basic properties ----------------
    @property
    def mode(self) -> str:
        reps = self.df.groupby(self.id_col)[self.time_col].nunique()
        return "longitudinal" if (reps > 1).any() else "cross_sectional"

    @property
    def conditions(self):
        return sorted(self.df[self.condition_col].unique())

    @property
    def treatments(self):
        return sorted(self.df[self.treatment_col].unique(), key=str)

    @property
    def times(self):
        return sorted(self.df[self.time_col].unique())

    def n_per_group(self) -> pd.DataFrame:
        return (self.df.groupby([self.condition_col, self.treatment_col, self.time_col])
                .size().rename("n").reset_index())

    def group_mean(self, condition, treatment, time, features=None) -> pd.Series:
        m = ((self.df[self.condition_col] == condition)
             & (self.df[self.treatment_col] == treatment)
             & (self.df[self.time_col] == time))
        sub = self.df.loc[m]
        if len(sub) == 0:
            raise KeyError(f"no rows for ({condition}, {treatment}, {time})")
        return sub[features or self.features].mean()

    def wide(self, feature: str, value_col=None) -> pd.DataFrame:
        """Pivot to (organoid x time) for one feature (longitudinal data)."""
        val = value_col or feature
        return self.df.pivot_table(index=self.id_col, columns=self.time_col,
                                   values=val).dropna(axis=0, how="any")

    def work_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Log the SIZE features (work space), leave SHAPE features as-is."""
        W = df.copy()
        for f in self.size_features:
            W[f] = np.log(W[f])
        return W

    # ---------------- QC ----------------
    def qc(self, recompute=False) -> QCReport:
        if self._qc is not None and not recompute:
            return self._qc
        rep = QCReport()
        df, idc, cc, tc, tm = (self.df, self.id_col, self.condition_col,
                               self.treatment_col, self.time_col)

        # duplicates of the observation key (organoid, treatment, time)
        dup = df.duplicated(subset=[idc, tc, tm]).sum()
        if dup:
            rep.add("warning", "W004-duplicates", f"{dup} duplicate (id, treatment, time) rows",
                    "aggregate or drop them before modelling")

        # missing values
        miss = int(df[self.features].isna().sum().sum())
        if miss:
            cols = df[self.features].isna().sum()
            rep.add("warning", "W006-missing", f"{miss} missing feature values",
                    f"columns: {dict(cols[cols > 0])}")

        # per-group sample size (power warning)
        nmin = self.n_per_group().n.min()
        small = self.n_per_group().query("n < 5")
        if len(small):
            rep.add("warning", "W001-power", f"{len(small)} groups have n<5 (min {nmin})",
                    "with n<5 per group only very large effects (|delta|>0.9) are detectable; "
                    "plan n>=8 for ~20% effects (see generator-based power analysis)")
        elif nmin < 8:
            rep.add("info", "I001-power", f"min group size {nmin}",
                    "n>=8-12 per group is recommended to detect ~20% size effects")

        # non-positive size features
        for f in self.size_features:
            bad = (df[f] <= 0).sum()
            if bad:
                rep.add("error", "E002-nonpositive",
                        f"size feature '{f}' has {bad} non-positive values",
                        "size features must be > 0 (they are log-transformed)")

        # near-zero-variance features
        for f in self.features:
            if df[f].std() is not np.nan and np.nanstd(df[f]) < 1e-12:
                rep.add("warning", "W007-zerovar", f"feature '{f}' has (near) zero variance")

        if self.mode == "longitudinal":
            # time-grid alignment
            grids = df.groupby(idc)[tm].agg(lambda s: tuple(sorted(s.unique())))
            if grids.nunique() > 1:
                rep.add("warning", "W003-grid",
                        f"{grids.nunique()} different time grids across organoids",
                        "align onto a common grid (interpolate) before trajectory models")
            # sustained cohort-outlier detection (focus-drift artifacts etc.)
            outliers = self._detect_cohort_outliers()
            for (oid, f), info in outliers.items():
                rep.add("warning", "W002-artifact",
                        f"organoid '{oid}', feature '{f}': sustained cohort outlier "
                        f"(max |z|={info['max_abs_z']:.0f}) from t={info['t']:g} on",
                        "possible focus-drift / acquisition artifact; verify the raw images "
                        "(the scratch benchmark excluded such a well)")
        else:
            rep.add("info", "I002-crosssectional",
                    "cross-sectional design (each organoid imaged once)",
                    "trajectories are population means; regime/transfer analyses apply, "
                    "per-organoid trajectory generation does not")

        if len(self.conditions) < 2 and len(self.treatments) < 2:
            rep.add("warning", "W008-single-group",
                    "only one condition and one treatment: nothing to compare or transfer")

        self._qc = rep
        return rep

    def _detect_cohort_outliers(self, z_thresh: float = 6.0, min_consecutive: int = 2):
        """Sustained cohort-outlier detection (the scratch benchmark's focus-drift
        well): a track whose values sit many robust MADs away from its
        condition's cohort at >= ``min_consecutive`` consecutive timepoints.

        Per (condition, feature, time) we compute robust z-scores in the work
        space (log for size features). This separates acquisition artifacts from
        biology: biphasic growth and clone effects shift the WHOLE cohort, while
        a focus-drift jump puts one track far outside every peer at the same
        timepoint, sustained. Automatic disambiguation is impossible in general
        -- QC flags candidates for raw-image verification.
        """
        out = {}
        if self.mode != "longitudinal" or not self.features:
            return out
        df = self.df
        key = pd.MultiIndex.from_arrays([df[self.condition_col], df[self.time_col]])
        for f in self.features:
            y = df[f].to_numpy(dtype=float)
            if f in self.size_features and (df[f] > 0).all():
                y = np.log(y)                       # work space of size features
            s = pd.Series(y)
            med = s.groupby(key).transform("median")
            mad = (s - med).abs().groupby(key).transform("median")
            scale = (1.4826 * mad).replace(0, np.nan)
            scale = scale.fillna(s.std() or 1.0)
            z = ((s - med) / scale).values
            ztab = pd.DataFrame({"id": df[self.id_col].values,
                                 "time": df[self.time_col].values, "z": z})
            for oid, sub in ztab.groupby("id"):
                sub = sub.sort_values("time")
                zz = sub.z.values
                run = 0
                for i, v in enumerate(zz):
                    run = run + 1 if abs(v) > z_thresh else 0
                    if run >= min_consecutive:
                        out[(oid, f)] = {"max_abs_z": float(np.nanmax(np.abs(zz))),
                                         "t": float(sub.time.iloc[i])}
                        break
        return out

    def keep_features(self, feats):
        """Restrict the dataset to the given feature list (order preserved)."""
        missing = [f for f in feats if f not in self.df.columns]
        if missing:
            raise ValueError(f"features not found: {missing}")
        drop = [c for c in self.features if c not in feats]
        self.df = self.df.drop(columns=drop)
        self.features = list(feats)
        self.feature_types = {f: self.feature_types.get(f, classify_feature(f)) for f in feats}
        self.size_features = [f for f in feats if self.feature_types[f] == "size"]
        self.shape_features = [f for f in feats if self.feature_types[f] == "shape"]
        self._qc = None
        return self

    # ---------------- reporting ----------------
    def summary(self) -> dict:
        return {
            "name": self.name, "rows": len(self.df),
            "organoids": self.df[self.id_col].nunique(),
            "mode": self.mode,
            "conditions": self.conditions, "treatments": self.treatments,
            "times": [float(t) for t in self.times],
            "n_features": len(self.features),
            "size_features": self.size_features, "shape_features": self.shape_features,
            "qc": self.qc().summary(),
        }

    def __repr__(self):
        s = self.summary()
        return (f"OrganoidDataset('{s['name']}': {s['rows']} rows, {s['organoids']} organoids, "
                f"{s['mode']}, {len(s['conditions'])} conditions x {len(s['treatments'])} "
                f"treatments x {len(s['times'])} times, {s['n_features']} features, "
                f"QC {s['qc']})")


# ---------------- bundled datasets ----------------
_BUNDLED_DIR = Path(__file__).resolve().parent.parent / "data_bundled"


def load_bundled(name: str, **kwargs) -> OrganoidDataset:
    """Load one of the small datasets shipped with the package.

    * ``"spheroid"`` -- 3D tumor-spheroid morphometrics (90 spheroids, 3 lines,
      +/- doxorubicin 0.6 uM, 24/48/96 h; cross-sectional). Original: figshare
      collection 10.6084/m9.figshare.c.7357135 (Diósdi et al., Sci Data 2025,
      CC-BY-4.0). The vendor CSV uses ';' separators and decimal commas and
      encodes the design in ``MaskName`` (e.g. ``B+_48h_...``); the adapter
      decodes it into the standard schema.
    * ``"brain"`` -- longitudinal brain organoids (64 ids x 10 days x 4 clones;
      per (id, day) the two labs are averaged; µm² converted to mm²).
      Original: Zenodo 10301912, CC-BY-4.0.
    * ``"retina_demo"`` -- 30 organoids per morphogen dose (0/1/2/4 nM) x 12
      aligned timepoints, for quick tests only. Original: Zenodo 18198347
      (Afting et al., PLoS Biol 2026), CC-BY-4.0. Use
      ``scripts/download_external_data.py`` + the full CSV for paper-exact
      external validation.
    """
    if name == "spheroid":
        df = pd.read_csv(_BUNDLED_DIR / "spheroid3d_Features_um.csv",
                         sep=";", decimal=",").dropna(subset=["MaskName"])
        code = df["MaskName"].str.extract(r"^([ABC])(\+?)_(\d+)h_")
        df["organoid_id"] = df["MaskName"]
        df["condition"] = code[0].map({"A": "T-47D", "B": "A375", "C": "MG-63"})
        df["treatment"] = np.where(code[1] == "+", "doxorubicin", "control")
        df["time"] = code[2].astype(int)
        feats = ["Volume", "EquivalentDiameter", "Area", "Perimeter", "Sphericity",
                 "Circularity", "Solidity", "Compactness", "Convexity", "FeretAspectRatio"]
        return OrganoidDataset(df, feature_config={f: ("size" if f in feats[:4] else "shape")
                                                   for f in feats},
                               name="spheroid3d_bundled", **kwargs).keep_features(feats)
    if name == "brain":
        df = pd.read_csv(_BUNDLED_DIR / "brain_dataset_overview.csv")
        g = (df.groupby(["org_id", "Clone", "Day"], as_index=False)
             ["org_size_mikrometer2"].mean())
        g["size_mm2"] = g["org_size_mikrometer2"] / 1e6
        g = g.rename(columns={"org_id": "organoid_id", "Clone": "condition"})
        g["treatment"] = "culture"
        g = g.rename(columns={"Day": "time"})
        return OrganoidDataset(g[["organoid_id", "condition", "treatment", "time", "size_mm2"]],
                               feature_config={"size_mm2": "size"}, name="brain_bundled",
                               **kwargs)
    if name == "retina_demo":
        df = pd.read_csv(_BUNDLED_DIR / "retina_subset_demo.csv")
        return OrganoidDataset(df, feature_config={"area_px": "size"},
                               name="retina_demo_bundled", **kwargs)
    raise ValueError(f"unknown bundled dataset '{name}'; "
                     f"choose from 'spheroid', 'brain', 'retina_demo'")
