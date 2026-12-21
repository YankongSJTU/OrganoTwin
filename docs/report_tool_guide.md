# OrganoTwin report tool — user guide

**`organotwin-report`**: one command turns an organoid / spheroid feature table
into a self-contained HTML report with automatic quality control, per-group
trajectories, cross-system regime transfer, dose–response pharmacology and a
mid-experiment forecast with uncertainty bands.

![Example report](report_screenshot.png)

*The example report on the bundled tumor-spheroid data (reproduced as fig. S6 of
the manuscript). Open the real thing here: [`example_report.html`](example_report.html)
— it is the exact output of the quick start below.*

---

## 1. What the tool is — and is not

| | |
|---|---|
| **Input** | one CSV / tab-separated table of morphological features (one row per organoid per time point per treatment) — typically what OrganoSeg, OrganoID, CellProfiler or a scikit-image `regionprops` loop exports |
| **Output** | `report.html` (a single file; figures are embedded, no internet needed), `qc_report.csv`, `group_sizes.csv` |
| **Runs on** | your laptop; Linux, macOS, Windows (native or WSL). Python ≥ 3.10 |
| **Not** | a web service or a GUI — nothing is uploaded anywhere; the "web page" is a static HTML file written to your disk that you open in any browser |

The report is written for biologists: every section states what was computed
and what to look at. The same models are exposed as a Python API
([section 9](#9-python-api)) and are what the manuscript's analyses use.

---

## 2. Installation

```bash
git clone https://github.com/YankongSJTU/OrganoTwin.git
cd OrganoTwin
pip install -e .              # numpy, pandas, scipy, scikit-learn, matplotlib
```

This installs the package `virtual_organoid` and two commands:
`organotwin-report` (this tool) and `organotwin-reproduce` (reviewer mode —
re-runs the paper's numbers and prints a pass/fail table; see the main
[README](../README.md)).

Verify:

```bash
organotwin-report --help
```

> **Windows without `pip` on PATH?** Use `py -m pip install -e .`. The tool pins
> `OMP_NUM_THREADS=1` automatically; if a native-library clash still occurs,
> run the command from a fresh terminal or set `OMP_NUM_THREADS=1` yourself.

---

## 3. Quick start (reproduces fig. S6)

The repository ships a ready-made input table for 90 doxorubicin-treated tumor
spheroids (3 cell lines × control / 0.6 µM doxorubicin × 24 / 48 / 96 h, 10
morphological features; Diósdi et al., *Sci Data* 2025, CC-BY-4.0):

```bash
organotwin-report --input data_bundled/spheroid3d_long_format.csv --output report_dir
# ... or the bash shortcut:
./report.sh data_bundled/spheroid3d_long_format.csv report_dir
```

Console output:

```
OrganoidDataset('spheroid3d_long_format': 90 rows, 90 organoids, cross_sectional, 3 conditions x 2 treatments x 3 times, 10 features, QC {'errors': 0, 'warnings': 0, 'infos': 2})
[INFO   ] I001-power: min group size 5 -- n>=8-12 per group is recommended to detect ~20% size effects
[INFO   ] I002-crosssectional: cross-sectional design (each organoid imaged once) -- ...
regime learned for: ['doxorubicin']
generator ready (cross_sectional mode)

report -> report_dir/report.html
```

Open `report_dir/report.html` in a browser. You get the six sections shown
above: dataset summary → automatic QC → trajectories → regime transfer (the
leave-one-cell-line-out bar chart: 23.7 % → 8.7 % at 96 h) → forecast note →
how to cite. `report.html` differs from `docs/example_report.html` only in the
dataset name shown in the title.

A second worked example, a longitudinal dose series (retinal organoids under
0 / 1 / 2 / 4 nM of a Wnt surrogate, 12 imaging loops, demo subset):

```bash
organotwin-report --input data_bundled/retina_subset_demo.csv --output report_retina
```

This one adds the **dose response & pharmacology** section (EC₅₀(t), Emax(t)
with bootstrap confidence intervals) and the **mid-experiment forecast** panel.

---

## 4. Preparing your input table

### 4.1 Shape: one row = one organoid, at one time point, under one treatment

| column | required? | meaning | names recognised automatically |
|---|---|---|---|
| **organoid id** | yes | unique label of the physical organoid (well, mask name, tracking id) | `organoid_id`, `org_id`, `organoid`, `sample_id`, `sample`, `id`, `maskname`, `mask_name`, `well` |
| **time** | yes | numeric time (hours, days or imaging loop index — any unit, used as given) | `time`, `time_h`, `time_hrs`, `hours`, `hour`, `day`, `days`, `loop`, `timepoint`, `t` |
| **features** | ≥ 1 | numeric morphological measurements, one column each | any remaining numeric columns |
| **condition** | optional | the "system": cell line, clone, strain, batch, patient … | `condition`, `clone`, `cell_line`, `cellline`, `line`, `model`, `group`, `strain`, `batch` |
| **treatment** | optional | drug label or dose; the value `control` means "no intervention" | `treatment`, `dose`, `drug`, `intervention`, `condition2`, `perturbation` |

Matching ignores case, spaces and underscores (`Cell Line`, `cell_line` and
`CellLine` are the same column). Missing `condition` / `treatment` columns are
tolerated for single-arm experiments (filled with `sample` / `culture`).

Minimal cross-sectional example (two lines, ± drug, one time point):

```csv
organoid_id,condition,treatment,time,Volume,Area,Perimeter,Sphericity,Solidity
A01,A375,control,96,4100000,38200,730,0.71,0.84
A02,A375,control,96,3650000,34100,690,0.69,0.83
...
A31,A375,doxorubicin,96,1200000,11200,400,0.72,0.85
...
```

Longitudinal example — the same organoid appears once per time point:

```csv
organoid_id,condition,treatment,time,area_um2,eccentricity
org01,clone_A,culture,2,0.0412,0.62
org01,clone_A,culture,5,0.0580,0.60
org01,clone_A,culture,8,0.0744,0.58
```

### 4.2 Longitudinal vs cross-sectional is detected automatically

If any organoid id occurs at more than one time point the data are
**longitudinal** (individual trajectories, trajectory generator, mid-experiment
forecast); otherwise **cross-sectional** (population means per time point; the
regime-transfer and dose analyses still apply).

### 4.3 Size-like vs shape-like features

Size features are modelled multiplicatively (log space); shape features
additively. Classification is by column-name pattern:

| typed as **size** if the name contains | typed as **shape** if the name contains |
|---|---|
| `volume`, `area`, `diameter`, `perimeter`, `length`, `width`, `height`, `surface`, `radius`, `feret`, `majoraxis`, `minoraxis`, `count`, `intensity`, `pixels`, `size` | `sphericity`, `circularity`, `solidity`, `compactness`, `convexity`, `aspect`, `roundness`, `elongation`, `ellipticity` |

Shape patterns are checked first (so `FeretAspectRatio` is shape), and a name
matching neither is treated as **shape** (the safe, additive default). The
report's *Dataset summary* lists the two groups so you can check them. Size
features must be > 0 (an **error** is raised otherwise, because they are
log-transformed).

Numeric dose columns (e.g. `dose_nM` next to a `treatment` label) are treated
as metadata, never as features.

### 4.4 Export tips

* Export as **comma-separated UTF-8**. Tables with `;` separators and decimal
  commas (European Excel locales) are detected automatically; override with
  `--sep` / `--decimal` if the auto-detection gets it wrong.
* Keep one row per (organoid, treatment, time). Repeated rows for the same key
  are flagged by QC (`W004`); aggregate or de-duplicate them first.
* Don't pre-log or standardise the features — the tool does that.
* Column order does not matter. Extra text columns are ignored.

---

## 5. What the tool decides on its own

```
treatments in the table
├─ ≥ 2 distinct, not all numeric doses  → RegimeModel   (section 4: leave-one-condition-out transfer)
├─ ≥ 3 numeric dose values*             → DoseResponseModel (section 5: log-dose interpolation, EC50/Emax)
└─ otherwise                            → the corresponding section is omitted
design: longitudinal → trajectory generator + forecast; cross-sectional → population generator
```

\* a treatment counts as a numeric dose if it is a number with an optional unit
suffix written without a space, e.g. `0`, `1`, `2nM`, `0.5µM` (case-insensitive).
Drug names such as `doxorubicin` do not count. Both sections can appear together
(e.g. `vehicle`, `low`, `1nM`, `2nM`, `4nM`).

The value meaning "no intervention" is `control` by default; use
`--control vehicle` (or any label) if yours differs.

---

## 6. Reading the report

### 6.1 Dataset summary
Rows, organoids, design mode, the sets of conditions / treatments / time
points, number of features, QC tally, and which features were typed size
(log space) vs shape (additive). Check this first — a wrong mode or a
mis-typed feature shows up here.

### 6.2 Automatic QC
Every finding carries a level, a code, a message and a detail column with the
recommended action. The same table is written to `qc_report.csv`.

| level | code | meaning | what to do |
|---|---|---|---|
| **error** | `E002-nonpositive` | a size feature has values ≤ 0 (cannot be log-transformed) | fix the segmentation / units; the report is still generated but modelling of that feature is unreliable |
| warning | `W001-power` | some (condition, treatment, time) groups have n < 5 | with n < 5 only very large effects are detectable; plan n ≥ 8–12 for ~20 % effects (see the generator-based power analysis in the paper) |
| warning | `W002-artifact` | **longitudinal only.** An organoid's track is a sustained cohort outlier (robust \|z\| > 6 at ≥ 2 consecutive time points) | typical focus-drift / acquisition artefact; verify the raw images before trusting that track |
| warning | `W003-grid` | **longitudinal only.** Organoids were sampled on different time grids | align onto a common grid (interpolate) before trajectory modelling |
| warning | `W004-duplicates` | repeated rows for the same (organoid, treatment, time) | aggregate or drop them |
| warning | `W006-missing` | missing feature values | check the segmentation; NaNs are dropped pairwise by the models |
| warning | `W007-zerovar` | a feature has (near-)zero variance | remove the column |
| warning | `W008-single-group` | one condition and one treatment only | nothing to compare or transfer — the report still shows trajectories |
| info | `I001-power` | smallest group has 5 ≤ n < 8 | informational |
| info | `I002-crosssectional` | cross-sectional design | informational: trajectories are population means; per-organoid generation does not apply |

An **error** does not stop the report — the console says so — but fix it before
interpreting the numbers.

### 6.3 Trajectories
The first four features (size first). **Longitudinal:** thin translucent lines
are individual organoids and bold lines the group means, coloured by condition.
**Cross-sectional:** mean ± SEM per condition × time, solid = control,
dashed = treated. Look for separations that grow over time and for tracks
that jump (artefacts).

### 6.4 Regime & cross-system transfer
For each held-out condition (cell line / clone) the regime — the
treated/control ratio of the feature vector — is learned from the **other**
conditions and applied to the held-out condition's own control baseline
(leave-one-condition-out, LOCO). Three predictors are compared per time point
by their median error over the feature vector (MAPE, %):

* **null (ignore treatment)** — the control baseline, no regime;
* **regime (per-time)** — the donors' regime at that same time point;
* **regime (pooled)** — the donors' regime averaged over time.

The bar chart shows the median over conditions; the table underneath gives
every condition × time cell. **Reading it:** if the regime bars are clearly
below the null bar, the intervention effect transfers across systems — you can
predict a new line's treated morphology from its control growth plus the
regime learned elsewhere. In the fig. S6 example the mature (96 h) regime
transfers (23.7 % → 8.7 %) while the 24 h regime does not (15.0 % vs 16.8 %).

### 6.5 Dose response & pharmacology
Needs ≥ 3 numeric doses. Left: observed suppression versus control at each
dose (points) and the saturating log-dose interpolator (lines) at up to four
time points. Right: Emax(t) — the maximal suppression — with 95 % bootstrap
confidence intervals (200 resamples). The table gives, per time point, Emax,
EC₅₀, the Hill coefficient `n` with their bootstrap lower / upper bounds and a
`hill_slope_identified` flag. Hill parameters are **descriptive**: with fewer
than three non-zero doses the slope is not identified, and predictions never
rely on it (they use the interpolator). EC₅₀ values that sit at the top of the
dose range mean the effect had not saturated within the tested doses.

### 6.6 Virtual organoids & mid-experiment forecast
**Longitudinal designs.** The generator (Ledoit–Wolf shrinkage covariance of
the cohort's trajectories) is fitted on the whole cohort. The forecast panel
anchors at the middle time point, scales each organoid's anchor measurement by
its group's leave-one-out relative-growth template, and shows the mean
forecast with a 10–90 % band built from the leave-one-out peer fold-changes.
Grey lines are real trajectories. The fidelity table reports, per group, the
real and virtual standard deviation at the last time point, their ratio
(≈ 1 means the virtual cohort reproduces the real dispersion) and a
Kolmogorov–Smirnov p-value for the final-time distribution. Use the generator
in Python (`generate`, `simulate_counterfactual`) to draw virtual individuals
or switch the regime off.
**Cross-sectional designs:** the panel explains that virtual individuals are
drawn per (condition, treatment, time) with `generate_group()` instead.

### 6.7 How to cite / reproduce
The framework equation and a pointer to the reproduction entry point.

---

## 7. Output files

| file | content |
|---|---|
| `report.html` | the report; self-contained (figures are embedded PNGs, no external CSS/JS) — email it, archive it, or drop it in a supplementary package |
| `qc_report.csv` | the QC table (`level, code, message, detail`) |
| `group_sizes.csv` | n per (condition, treatment, time) |

Exit code is `0` on success and `2` when the schema could not be detected
(the message lists the columns found).

---

## 8. Command-line options

```
organotwin-report --input FEATURES.csv [--output DIR] [--control LABEL]
                  [--sep CHAR] [--decimal CHAR]
```

| option | default | description |
|---|---|---|
| `--input`, `-i` | *(required)* | feature table (long format) |
| `--output`, `-o` | `organotwin_report` | output directory (created if needed) |
| `--control` | `control` | treatment value meaning "no intervention" |
| `--sep` | auto (`;` if the file contains one, else `,`) | field separator |
| `--decimal` | auto (`,` when `;` is used, else `.`) | decimal mark |

`python run_analysis.py …` is the same command; `./report.sh CSV [DIR]` is the
bash shortcut (installs the package on first use).

---

## 9. Python API

The report is a thin layer over four classes with a scikit-learn-style API:

```python
from virtual_organoid import (OrganoidDataset, RegimeModel, DoseResponseModel,
                              VirtualOrganoidGenerator, load_bundled)
from virtual_organoid.report_builder import build_report

ds = OrganoidDataset.from_csv("my_features.csv", name="my_experiment")  # or load_bundled("brain")
print(ds.qc())                                                            # QC to console

regime = RegimeModel().fit(ds, control_label="control")    # baseline ⊗ regime
print(regime.transfer_table())                             # leave-one-condition-out table
dose = DoseResponseModel(n_boot=200).fit(ds)               # log-dose interpolation
print(dose.pharmacology())                                 # EC50 / Emax with bootstrap CIs
gen = VirtualOrganoidGenerator().fit_cohort(ds)            # longitudinal cohort
virt = gen.generate("clone_A", n_samples=200)              # virtual organoids

build_report(ds, regime, out_path="report.html", title="My experiment")   # same HTML as the CLI
```

Explicit column mapping is available when the aliases do not match:
`OrganoidDataset.from_csv(path, id_col=…, time_col=…, condition_col=…,
treatment_col=…)`. Feature typing can be overridden with
`feature_config={"my_metric": "size"}`.

---

## 10. Troubleshooting

| symptom | cause → fix |
|---|---|
| `Schema problem: could not detect standard column(s) ['time']` | no column named like the aliases in [4.1](#41-shape-one-row--one-organoid-at-one-time-point-under-one-treatment) → rename, or pass `id_col=` / `time_col=` via the Python API |
| `Schema problem: could not detect … ['organoid_id']` | id column missing or non-numeric-only table → add a unique organoid label |
| `dose fit skipped: …` / `regime fit skipped: …` | the design does not support that model (e.g. only one treated group with controls in one condition) — the console line gives the reason; the other sections are still produced |
| the regime section is missing | fewer than two treatments, **or** all treatments are numeric doses (then the dose section appears instead) |
| the forecast panel shows only a note | cross-sectional data — expected |
| `E002-nonpositive` errors | size features ≤ 0 (log-transform impossible) → check segmentation / units |
| many `W004-duplicates` | several rows per (organoid, treatment, time) → aggregate, or the time column is not recognised as time |
| numbers come out wrong after an Excel export | decimal commas / `;` separators → `--sep ';' --decimal ','` |
| native-library crash or hang on Windows | OpenMP/MKL clash → the tool already sets `OMP_NUM_THREADS=1`; retry in a fresh terminal, or use WSL |
| figures look tiny on a 4K screen | figures are PNGs at 140 dpi, embedded — zoom the browser; the CSS caps them at the page width |

---

## 11. Citation and license

If the report informs a publication, please cite the OrganoTwin manuscript
(see the repository [README](../README.md#data-sources--citation)) and the
producers of the original data when you use the bundled examples. The code is
MIT-licensed ([LICENSE](../LICENSE)).
