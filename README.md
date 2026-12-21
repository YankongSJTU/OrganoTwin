# OrganoTwin

**An interpretable baseline ⊗ regime framework for predicting, transferring, and
generating organoid morphology under intervention.**

OrganoTwin sits *downstream* of organoid image-analysis tools (OrganoSeg, OrganoID,
TransOrga-plus, ...): feed it the feature table they export, and it adds the layer
they don't have — dynamic growth forecasting, cross-system intervention transfer,
dose-axis pharmacology, and generative virtual organoids with calibrated uncertainty.

Core abstraction:

> **state(system, intervention, t) = baseline(system, t) ⊗ regime(intervention, t)**
> — size features respond multiplicatively (log space), shape features additively;
> the regime is learned across systems and tested by leaving whole systems/doses out.

Validated on public data from three organoid/spheroid systems (+ a 2D scratch
prototype): 3D tumor spheroids ± doxorubicin (n=90), longitudinally tracked brain
organoids (n=64), retinal organoids under 4 morphogen doses (n=699 from 8 independent
experiments; external validation with the method unchanged, including
leave-one-experiment-out transfer to entirely unseen batches at 4.9% vs 7.0%
for cross-batch kNN).

> **Manuscript:** *OrganoTwin: Interpretable digital twins forecast organoid
> responses to perturbation and design experiments in silico* (Yan Kong and
> Hui Lu; submitted to *Research*, 2026). This repository is the code and
> software availability for that paper: the package, the analysis scripts
> behind every figure, and the per-figure source-data tables.

| what you want | where |
|---|---|
| analyze **your own** feature table → HTML report (fig. S6) | **[docs/report_tool_guide.md](docs/report_tool_guide.md)** · [example report](docs/example_report.html) |
| re-run the paper's numbers, pass/fail vs published values | `organotwin-reproduce` ([reviewer mode](#1--reviewer-mode--reproduce-the-paper-bundled-data-no-downloads)) |
| the per-figure source-data CSVs | [`source_data/`](source_data/) |
| the script behind a given figure | [`scripts/analysis/`](scripts/analysis/) |

---

## Two one-command entry points

Bash shortcuts (Linux/macOS/WSL/Git-Bash), equivalent to the commands below:

```bash
./reproduce.sh               # paper reproduction, PASS/FAIL table (--full for external retina)
./report.sh my_features.csv  # your CSV -> self-contained HTML report
./test.sh                    # 23 unit tests incl. paper-number guards
```

### 1 · Reviewer mode — reproduce the paper (bundled data, no downloads)

```bash
pip install -e .
organotwin-reproduce            # or: python reproduce_paper.py
```

Runs 8 analysis steps on the ~170 KB of bundled data (spheroid statistics,
time-resolved pharmacodynamics, leave-one-line-out transfer, brain horizon scan,
regime-vs-ML baselines, generative fidelity + counterfactuals, generative
cross-line transfer, and horizon-resolved error / predictive-band calibration /
cross-imaging-site robustness), **compares every metric against the published
value** and prints a PASS/FAIL table (exit code 0 = all pass). Figures + CSVs
land in `results_paper/`.

```bash
organotwin-reproduce --full     # + external retina validation (steps 8, 9, 11;
                                #   auto-downloads 400 MB): forecast, dose axis,
                                #   leave-one-experiment-out cross-batch + horizon
```

Each step runs in its own subprocess (native-library isolation on Windows;
crashed steps are retried) — the coordinator itself never touches numpy/sklearn.

### 2 · Biologist mode — analyze YOUR feature CSV

```bash
organotwin-report --input my_features.csv --output report_dir
# or: python run_analysis.py --input my_features.csv --output report_dir
```

Auto-detects your schema, runs QC, fits the models your design supports, and
writes a **self-contained `report.html`** (QC findings, trajectories, regime
transfer, dose-response + EC50/Emax, mid-experiment forecast bands) plus
`qc_report.csv` and `group_sizes.csv`.

Try it on the bundled example first — this reproduces the report shown in
fig. S6 of the paper exactly:

```bash
organotwin-report --input data_bundled/spheroid3d_long_format.csv --output report_dir
```

The full user guide — input contract, what each report section means, every QC
code and what to do about it, CLI options, Python API, troubleshooting — is
**[docs/report_tool_guide.md](docs/report_tool_guide.md)**; a rendered example
is [docs/example_report.html](docs/example_report.html).

[![Example report](docs/report_screenshot.png)](docs/example_report.html)

Input contract (one row = one organoid at one timepoint):

| column | meaning | aliases auto-detected |
|---|---|---|
| `organoid_id` | unique per physical organoid | org_id, sample, MaskName, ... |
| `condition` | cell line / clone | Clone, cell_line, model, ... (optional → `sample`) |
| `treatment` | drug label or dose | dose, drug, ... (optional → `culture`) |
| numeric dose columns (e.g. `dose_nM`) | metadata, never a feature | — |
| `time` | hours / days / loop | time_h, Day, loop, ... |
| features | numeric, rest of the table | size-like → log space, shape-like → additive |

Built-in QC rules encode real pitfalls: sustained cohort outliers (focus-drift
artifacts), misaligned time grids, **n < 5 power warnings**, non-positive size
features, duplicates, near-zero-variance features.

---

## The 4 core classes (scikit-learn style)

```python
from virtual_organoid import (OrganoidDataset, RegimeModel,
                              DoseResponseModel, VirtualOrganoidGenerator,
                              load_bundled)

# 1. data contract + QC
ds = OrganoidDataset.from_csv("my_features.csv")     # or load_bundled("brain")
print(ds.qc())                                       # artifact / power / grid checks

# 2. baseline ⊗ regime, cross-system transfer
model = RegimeModel().fit(ds)
table = model.transfer_table()    # leave-one-condition-out: null vs regime MAPE
# longitudinal early->late forecasting (anchor x group template):
from virtual_organoid import group_template_forecast
pred = group_template_forecast(ds.wide("size_mm2"), groups, anchor_time=12)

# 3. dose axis: interpolation + Hill pharmacology
dose = DoseResponseModel(n_boot=200).fit(ds, dose_col="treatment")
dose.predict_dose(3)             # saturating log-dose interpolation + warning
dose.pharmacology()              # EC50(t), Emax(t) with bootstrap CIs
dose.lodose_summary()            # leave-one-dose-out validation

# 4. generative virtual organoids
gen = VirtualOrganoidGenerator().fit_cohort(ds)          # longitudinal trajectories
samples = gen.generate("clone_A", n_samples=200)         # Ledoit-Wolf covariance
gen.fit_continuous(knots=(5, 12, 19), embed_knot=12)
cf = gen.simulate_counterfactual("clone_A", intervention=False)  # switch the regime off
gen.fit_groups(ds)                                       # cross-sectional populations
virt = gen.generate_group("A375", 96, treatment="drug", donors=["B", "C"], regime=model)
```

## Five concrete uses for wet-lab projects

1. **Downstream plugin** for OrganoID/OrganoSeg/TransOrga-plus feature tables —
   add dynamics and intervention modelling to a lab that can already measure.
2. **Virtual dosing**: measure a new line's control growth → predict its treated
   morphology (96 h: 8.7% vs 23.7% MAPE); 3 pilot doses → interpolated doses +
   EC50/Emax before the full plate (unseen-dose error halved vs dose-ignorant).
3. **Sample-size simulator**: the covariance generator reproduces real dispersion
   (±0% error) — run Monte-Carlo power analyses in silico before plating
   (how many organoids per group to detect a 20% effect?).
4. **Mid-experiment forecast**: feed day-12 (or loop-72) data → late size
   distribution with 10–90% bands; flag deviating batches early.
5. **Sequential regime updating**: as each new system arrives, the regime prior
   sharpens (the AIVO-Lab closed loop, in miniature).

## Repository layout

```
OrganoTwin/
├── reproduce.sh              # bash shortcut: reviewer mode (one click)
├── report.sh                 # bash shortcut: biologist mode (CSV -> HTML report)
├── test.sh                   # bash shortcut: unit tests
├── reproduce_paper.py        # entry 1: reviewer mode (bundled data -> PASS/FAIL)
├── run_analysis.py           # entry 2: biologist mode (CSV -> HTML report)
├── virtual_organoid/
│   ├── dataset.py            # OrganoidDataset: schema, feature typing, QC
│   ├── regime.py             # RegimeModel: baseline ⊗ regime + transfer
│   ├── dose.py               # DoseResponseModel: log-dose interp + Hill/EC50
│   ├── generator.py          # VirtualOrganoidGenerator: twins + counterfactuals
│   ├── report_builder.py     # self-contained HTML report (biologist mode)
│   ├── repro.py              # paper-reproduction steps (child processes)
│   └── _runner.py            # light orchestrator (no scientific imports)
├── data_bundled/             # ~170 KB of CC-BY-4.0 data (see its README), incl.
│   └── spheroid3d_long_format.csv   # CLI-ready example input (reproduces fig. S6)
├── source_data/              # per-figure source-data CSVs (+ README index)
├── scripts/
│   ├── download_external_data.py   # Zenodo/figshare: retina 400MB, brain 974MB, ...
│   └── analysis/                   # the scripts behind every figure (see its README)
├── docs/
│   ├── report_tool_guide.md        # user guide for organotwin-report
│   ├── example_report.html         # the fig. S6 report itself
│   └── report_screenshot.png
└── tests/                    # 23 unit tests incl. paper-number regression guards
```

## Data sources & citation

All bundled/external data are CC-BY-4.0 — cite the original producers:
- Spheroid morphometrics: Diósdi et al., *Sci Data* 2025 (figshare c.7357135)
- Brain organoids: Zenodo 10301912
- Retinal organoids: Afting et al., *PLoS Biol* 2026 (Zenodo 18198347)
- Scratch prototype: figshare 32347062

Code: MIT license ([LICENSE](LICENSE)). If you use OrganoTwin, please cite the
manuscript above; a Zenodo archive with a persistent DOI will be minted at
acceptance.

## Tests

```bash
python -m pytest tests/ -q          # 23 tests, ~10 s
```

Includes paper-number regression guards: if a refactor shifts the LOCO 96 h
transfer MAPE away from 8.7%, or the brain regime baseline away from 6.9%,
tests fail.

## Known platform notes

- Windows: native OpenMP/MKL stacks occasionally clash. The entry points pin
  `OMP_NUM_THREADS=1` and run every heavy step in a fresh subprocess with
  retries; the coordinator imports no scientific stack at all.
- The full retina external validation needs a one-time 400 MB download
  (`--full` triggers it automatically).
