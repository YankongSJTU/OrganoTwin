# Analysis scripts behind the figures

These are the scripts that produced every panel and every number in the
manuscript (tables are mirrored in [`source_data/`](../../source_data/)). They
operate on the *original* public datasets and write result tables (CSV) and
panels (600-dpi PNG) into `results/`. The packaged re-implementation in
`virtual_organoid/repro.py` (`organotwin-reproduce`) re-derives the headline
numbers from the bundled subsets and checks them against the published values;
these scripts are the full-fidelity path for readers who want to regenerate the
figures themselves.

## Running them

```bash
pip install -e .                                 # package + numpy/pandas/scipy/sklearn/matplotlib
pip install scikit-image tifffile pillow          # only for the image / plate scripts
export ORGANOTWIN_DATA=/path/to/data             # where the archives live (see layout below)
export ORGANOTWIN_RESULTS=/path/to/results       # default: <repo>/results
cd scripts/analysis
python brain_baselines.py                        # any script, in any order within a block
```

All paths are resolved in `common.py` (`DATA`, `RESULTS`); both locations can be
overridden with the environment variables above. Scripts are independent
command-line programs (no arguments); the expected runtime is seconds to a few
minutes each, except the power simulations (`in_silico_design.py`,
`multifeature_power.py`), which run 800–1,200 Monte-Carlo replicates per grid
point.

### Expected data layout under `$ORGANOTWIN_DATA`

| path | content | source | size |
|---|---|---|---|
| `spheroid3D_features/Features_um.csv` | 90 tumor spheroids × 20 morphological features (vendor format) | figshare collection [7357135](https://doi.org/10.6084/m9.figshare.c.7357135) — Diósdi et al., *Sci Data* 2025 | 50 KB |
| `spheroid3D_features/MIP_masks.zip` | segmentation masks for fig. S2 | same collection (`python ../download_external_data.py --which spheroid_masks`) | 520 KB |
| `brainOrganoid/extracted/data/dataset_overview.csv` | longitudinal brain-organoid sizes, 64 organoids × 10 days × 2 labs | Zenodo [10301912](https://zenodo.org/records/10301912) `data.zip`, unpacked (`--which brain`) | 974 MB |
| `retinaOrganoid/Extended_Data_2.csv` | retinal organoids, 10 features × 12 loops × 4 doses, 699 organoids | Zenodo [18198347](https://zenodo.org/records/18198347) — Afting et al., *PLoS Biol* 2026 (`--which retina`) | 400 MB |
| `3tumorZstacked3D/32347062.zip` | 2D wound-healing scratch-assay time-lapse (prototype, fig. S4) | figshare [32347062](https://figshare.com/articles/dataset/32347062) (`--which scratch`) | 11 GB |

All datasets are CC-BY-4.0; cite the original producers. Small subsets of the
first, third and fourth tables ship in [`data_bundled/`](../../data_bundled/) for
the package's own tests and reproduction mode.

## Script → figure → outputs

Outputs land in `$ORGANOTWIN_RESULTS`; CSV names match the files in
`source_data/`.

### Tumor spheroids ± doxorubicin — Fig. 2, figs. S1–S2

| script | figure | outputs |
|---|---|---|
| `spheroid3d_masks.py` | fig. S2 | `spheroid3d_mask_validation.png`, `spheroid3d_mask_montage.png` |
| `spheroid3d_morpho.py` | Fig. 2A, table S1, fig. S1 | `spheroid3d_stats.csv`, `spheroid3d_trajectories.png`, `spheroid3d_pca.png` |
| `spheroid3d_growth.py` | Fig. 2B | `spheroid3d_growth_fit.csv`, `spheroid3d_growth.png` |
| `spheroid3d_sensitivity.py` | Fig. 2, B and C | `spheroid3d_sensitivity.csv`, `spheroid3d_sensitivity.png`, `spheroid3d_voltraj.png` |
| `virtual_organoid.py` | Fig. 2, D and E, table S2 | `virtual_organoid_transfer.csv`, `virtual_organoid_transfer.png`, `virtual_organoid_card.png` |
| `virtual_organoid_unified.py` | Fig. 2E, Fig. 4B | `virtual_organoid_unified.csv`, `virtual_organoid_unified.png` |

### Brain organoids, early → late forecasting — Fig. 3, fig. S5

| script | figure | outputs |
|---|---|---|
| `brain_growth.py` | Fig. 3A | `brain_growth_fit.csv`, `brain_growth_trajectories.png`, `brain_growth_forecast.png` |
| `brain_predict_horizon.py` | Fig. 3B | `brain_predict_horizon.csv`, `brain_predict_horizon.png` |
| `brain_regime_model.py` | Fig. 3C | `brain_regime_compare.csv`, `brain_regime_compare.png` |
| `brain_baselines.py` | Fig. 3D, table S3 | `brain_baselines.csv`, `brain_baselines.png` |
| `brain_horizon_robustness.py` | Fig. 3, E and F, fig. S5B | `brain_horizon_curve.csv`, `brain_horizon_coverage.csv`, `brain_cross_site.csv`, `brain_cross_site_per_organoid.csv`, `brain_robust_panel_{a,b,c}.png`, `brain_horizon_robustness.png` |
| `wilcoxon_tests.py` | tables S3, S4 | `wilcoxon_paired_tests.csv` (reads `brain_baselines.csv` and `retina_forecast.csv`) |

### Generative layer — Fig. 4, fig. S3

| script | figure | outputs |
|---|---|---|
| `virtual_organoid_v2.py` | Fig. 4A | `virtual_organoid_v2.csv`, `virtual_organoid_v2.png` |
| `virtual_organoid_sim.py` | fig. S3 | `virtual_organoid_sim.csv`, `virtual_organoid_sim.png` |
| `virtual_organoid_continuous.py` | fig. S3 | `virtual_organoid_continuous.csv`, `virtual_organoid_continuous.png` |
| `retina_joint_generator.py` | Fig. 4, C to F | `retina_joint_generator.csv`, `joint_traj.png`, `joint_sd.png`, `joint_corr.png`, `joint_ac1.png` |

### Retinal organoids, external validation and the dose axis — Fig. 5

| script | figure | outputs |
|---|---|---|
| `retina_external.py` | Fig. 5, A and B | `retina_forecast.csv`, `ext_growth.png`, `ext_forecast.png` |
| `retina_gp_baseline.py` | Fig. 5B | `retina_gp_baseline.csv` |
| `retina_multifeature_forecast.py` | Fig. 5D, table S4 | `retina_multifeature_forecast.csv`, `retina_multifeature_aggregation_diagnostic.csv`, `ext_multifeat.png` |
| `retina_dose_hill.py` | Fig. 5, E to H, table S5 | `retina_dose_hill_params.csv`, `retina_dose_hill_lodo.csv`, `retina_dose_hill_lodo_per_individual.csv`, `dose_fits.png`, `dose_ec50.png`, `dose_emax.png`, `dose_lodo.png`, `ext_lodo.png` |
| `retina_cross_batch.py` | Fig. 5, I and J, table S7 | `retina_cross_batch_per_organoid.csv`, `retina_horizon_curve.csv`, `retina_cross_batch.png`, `retina_xbatch_panel_{a,b}.png` |

### In-silico experiment design — Fig. 6

| script | figure | outputs |
|---|---|---|
| `in_silico_design.py` | Fig. 6, A to C | `insilico_power_curves.csv`, `insilico_minimal_n.csv`, `insilico_typeI.csv`, `insilico_analytic.csv`, `insilico_sequential_updating.csv`, `design_power.png`, `design_analytic.png`, `design_seq.png` |
| `multifeature_power.py` | Fig. 6D | `multifeature_power_curves.csv`, `multifeature_minimal_n.csv`, `multifeature_typeI.csv`, `multifeature_denoising.csv`, `design_multifeat.png` |

### Scratch-assay prototype — fig. S4

| script | figure | outputs |
|---|---|---|
| `segment.py` | — | wound masks (in memory, used by `measure_all.py`) |
| `qc_segment.py` | — | `qc_segmentation.png` |
| `measure_all.py` | fig. S4 | `wound_timeseries.csv` |
| `fit_forecast.py` | fig. S4 | `fit_params.csv`, `curves_by_dose.png`, `curves_per_replicate.png`, `fit_forecast.png` |

### Schematics and plates — Fig. 1, fig. S5A, fig. S6, all plates

| script | figure | outputs |
|---|---|---|
| `fig1_paradigm.py` | Fig. 1A | `fig1_paradigm_v3.png` |
| `fig1_redraw.py` | Fig. 1B, fig. S5A | `fig1_variants/*`, `fig1_framework_v3.png`, `stat_engine_v3.png` |
| `compose_research.py` | all | `results/figures_png/fig*.png`, `results/figures_tiff/fig*.tiff` (lettered 600-dpi plates; needs every panel above plus `software_report.png`, a screen capture of `organotwin-report`'s output on the bundled spheroid example — see [`docs/report_tool_guide.md`](../../docs/report_tool_guide.md)) |

## Conventions

* Errors are absolute percentage errors. The per-organoid error behind Fig. 3,
  C and D, and tables S3–S4 is each organoid's **median** APE over the five
  target days; the figure value is the median across organoids.
* Every random procedure is seeded; re-running a script reproduces its CSV
  byte-for-byte on the same platform (cross-platform differences are limited to
  floating-point noise in the last digits).
* `common.py` holds the shared loaders, the cell-line code map for the spheroid
  vendor file, and the data / results roots.

### Patient-derived tumor organoids (fig. 5, K–O; table S8) — data not distributed

`pdo_longitudinal.py` (fig. 5, K–O; table S8) and `pdo_decision_calls.py` (fig. 5O) are the
final scripts behind the patient-derived cohort. The underlying tables are **not** in the
repository: they are available from the corresponding author on reasonable request. Place
`pdo_crc_well_area.csv` and `pdo_crc_ctg.csv` in `data/pdo_crc/` (or point
`ORGANOTWIN_PDO_DIR` at the folder), then run `pdo_longitudinal.py` followed by
`pdo_decision_calls.py`, then `pdo_sensitivity.py` (robustness checks quoted in the text:
the 5 µM cisplatin arm retained, responsive calls without the trivial arms, the fold error on
the headline statistic). Their per-well output tables are git-ignored and not for
redistribution. There is no reviewer-mode reproduction step for this cohort.
