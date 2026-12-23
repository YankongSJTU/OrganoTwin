# Per-figure source data

One CSV per result table behind the figures and supplementary tables of the
manuscript. Files are flat, UTF-8, comma-separated, with a header row; the
`Index` sheet of the Supplementary Data workbook lists the same mapping.

| Figure / table | File | Rows | Columns | Content |
|---|---|---:|---:|---|
| Fig. 2A; table S1; fig. S1 | [`spheroid3d_stats.csv`](spheroid3d_stats.csv) | 40 | 9 | Doxorubicin effect per feature (Mann-Whitney, FDR, Cliff's delta) and per-line growth fits |
| Fig. 2A; table S1; fig. S1 | [`spheroid3d_growth_fit.csv`](spheroid3d_growth_fit.csv) | 6 | 5 | Doxorubicin effect per feature (Mann-Whitney, FDR, Cliff's delta) and per-line growth fits |
| Fig. 2, B and C | [`spheroid3d_sensitivity.csv`](spheroid3d_sensitivity.csv) | 9 | 8 | Time-resolved volume sensitivity per cell line |
| Fig. 2D; table S2 | [`virtual_organoid_transfer.csv`](virtual_organoid_transfer.csv) | 9 | 5 | Leave-one-cell-line-out transfer, regime versus drug-ignorant null, per line and time |
| Fig. 2E; Fig. 4B | [`virtual_organoid_unified.csv`](virtual_organoid_unified.csv) | 9 | 4 | Generate-and-intervene model: unseen treated states |
| Fig. 3A | [`brain_growth_fit.csv`](brain_growth_fit.csv) | 64 | 7 | Brain-organoid trajectories and per-clone growth fits |
| Fig. 3B | [`brain_predict_horizon.csv`](brain_predict_horizon.csv) | 320 | 5 | Logistic extrapolation versus fitting cutoff |
| Fig. 3C | [`brain_regime_compare.csv`](brain_regime_compare.csv) | 64 | 5 | Regime model versus logistic and persistence, per organoid (median APE over days 16-30) |
| Fig. 3D; table S3 | [`brain_baselines.csv`](brain_baselines.csv) | 64 | 7 | Seven-model comparison, per organoid, with paired Wilcoxon tests |
| Fig. 3D; table S3 | [`wilcoxon_paired_tests.csv`](wilcoxon_paired_tests.csv) | 11 | 7 | Seven-model comparison, per organoid, with paired Wilcoxon tests |
| Fig. 3E; fig. S5B | [`brain_horizon_curve.csv`](brain_horizon_curve.csv) | 35 | 6 | Error and 10-90% band coverage versus forecast horizon |
| Fig. 3E; fig. S5B | [`brain_horizon_coverage.csv`](brain_horizon_coverage.csv) | 5 | 5 | Error and 10-90% band coverage versus forecast horizon |
| Fig. 3F | [`brain_cross_site.csv`](brain_cross_site.csv) | 4 | 8 | Imaging-site robustness |
| Fig. 3F | [`brain_cross_site_per_organoid.csv`](brain_cross_site_per_organoid.csv) | 64 | 4 | Imaging-site robustness |
| Fig. 4A | [`virtual_organoid_v2.csv`](virtual_organoid_v2.csv) | 4 | 5 | Ledoit-Wolf residual-covariance generator checks |
| Fig. 4, C to F | [`retina_joint_generator.csv`](retina_joint_generator.csv) | 4 | 14 | Joint Kronecker generator fidelity checks |
| Fig. 5, A and B | [`retina_forecast.csv`](retina_forecast.csv) | 699 | 6 | Univariate early-to-late retinal forecast |
| Fig. 5, A and B | [`retina_gp_baseline.csv`](retina_gp_baseline.csv) | 699 | 3 | Univariate early-to-late retinal forecast |
| Fig. 5D; table S4 | [`retina_multifeature_forecast.csv`](retina_multifeature_forecast.csv) | 699 | 5 | 10-feature early-to-late forecast and size/shape branch statistics |
| Fig. 5D; table S4 | [`retina_multifeature_aggregation_diagnostic.csv`](retina_multifeature_aggregation_diagnostic.csv) | 1 | 10 | 10-feature early-to-late forecast and size/shape branch statistics |
| Fig. 5, E to H; table S5 | [`retina_dose_hill_params.csv`](retina_dose_hill_params.csv) | 12 | 4 | Hill fits, EC50/Emax, and leave-one-dose-out interpolation |
| Fig. 5, E to H; table S5 | [`retina_dose_hill_lodo.csv`](retina_dose_hill_lodo.csv) | 12 | 4 | Hill fits, EC50/Emax, and leave-one-dose-out interpolation |
| Fig. 5, E to H; table S5 | [`retina_dose_hill_lodo_per_individual.csv`](retina_dose_hill_lodo_per_individual.csv) | 1560 | 4 | Hill fits, EC50/Emax, and leave-one-dose-out interpolation |
| Fig. 5, I and J; table S7 | [`retina_cross_batch_per_organoid.csv`](retina_cross_batch_per_organoid.csv) | 699 | 10 | Leave-one-experiment-out cross-batch forecast and horizon curve |
| Fig. 5, I and J; table S7 | [`retina_horizon_curve.csv`](retina_horizon_curve.csv) | 48 | 4 | Leave-one-experiment-out cross-batch forecast and horizon curve |
| Fig. 6, A and B | [`insilico_power_curves.csv`](insilico_power_curves.csv) | 40 | 4 | Univariate power analysis, minimal n, type-I error, analytic variance prediction |
| Fig. 6, A and B | [`insilico_minimal_n.csv`](insilico_minimal_n.csv) | 4 | 3 | Univariate power analysis, minimal n, type-I error, analytic variance prediction |
| Fig. 6, A and B | [`insilico_typeI.csv`](insilico_typeI.csv) | 4 | 4 | Univariate power analysis, minimal n, type-I error, analytic variance prediction |
| Fig. 6, A and B | [`insilico_analytic.csv`](insilico_analytic.csv) | 4 | 10 | Univariate power analysis, minimal n, type-I error, analytic variance prediction |
| Fig. 6C | [`insilico_sequential_updating.csv`](insilico_sequential_updating.csv) | 27 | 4 | Sequential empirical-Bayes regime updating |
| Fig. 6D | [`multifeature_power_curves.csv`](multifeature_power_curves.csv) | 40 | 3 | Multivariate endpoint planning on the retinal generator |
| Fig. 6D | [`multifeature_minimal_n.csv`](multifeature_minimal_n.csv) | 4 | 2 | Multivariate endpoint planning on the retinal generator |
| Fig. 6D | [`multifeature_typeI.csv`](multifeature_typeI.csv) | 12 | 3 | Multivariate endpoint planning on the retinal generator |
| Fig. 6D | [`multifeature_denoising.csv`](multifeature_denoising.csv) | 2 | 6 | Multivariate endpoint planning on the retinal generator |
| fig. S3 | [`virtual_organoid_sim.csv`](virtual_organoid_sim.csv) | 4 | 7 | No-switch counterfactual and continuous spline variant |
| fig. S3 | [`virtual_organoid_continuous.csv`](virtual_organoid_continuous.csv) | 4 | 2 | No-switch counterfactual and continuous spline variant |
| fig. S3 | [`fit_params.csv`](fit_params.csv) | 15 | 6 | No-switch counterfactual and continuous spline variant |
| fig. S4 | [`wound_timeseries.csv`](wound_timeseries.csv) | 450 | 7 | Scratch-assay prototype closure curves |
| fig. S6 | [`group_sizes.csv`](group_sizes.csv) | 18 | 4 | Example software report (the report itself: `docs/example_report.html`) |
| fig. S6 | [`qc_report.csv`](qc_report.csv) | 2 | 4 | Example software report (the report itself: `docs/example_report.html`) |

## Notes

- `fig. S6` is a screen capture of the HTML report written by `organotwin-report`
  on the bundled spheroid example; the report itself is shipped as
  [`docs/example_report.html`](../docs/example_report.html) and its two CSV
  companions (`group_sizes.csv`, `qc_report.csv`) are listed above.
- **Error statistic.** Per-organoid error columns (e.g. `regime_mape`,
  `logistic_mape`, or the model columns of `brain_baselines.csv`) hold, for each
  organoid, the *median* absolute percentage error over the target days — the
  statistic used throughout the manuscript — despite the historical `_mape`
  suffix. The figure value is the median of that column across organoids
  (brain: regime 6.9 %, logistic 39.7 %, persistence 44.6 %). Spheroid and
  cross-sectional tables use the median over organoids of the feature-vector MAPE.
- `p_wilcoxon` columns are two-sided Wilcoxon signed-rank p-values of the regime
  model against the named comparator on the same organoids (`reference` column).
- Provenance. Each file is written by one of the scripts in `scripts/analysis/`
  (see its README for the script → figure → output map). `organotwin-reproduce`
  re-derives the headline numbers from the bundled data and checks them against
  the published values; its own output tables (under `results_paper/`) are
  organised by reproduction step rather than by figure.
- Patient-derived organoid cohort (fig. 5, K–O; table S8): no source-data tables are
  deposited. The data, including the per-figure source data, are available from the
  corresponding author on reasonable request (see `scripts/analysis/pdo_longitudinal.py`).
