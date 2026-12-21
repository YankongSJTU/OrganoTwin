# Bundled data (all CC-BY-4.0, cite the original papers)

| file | content | source |
|---|---|---|
| `spheroid3d_Features_um.csv` | 90 tumor spheroids x 20 morphological features (3 lines x +/- doxorubicin 0.6 uM x 24/48/96 h) | figshare collection 10.6084/m9.figshare.c.7357135 - Diosdi et al., *Sci Data* 2025, doi:10.1038/s41597-025-04832-0 |
| `brain_dataset_overview.csv` | 64 brain organoids, longitudinal day 2-30, 4 clones, 2 labs, 1407 mask metadata rows | Zenodo 10301912 (CC-BY-4.0) |
| `retina_subset_demo.csv` | 30 retinal organoids per morphogen dose (0/1/2/4 nM) x 12 aligned timepoints (demo subset) | Zenodo 18198347 - Afting et al., *PLoS Biol* 2026, doi:10.1371/journal.pbio.3003597 |
| `spheroid3d_long_format.csv` | the spheroid table above decoded into the standard long schema (`organoid_id, condition, treatment, time`, 10 features) - a ready-made input for `organotwin-report` that reproduces the fig. S6 report | derived from `spheroid3d_Features_um.csv` |

The retina subset is for quick tests only. For the paper-exact external
validation (n=699) download the full 400 MB CSV:
`python scripts/download_external_data.py --which retina`
