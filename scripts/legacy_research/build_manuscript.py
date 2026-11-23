"""Build paper/manuscript_JAR.docx — full English draft in generic Journal of Advanced
Research layout (title page, highlights, abstract, Introduction, Materials and Methods,
Results, Discussion, Conclusions, Declarations, References, figure captions, tables).

Numbers are taken verbatim from results/*.csv (all re-verified 2026-11-23).
Run:  cd src && python build_manuscript.py
"""
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parent.parent
doc = Document()

# ---- base styles ----
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(11)
for name, size, color in (("Heading 1", 14, "1F3B5C"), ("Heading 2", 12, "1F3B5C"),
                          ("Heading 3", 11, "1F3B5C")):
    h = doc.styles[name]
    h.font.name = "Times New Roman"
    h.font.size = Pt(size)
    h.font.color.rgb = RGBColor.from_string(color)
    h.font.bold = True


def para(text, style=None, align=None, italic=False, size=None, space_after=6):
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def rich(parts, align=None, space_after=6):
    """parts: list of (text, italic, bold)."""
    p = doc.add_paragraph()
    for t, i, b in parts:
        r = p.add_run(t)
        r.italic, r.font.bold = i, b
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def table(headers, rows, widths=None, caption=None):
    if caption:
        cp = para(caption, space_after=4)
        for r in cp.runs:
            r.font.size = Pt(10)
            r.bold = True
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    for j, h in enumerate(headers):
        c = t.rows[0].cells[j]
        c.text = h
        for r in c.paragraphs[0].runs:
            r.bold = True
            r.font.size = Pt(9.5)
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = t.rows[i].cells[j]
            c.text = str(v)
            for r in c.paragraphs[0].runs:
                r.font.size = Pt(9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


# ================= title page =================
para("An interpretable baseline ⊗ regime framework for predicting and generating "
     "organoid morphology under intervention", align=WD_ALIGN_PARAGRAPH.CENTER,
     size=16, space_after=10)
rich([("[Author One]", False, False), ("1", True, False), (", [Author Two]", False, False),
      ("2", True, False), (", [Corresponding Author Name]", False, False),
      ("1,2,*", True, False)], align=WD_ALIGN_PARAGRAPH.CENTER)
para("1 [Affiliation 1 — Department, Institution, City, Country]", align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
para("2 [Affiliation 2 — Department, Institution, City, Country]", align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
para("* Correspondence: [email]; ORCID: [0000-0000-0000-0000]", align=WD_ALIGN_PARAGRAPH.CENTER, size=10)

# ================= highlights =================
doc.add_heading("Highlights", level=2)
for h in [
    "Organoid state = system-specific baseline × transferable intervention regime",
    "Mature drug regime transfers to unseen cell lines (8.7% vs 23.7% MAPE)",
    "Dose axis parameterized: unseen-dose error halved by log-dose interpolation",
    "Virtual individuals pass KS, adversarial and dispersion fidelity checks",
    "Framework replicates unchanged on an independent n=699 retinal cohort",
]:
    para("• " + h, size=10.5)

# ================= abstract =================
doc.add_heading("Abstract", level=2)
para(
    "Organoid experiments are slow, variable, and dominated by endpoint readouts; the emerging "
    "vision of AI virtual organoids still lacks validated, interpretable instantiations. Here we "
    "present a deliberately simple framework that decomposes organoid state into a system-specific "
    "baseline and a transferable intervention regime: size features respond multiplicatively (log "
    "fold-changes), shape features additively, and the regime can be parameterized as a smooth "
    "function of dose. On public data from four systems — 3D tumor spheroids treated with "
    "doxorubicin (n=90), longitudinally tracked brain organoids (n=64), retinal organoids under "
    "four morphogen doses (n=699), and a 2D scratch-assay prototype — the framework (i) forecasts "
    "late organoid states from early observations at 6.9–7.6% median MAPE, outperforming kNN, "
    "random-forest, and pure-extrapolation baselines that fail at 40–50% because brain-organoid "
    "growth is biphasic; (ii) transfers the mature (96 h) drug regime to unseen cell lines "
    "(8.7% vs 23.7% for a drug-ignorant null), while early (24 h) regimes remain line-specific; "
    "(iii) parameterizes the dose axis, predicting unseen doses by log-dose interpolation "
    "(8.5% vs 17.4% MAPE) with identifiable late pharmacology (EC50≈0.8 nM, Emax≈26%); and (iv) "
    "generates virtual individuals whose distributions pass KS, adversarial (AUC≈0.5), and "
    "dispersion checks with calibrated 10–90% bands (74% coverage). The method, unchanged, "
    "replicates on the independent retinal cohort (regime 4.5% ≥ machine-learning baselines; "
    "interpolation error 2.1%). The framework instantiates, at the morphology level, the "
    "uncertainty-aware and prospectively testable virtual-organoid paradigm, and provides "
    "interpretable baselines against which richer models should be judged.")
para("Keywords: organoid; tumor spheroid; virtual organoid; drug response; growth dynamics; "
     "regime change; transfer; generative model; morphological features", italic=True)

doc.add_page_break()

# ================= 1. introduction =================
doc.add_heading("1. Introduction", level=1)
para(
    "Organoids and tumor spheroids reproduce key features of human tissue and have become central "
    "to disease modeling and drug testing (Dutta et al., 2017; Rossi et al., 2018). Their use, "
    "however, is constrained by slow iteration, well-to-well variability, and predominantly "
    "endpoint readouts (Bai et al., 2026a). A rapidly growing toolset now measures organoids at "
    "scale: learning-free brightfield morphometry (OrganoSeg; Borten et al., 2018) and its "
    "tracking successor (Wells et al., 2026), deep-learning segmentation and tracking (OrganoID; "
    "Badding et al., 2022), knowledge-driven transformer pipelines (TransOrga-plus; Qin et al., "
    "2025), and high-speed 3D analysis (Ong et al., 2025). Beyond measurement, deep models "
    "predict developmental outcome from time-lapse imaging (Afting et al., 2026), forecast latent "
    "feature dynamics for early chemosensitivity (Menard et al., 2026), and map molecular profiles "
    "to patient-specific therapy (ODFormer; Xu et al., 2025). Concept papers articulate the "
    "further vision of AI Virtual Organoids (AIVOs) — organoid-scale digital twins that predict "
    "development and perturbation responses with calibrated uncertainty (Bai et al., 2026a; "
    "Bai et al., 2026b; Bunne et al., 2024) — while explicitly noting that such predictions still "
    "require prospective validation and validated instantiations are missing.")
para(
    "Between these poles — measurement without dynamics on the one hand, and black-box or "
    "conceptual prediction on the other — a simple question remains unanswered: how much of "
    "organoid behavior under intervention can be explained, and predicted, by a deliberately "
    "interpretable decomposition? We hypothesize that the state of an organoid system separates "
    "into (i) a system-specific baseline — what the control morphology of this line or clone "
    "looks like at time t — and (ii) an intervention regime — the effect of a drug, a dose, or a "
    "matrix-embedding event, expressed in a work space where it can be learned from some systems "
    "and applied to others. If the hypothesis holds, regime shifts cannot be extrapolated from "
    "single-organoid trajectories (as growth-curve fitting implicitly assumes) but must be "
    "learned from population priors; conversely, once learned, the regime should transfer across "
    "systems at effect-mature timepoints.")
para(
    "Here we formalize this hypothesis as a unified framework, state = baseline ⊗ regime, and "
    "test its three consequences on public data from four systems. First, forecasting: on "
    "longitudinal brain organoids whose growth is biphasic (a fast phase, a plateau, and a "
    "second wave triggered by Matrigel embedding), the regime model should outperform black-box "
    "and extrapolation baselines. Second, transfer: the mature drug regime learned from two "
    "tumor-spheroid lines should predict a held-out line's treated morphology, and a "
    "dose-parameterized regime should predict unseen doses by interpolation. Third, generation: "
    "sampling from the framework should produce virtual individuals whose distributions are "
    "statistically indistinguishable from real ones, with calibrated uncertainty. Finally, the "
    "entire method — unchanged — should replicate on an independent external cohort. All analyses "
    "use exclusively public data; every number below is reproducible from the released scripts.")

# ================= 2. materials and methods =================
doc.add_heading("2. Materials and methods", level=1)
para("The study complies with relevant reporting guidelines; all datasets are public and were "
     "used under their stated licenses (CC-BY-4.0 unless noted). No new animal or human "
     "experiments were performed.", italic=True, size=10)

doc.add_heading("2.1 Datasets", level=2)
para("Four public datasets spanning two modalities (2D projected area, 3D morphometrics) and "
     "three intervention types (cytotoxic drug, morphogen dose, matrix embedding) were used "
     "(Fig. 1B).")
rich([("Tumor spheroids (n=90). ", True, True),
      ("Morphological features of 90 spheroids — breast (T-47D, prefix A), melanoma (A375, B), "
       "and osteosarcoma (MG-63, C) lines, each in ±doxorubicin 0.6 µM at 24/48/96 h with five "
       "replicates — were obtained from the figshare collection 10.6084/m9.figshare.c.7357135 "
       "accompanying Diósdi et al. (2025). Twenty features per spheroid (µm units) were provided "
       "by the authors; the A/B/C prefix-to-line mapping was cross-verified against the "
       "per-cell-line image sets of the same collection, and recomputed projection areas from the "
       "released maximum-intensity-projection masks matched the published features exactly "
       "(Pearson r = 1.0000, n=90; pixel scale 0.17486631 µm/px). The design is cross-sectional "
       "(each spheroid imaged once); trajectories therefore refer to population means.", False, False)])
rich([("Brain organoids (n=64). ", True, True),
      ("Zenodo record 10301912 provides longitudinal brightfield tracking of 64 organoids over "
       "30 days (days 2–30, ten observations), four clones (wt2D, TH2-7, A1A-1, B2A-2), two "
       "imaging laboratories, and a Matrigel embedding event at ~day 12. The metadata table "
       "(1,407 rows) supplies daily projected area (µm²) per organoid, with 1,407 binary masks "
       "for extension.", False, False)])
rich([("Retinal organoids (n=699). ", True, True),
      ("The figure-source data of a published retinal-organoid deep-learning pipeline (Afting et "
       "al., 2026; Zenodo 18198347) provide 988 organoids tracked over up to 144 timepoints under "
       "four morphogen doses (0/1/2/4 nM) with 200 features. We retained organoids with ≥120 "
       "observations reaching ≥loop 132 (n=699; per-dose counts 309/136/115/139) and aligned "
       "areas onto a common grid (loops 12–144, step 12) by linear interpolation. This cohort "
       "serves as an independent external validation set: a different laboratory, organ, and "
       "modality from the development data.", False, False)])
rich([("Scratch-assay prototype (2D). ", True, True),
      ("A 2D wound-healing dataset (figshare 32347062; HUVEC, six secretome doses, 25 timepoints, "
       "450 images) was used only to validate the segmentation→measurement→forecast pipeline; a "
       "0.75 mg/ml well with a focus-drift artifact was excluded.", False, False)])

doc.add_heading("2.2 The baseline ⊗ regime framework", level=2)
para(
    "Feature vectors x are split into size features S = {Volume, Area, EquivalentDiameter, "
    "Perimeter} and shape features F = {Sphericity, Compactness, Solidity, Circularity, Convexity, "
    "FeretAspectRatio} (feature selection justified in §3.1). For a system ℓ (cell line or clone), "
    "intervention d (drug, dose, embedding), and time t, the predicted state is")
para("x̂(ℓ, d, t) = B(ℓ, t) ⊗ R(d, t),", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
para(
    "where B(ℓ, t) is the control-condition feature mean of system ℓ, and the regime R(d, t) is "
    "the intervention effect estimated from other systems: for size features, a multiplicative "
    "log fold-change in the log work space; for shape features, an additive shift. The ⊗ operator "
    "thus denotes an element-wise composition (multiply size, shift shape). On the dose axis the "
    "regime is parameterized as a smooth function of dose (§2.5). The decomposition is "
    "deliberately linear and interpretable: every prediction can be inspected as a baseline plus "
    "a named effect.")

doc.add_heading("2.3 Transfer protocols", level=2)
rich([("Leave-one-cell-line-out (LOCO). ", True, True),
      ("To test cross-system transfer, the treated morphology of a held-out line ℓ* is predicted "
       "using only ℓ*'s control baseline and the regime R learned from the remaining two lines "
       "(regime at time t uses treated-minus-control means at t, per time point, or pooled over "
       "time). The null comparator ignores the drug and predicts ℓ*'s own control vector.", False, False)])
rich([("Leave-one-dose-out (LODOSE). ", True, True),
      ("To test dose interpolation, dose d* ∈ {1, 2, 4} nM is held out; the regime is fit on the "
       "remaining nonzero doses and evaluated on d*'s individuals. Predictions use the anchor "
       "area (loop 72) scaled by exp(E(d*, t) − E(d*, 72)).", False, False)])

doc.add_heading("2.4 Forecasting baselines and metrics", level=2)
para(
    "Early→late forecasting anchors at the last early observation and predicts all late "
    "timepoints (brain: anchor day 12, target days 16–30; retina: anchor loop 72, target loops "
    "84–144). Comparators: persistence (no further growth), a single logistic curve fit to early "
    "data and extrapolated (with a horizon scan over fitting cutoffs), per-organoid Gaussian "
    "process extrapolation, kNN over early trajectories, and random forest (early features → "
    "late areas, 5-fold cross-validated). The regime model uses same-group population fold "
    "templates (clone or dose) with leave-one-out. Error is reported as median absolute "
    "percentage error (MAPE) across individuals.")

doc.add_heading("2.5 Dose-axis parameterization", level=2)
para(
    "At each timepoint the population effect E(d, t) = mean log-area(d, t) − mean log-area(0, t) "
    "is fit with an inhibitory Hill function E(d) = −Emax(t)·d^n/(EC50(t)^n + d^n), E(0) = 0 by "
    "construction, with Emax ≤ 3, EC50 ≤ 50 nM, n ≤ 4 (n free with three nonzero doses, fixed to "
    "1 with two). Uncertainty is quantified by 200 within-dose bootstrap resamples. Fits are "
    "displayed only where the effect is established (suppression at 2 nM > 5%), as earlier "
    "timepoints yield boundary artifacts. For prediction, a saturating log-dose interpolation "
    "between bracketing training doses (flat beyond the largest training dose) is used, because "
    "three nonzero doses do not identify the full Hill form (§3.7).")

doc.add_heading("2.6 Generative models", level=2)
para(
    "Three nested generators produce virtual individuals. (i) A hierarchical model "
    "log size_o(t) = μ_clone(t) + b_o + e_o(t) with per-clone between/within standard deviations. "
    "(ii) An upgraded model sampling whole trajectories from the full day×day residual covariance "
    "of each clone, stabilized by Ledoit–Wolf shrinkage (Ledoit and Wolf, 2004). (iii) A unified "
    "generate-and-intervene model combining (ii) with the regime as a mean shift in the work "
    "space, yielding a predictive distribution for any (line, treatment, time), including unseen "
    "lines. A continuous variant represents each log-trajectory in a piecewise-linear spline basis "
    "Φ(t) = [1, t, relu(t−5), relu(t−12), relu(t−19)], where the relu(t−12) slope is the embedding "
    "regime and can be zeroed to produce a no-embedding counterfactual. Generator fidelity is "
    "assessed by two-sample Kolmogorov–Smirnov tests against real endpoint distributions, "
    "adversarial (linear real-vs-synthetic) AUC, dispersion ratios, and the empirical coverage of "
    "10–90% predictive bands.")

doc.add_heading("2.7 Statistics", level=2)
para(
    "Group comparisons use two-sided Mann–Whitney U tests with Benjamini–Hochberg false-discovery-"
    "rate control (Benjamini and Hochberg, 1995) and Cliff's δ as the nonparametric effect size "
    "(Cliff, 1993). Feature-based classification uses leave-one-out logistic regression on "
    "standardized features. All analyses run in Python (numpy, pandas, scipy, scikit-learn); "
    "scripts and per-figure CSVs are released (Code availability).")

# ================= 3. results =================
doc.add_heading("3. Results", level=1)

doc.add_heading("3.1 Doxorubicin shrinks spheroid size but preserves shape", level=2)
para(
    "Across all 90 spheroids, doxorubicin reduced every size feature markedly — volume −38.4%, "
    "projection area −26.9%, equivalent diameter −14.5%, perimeter −13.7% (all FDR < 0.002, "
    "Cliff's δ −0.43 to −0.68) — while none of the six shape features changed significantly "
    "(all FDR > 0.15; Table 1). A leave-one-out logistic classifier on the ten standardized "
    "features separated treated from control at 77% accuracy, with treated spheroids displaced "
    "along a single size axis in PCA. Mask montages corroborate the statistics: treated spheroids "
    "are smaller but retain their lobed appearance (Fig. 2). Size, not shape, is therefore the "
    "biomarker of this drug effect — and the empirical basis for treating size and shape "
    "differently in the regime operator (§2.2).")
table(
    ["Feature", "Control mean", "Drug mean", "Δ%", "Cliff's δ", "FDR"],
    [["Volume (µm³)", "2.22×10⁶", "1.37×10⁶", "−38.4", "−0.68", "9.4×10⁻⁷"],
     ["Area (µm²)", "24070", "17604", "−26.9", "−0.64", "2.3×10⁻⁶"],
     ["EquivalentDiameter (µm)", "173.6", "148.5", "−14.5", "−0.64", "2.3×10⁻⁶"],
     ["Perimeter (µm)", "756.9", "653.2", "−13.7", "−0.43", "1.9×10⁻³"],
     ["Sphericity", "0.729", "0.726", "−0.5", "−0.01", "0.96"],
     ["Circularity", "0.790", "0.767", "−2.9", "−0.22", "0.16"],
     ["Solidity", "0.870", "0.852", "−2.1", "−0.22", "0.16"],
     ["Compactness", "0.536", "0.532", "−0.8", "−0.01", "0.96"],
     ["Convexity", "0.820", "0.828", "+0.9", "+0.13", "0.43"],
     ["FeretAspectRatio", "0.750", "0.734", "−2.1", "−0.10", "0.48"]],
    caption="Table 1. Morphological drug effects (n=90; Mann–Whitney U, BH-FDR, Cliff's δ). "
            "Size features (top) all significant; shape features (bottom) none.")

doc.add_heading("3.2 Three pharmacodynamic patterns across lines", level=2)
para(
    "Stratifying volume by line and time reveals three distinct kinetics (Fig. 2b): A375 responds "
    "rapidly (−56.8% at 24 h, FDR < 0.05), MG-63 cumulatively (−24.8% → −51.6%, significant at "
    "96 h), and T-47D delayed (−16.6%, +5.6%, then −53.3% at 96 h with FDR < 0.05 and δ = −1.0 "
    "complete separation). Time-averaged sensitivity ranks A375 (51.7%) > MG-63 (36.8%) > T-47D "
    "(25.2%). The same drug and dose thus produces line-specific dynamics — the empirical "
    "motivation for modeling interventions as time-resolved regimes rather than single endpoints, "
    "and the reason early-timepoint transfer later fails (§3.4).")

doc.add_heading("3.3 Biphasic growth makes extrapolation impossible; group priors succeed", level=2)
para(
    "Brain-organoid growth is biphasic: a fast phase to ~1 mm² by day 5, a plateau (days 5–12), "
    "and a second wave to 2–4 mm² after Matrigel embedding at ~day 12, with strongly "
    "clone-specific amplitude (day-30 means 1.78–4.19 mm²; Fig. 3a). Scanning the logistic "
    "fitting cutoff from day 8 to day 19 leaves the late-trajectory error essentially unchanged "
    "(median MAPE 29.8% → 38.5%; endpoint error ~60%), improving only when the cutoff passes the "
    "event (day 22: 22.6%) — acquiring more pre-event data does not help. The regime model "
    "(day-12 anchor scaled by the same-clone relative-growth template, leave-one-out) achieves "
    "7.6% median MAPE, beating logistic (36.0%) and persistence (41.4%) on 95% of organoids "
    "(Fig. 3b, S3). Against stronger baselines the regime model remains best: clone-regime 6.9% "
    "versus kNN 8.3%, random forest 9.7%, and 39.7–50.5% for logistic, persistence, and per-"
    "organoid Gaussian processes (Fig. 4, Table 2). Ablating clone information (regime-global, "
    "24.8%) halves the advantage, showing the second wave's amplitude is a clone property that "
    "must be carried by the group prior. Extrapolation cannot cross a regime change; group "
    "priors can.")
table(
    ["Model", "Median MAPE (%)", "Type"],
    [["regime(clone)", "6.9", "interpretable (ours)"],
     ["kNN-traj", "8.3", "machine learning"],
     ["RandomForest", "9.7", "machine learning"],
     ["regime(global) — clone ablated", "24.8", "ablation"],
     ["logistic (early fit, extrapolated)", "39.7", "extrapolation"],
     ["persistence", "44.6", "naive"],
     ["Gaussian process (per organoid)", "50.5", "extrapolation"]],
    caption="Table 2. Early→late forecasting on brain organoids (leave-one-organoid-out, n=64).")

doc.add_heading("3.4 The mature drug regime transfers to unseen cell lines", level=2)
para(
    "Under LOCO, predicting a held-out line's treated morphology from its own control baseline "
    "plus the regime learned from the other two lines reduces the median 10-feature error from "
    "23.7% (drug-ignorant null) to 8.7% at 96 h, with all three held-out lines improving "
    "(Table 3; Fig. 5). At 48 h the gain is partial (16.7% vs 18.9%), and at 24 h the regime "
    "does not help (16.8% vs 15.0%) — consistent with §3.2, where early kinetics are line-"
    "specific. The generative variant of the same test, which predicts a distribution rather "
    "than a point, reaches 9.3% MAPE at 96 h with 74% coverage of the 10–90% band (ideal 80%; "
    "§3.5). We therefore bound the claim honestly: the drug regime is transferable once the "
    "effect is mature, not before.")
table(
    ["Held-out line", "24 h null / regime", "48 h null / regime", "96 h null / regime"],
    [["T-47D", "11.2 / 19.8", "5.8 / 16.7", "23.7 / 8.7"],
     ["A375", "27.1 / 16.8", "28.7 / 22.4", "15.5 / 5.4"],
     ["MG-63", "15.0 / 13.7", "18.9 / 6.9", "24.5 / 10.0"],
     ["Median", "15.0 / 16.8", "18.9 / 16.7", "23.7 / 8.7"]],
    caption="Table 3. LOCO transfer, time-resolved regime vs drug-ignorant null (median "
            "10-feature MAPE, %). Regime = treated-minus-control learned from the other two lines.")

doc.add_heading("3.5 Virtual individuals: distributional fidelity and calibrated uncertainty", level=2)
para(
    "The hierarchical generator reproduces clone means but underestimates dispersion by 28%; "
    "sampling whole trajectories from the Ledoit–Wolf-shrunk residual covariance removes the gap "
    "— day-30 standard deviations match real values in all four clones (e.g., B2A-2 0.688 vs "
    "0.671 mm²; KS p > 0.39 for all clones), day-by-day dispersion reproduces the divergence of "
    "individuals during growth, and a linear discriminator cannot separate real from synthetic "
    "trajectories (AUC ≈ 0.5; Fig. 6a). The unified generate-and-intervene model extends this to "
    "unseen treated states: for held-out lines at 96 h the 10–90% band covers 74% of real "
    "individuals at 9.3% MAPE (T-47D 84%, A375 74%, MG-63 50%; Fig. 6b). The continuous spline "
    "variant (R² = 0.985, interior leave-one-day interpolation 7.9%) additionally exposes the "
    "embedding regime as a switchable coefficient, and zeroing it yields the no-embedding "
    "counterfactual (Fig. S4b); its endpoint distributions are marginal (KS p = 0.011–0.087), a "
    "known spline-extrapolation cost that the discrete generator avoids — the two are "
    "complementary (queryable dynamics vs endpoint fidelity).")

doc.add_heading("3.6 External validation on independent retinal organoids", level=2)
para(
    "The framework, with no modification, was applied to the retinal cohort (n=699, four doses, "
    "144 timepoints; Fig. 7). Morphogen suppresses growth dose-dependently (0 nM largest, 4 nM "
    "smallest). On the early→late task, regime(dose) attains 4.5% median MAPE, matching or "
    "beating kNN (4.8%) and random forest (5.0%), and clearly beating the dose-ignorant ablation "
    "(8.8%), persistence (9.5%), and logistic (11.3%) (Table 4) — the brain-cohort conclusion "
    "pattern replicates on an independent dataset. Because retinal growth is smooth (no "
    "embedding-like event), naive baselines do not collapse here as they do on brain data; the "
    "regime advantage is calibration to group identity rather than rescue from extrapolation "
    "failure. The continuous model reaches R² = 0.926 with 2.1% interior interpolation error; "
    "endpoint KS is marginal for two of four doses, mirroring the spline limitation above.")
table(
    ["Model", "Brain: median MAPE (%)", "Retina (external): median MAPE (%)"],
    [["regime(group)", "6.9 (clone)", "4.5 (dose)"],
     ["kNN", "8.3", "4.8"],
     ["RandomForest", "9.7", "5.0"],
     ["regime(global) ablation", "24.8", "8.8"],
     ["logistic", "39.7", "11.3"],
     ["persistence", "44.6", "9.5"],
     ["Gaussian process", "50.5", "—"]],
    caption="Table 4. The same conclusion pattern replicates on the independent external cohort "
            "(n=699) with the method unchanged.")

doc.add_heading("3.7 The dose axis is learnable by interpolation", level=2)
para(
    "Parameterizing the regime as a function of dose (§2.5) yields identifiable pharmacology "
    "where the effect is established: from loop 72 onward, EC50 stabilizes near 0.8 nM and Emax "
    "near 26% (bootstrap CIs ±2–3%), with the Hill slope pinned at its bound — three nonzero "
    "doses do not identify n (Fig. 8a–c). Prediction of an unseen dose therefore uses "
    "log-dose interpolation: it halves the error of ignoring the dose (mean 8.5% vs 17.4% MAPE) "
    "and beats the nearest-dose template where interpolation matters (held-out 1 nM: 6.6% vs "
    "11.5%); beyond the observed range (held-out 4 nM) it degenerates to the saturating template "
    "by design (Table 5; Fig. 8d). Dose interpolation of the regime is thus a practical route to "
    "predicting untested doses — with an honest boundary at extrapolation.")
table(
    ["Held-out dose", "Hill (unseen dose)", "log-dose interp (saturating)",
     "nearest-dose template", "ignore dose (null)"],
    [["1 nM (n=136)", "11.7", "6.6", "11.5", "16.1"],
     ["2 nM (n=115)", "10.6", "10.5", "10.5", "19.5"],
     ["4 nM (n=139)", "13.9", "8.4", "8.4", "16.5"],
     ["Mean", "12.0", "8.5", "10.1", "17.4"]],
    caption="Table 5. Leave-one-dose-out late-trajectory MAPE (%, median of individuals).")

# ================= 4. discussion =================
doc.add_heading("4. Discussion", level=1)
doc.add_heading("4.1 Principal findings", level=2)
para(
    "Three findings organize this work. First, a robust empirical regularity — cytotoxic drug "
    "effects on spheroid morphology concentrate in size and spare shape — licenses an asymmetric "
    "regime operator (multiplicative for size, additive for shape) that is both interpretable "
    "and transferable. Second, biphasic growth with an intervention-triggered second wave makes "
    "single-organoid extrapolation fail categorically (errors of 40–50% regardless of fitting "
    "window), while a group prior carrying clone or dose identity reaches 6.9–7.6% — evidence "
    "that the inductive bias regime shifts require is population structure, not model capacity: "
    "black-box regressors, which lack this prior, land in between. Third, the mature intervention "
    "regime is a portable object: it transfers across cell lines (96 h LOCO), and, parameterized "
    "in log-dose, interpolates across doses — while remaining line-specific early (24 h) and "
    "unextrapolatable beyond the observed dose range. Each boundary was measured, not assumed.")

doc.add_heading("4.2 Positioning among virtual-organoid efforts", level=2)
para(
    "The AIVOs agenda calls for organoid-scale digital twins with uncertainty-aware, "
    "prospectively testable predictions (Bai et al., 2026a, 2026b; Bunne et al., 2024). Existing "
    "concrete instantiations are either molecular and endpoint-focused (ODFormer maps "
    "transcriptomics, mutations, and drug structure to therapy response; Xu et al., 2025) or "
    "latent and forward-looking (the organoid world model forecasts DINOv2 features of the same "
    "culture on private data; Menard et al., 2026); segmentation pipelines provide measurement "
    "only (Borten et al., 2018; Badding et al., 2022; Wells et al., 2026; Qin et al., 2025; Ong "
    "et al., 2025). Our framework is complementary and deliberately minimal: it operates on "
    "interpretable morphological features downstream of any segmentation tool, makes the "
    "intervention an explicit, inspectable object, tests its transfer directly (held-out lines "
    "and doses), generates virtual individuals with falsifiable fidelity checks, and — uniquely "
    "in this space — replicates unchanged on a fully public external cohort. We view it as the "
    "baseline against which richer (multimodal, latent, generative) virtual organoids should be "
    "judged: if a black-box model cannot beat an interpretable baseline⊗regime decomposition, "
    "its complexity is not yet earning its keep.")

doc.add_heading("4.3 Limitations", level=2)
para(
    "The spheroid cohort is cross-sectional with three lines, one dose, and five replicates per "
    "condition; cross-line transfer rests on a small foundation, mitigated by the independent "
    "external replication rather than by within-cohort scale. Brain-organoid size is a 2D "
    "projected area, not a volume, and its only intervention (embedding) lacks a control arm. "
    "Early (24 h) regimes are not transferable, the Hill slope is not identified with three "
    "doses, unseen doses beyond the observed range cannot be extrapolated, and the continuous "
    "generator's endpoint distributions are marginal. All validations are retrospective on "
    "public data; prospective, interventional testing — the explicit requirement of the AIVO "
    "agenda — remains future work. Finally, the framework captures imaging-derived morphology "
    "only; molecular state, cell-type composition, and pixel-level image generation are outside "
    "its scope.")

doc.add_heading("4.4 Outlook", level=2)
para(
    "The regime object invites three extensions that the same public data cannot yet support "
    "but the framework anticipates: covariate-aware baselines (well position, passage, batch), "
    "multi-dose identification of the full Hill form with richer dose grids, and online updating "
    "of regimes as new systems arrive — the closed-loop AIVO-Lab paradigm (Bai et al., 2026b) in "
    "miniature. Because every component is inspectable, failures localize to a named term "
    "(baseline, regime, or operator), which is precisely what prospective validation of a "
    "virtual organoid will need.")

# ================= 5. conclusions =================
doc.add_heading("5. Conclusions", level=1)
para(
    "A deliberately simple, interpretable decomposition — organoid state = system baseline ⊗ "
    "transferable intervention regime — explains and predicts public organoid data across four "
    "systems: it forecasts biphasic growth where extrapolation fails (6.9% vs 39.7% MAPE), "
    "transfers mature drug regimes to unseen cell lines (8.7% vs 23.7%), interpolates unseen "
    "doses (8.5% vs 17.4%), generates virtual individuals passing distributional fidelity checks "
    "with calibrated uncertainty, and replicates unchanged on an independent external cohort "
    "(4.5% ≥ machine-learning baselines). The framework provides the missing interpretable "
    "baseline for the virtual-organoid field and a concrete, testable instantiation of the AIVO "
    "vision at the morphology level.")

# ================= declarations =================
doc.add_heading("CRediT authorship contribution statement", level=1)
para("[Author One]: Conceptualization, Methodology, Software, Investigation, Writing — original "
     "draft. [Author Two]: Data curation, Validation, Visualization. [Corresponding Author]: "
     "Supervision, Funding acquisition, Writing — review & editing.")
doc.add_heading("Declaration of competing interests", level=1)
para("The authors declare no competing interests.")
doc.add_heading("Funding", level=1)
para("[Funding source / grant number / 'This research did not receive any specific grant…'].")
doc.add_heading("Data availability", level=1)
para("All data are public: spheroid morphometrics — figshare collection 10.6084/m9.figshare.c."
     "7357135 (Diósdi et al., 2025); brain organoids — Zenodo record 10301912; retinal organoid "
     "figure-source data — Zenodo record 18198347 (Afting et al., 2026); scratch assay — figshare "
     "record 32347062.")
doc.add_heading("Code availability", level=1)
para("All analysis scripts (Python), per-figure CSV outputs, and the figure-plate PowerPoint are "
     "provided in the repository accompanying this article; every reported number is regenerated "
     "by the scripts from the public data.")
doc.add_heading("Acknowledgements", level=1)
para("We thank the original data producers (Diósdi et al.; the Wittbrodt/Exner laboratory; the "
     "Zenodo brain-organoid dataset authors) for publishing figure-source data that made "
     "independent re-analysis possible.")

# ================= references =================
doc.add_heading("References", level=1)
REFS = [
    "Afting, C., Norin, B., Schlagheck, C., Sánchez Salvador, E., Herrera-Astorga, L., Agarwal, "
    "R., Suzuki, R., Hackert, N., Lorenz, H.-M., Zilova, L., Wittbrodt, J., Exner, T., 2026. A "
    "deep learning-based computational pipeline predicts developmental outcome in retinal "
    "organoids. PLoS Biol. 24(1), e3003597. https://doi.org/10.1371/journal.pbio.3003597",
    "Badding, M.A., et al., 2022. OrganoID: a versatile deep learning platform for organoid "
    "image analysis. PLoS One [volume/pages to verify].",
    "Bai, L., Su, J., 2026. Artificial Intelligence Virtual Organoids (AIVOs). Bioact. Mater. 59, "
    "45–68. https://doi.org/10.1016/j.bioactmat.2025.12.030",
    "Bai, L., Wang, J., Su, J., 2026. Artificial Intelligence Virtual Organoid Laboratories "
    "(AIVO-Labs). Organoid Res. 2(3), 025520040. https://doi.org/10.36922/OR025520040",
    "Benjamini, Y., Hochberg, Y., 1995. Controlling the false discovery rate: a practical and "
    "powerful approach to multiple testing. J. R. Stat. Soc. B 57(1), 289–300.",
    "Borten, M.A., et al., 2018. Automated brightfield morphometry of 3D organoid populations by "
    "OrganoSeg. Sci. Rep. 8, 5319. https://doi.org/10.1038/s41598-018-23669-2",
    "Bunne, C., Roohani, Y., Rosen, Y., et al., 2024. How to build the virtual cell with "
    "artificial intelligence: priorities and opportunities. Cell 187(25), 7045–7063.",
    "Cliff, N., 1993. Dominance statistics: ordinal analyses to answer ordinal questions. "
    "Psychol. Bull. 114(3), 494–509.",
    "Diósdi, A., et al. (Piccinini, F., senior), 2025. [Dataset paper: morphological features of "
    "drug-treated 3D tumor spheroids]. Sci. Data. https://doi.org/10.1038/s41597-025-04832-0 "
    "[full author list to verify]",
    "Dutta, D., Heo, I., Clevers, H., 2017. Disease modeling in stem cell-derived 3D organoid "
    "systems. Trends Mol. Med. 23(5), 393–410.",
    "Ghaffarizadeh, A., Heiland, R., Friedman, S.H., Mumenthaler, S.M., Macklin, P., 2018. "
    "PhysiCell: an open-source physics-based cell simulator for 3-D multicellular systems. PLoS "
    "Comput. Biol. 14(2), e1005991.",
    "He, S., Zhu, Y., Tavakol, D.N., et al., 2026. Squidiff: predicting cellular development and "
    "responses to perturbations using a diffusion model. Nat. Methods 23(1), 65–77.",
    "Ledoit, O., Wolf, M., 2004. Honey, I shrunk the sample covariance matrix: problems in mean-"
    "variance portfolio optimization. J. Portf. Manag. 30(4), 110–119.",
    "Menard, T., Gontran, E., Mathieu, J.R.R., Cartry, J., Cournède, P.-H., Jaulin, F., "
    "Christodoulidis, S., Le Chevalier, V., Vakalopoulou, M., 2026. An organoid world model: "
    "forecasting self-supervised feature dynamics for early chemosensitivity prediction. In: "
    "MICCAI 2026 Workshops (LNCS 17262).",
    "Ong, H.T., Karatas, E., Poquillon, T., et al., 2025. Digitalized organoids: integrated "
    "pipeline for high-speed 3D analysis of organoid structures using multilevel segmentation "
    "and cellular topology. Nat. Methods 22(6), 1343–1354.",
    "Qin, Y., et al., 2025. A knowledge-driven deep learning framework for organoid morphology "
    "analysis (TransOrga+) [journal/volume to verify].",
    "Rossi, G., Manfrin, A., Lutolf, M.P., 2018. Progress and potential in organoid research. Nat. "
    "Rev. Genet. 19(11), 671–687.",
    "Verduin, M., Hoeben, A., De Ruysscher, D., Vooijs, M., 2021. Patient-derived cancer "
    "organoids as predictors of treatment response. Front. Oncol. 11, 641980.",
    "Wells, C.J., et al., 2026. Fast, flexible, learning-free organoid quantification and "
    "tracking (OrganoSeg2). bioRxiv 2025.08.13.669694; Sci. Rep. [in press].",
    "Xu, J., Yang, X., Li, Y., et al., 2025. ODFormer: a virtual organoid for predicting "
    "personalized therapeutic responses in pancreatic cancer. bioRxiv 2025.07.08.663664.",
    "Datasets: figshare collection c.7357135 (spheroid morphometrics); figshare record 32347062 "
    "(scratch assay); Zenodo records 10301912 (brain organoids) and 18198347 (retinal organoid "
    "source data), all CC-BY-4.0 or as stated.",
]
for i, r in enumerate(REFS, 1):
    para(f"[{i}] {r}", size=10, space_after=4)

# ================= figure captions =================
doc.add_heading("Figure captions", level=1)
CAPS = [
    ("Figure 1", "Framework overview. (A) State decomposition: a system-specific baseline B(line, t) "
     "and an intervention regime R(intervention, t) (multiplicative log-fold-change for size "
     "features, additive for shape; parameterized by dose on the dose axis) combine into the "
     "predicted state. (B) Tested capabilities — cross-system prediction, generative sampling, "
     "external re-validation — and stated boundaries. [plate: paper/figures_JAR.pptx slide 2]"),
    ("Figure 2", "Doxorubicin shrinks spheroid size but preserves shape (n=90). (a) Population "
     "trajectories of ten morphological features under control and drug. (b) Time-resolved volume "
     "sensitivity per cell line: rapid (A375), cumulative (MG-63), delayed (T-47D) pharmacodynamics."),
    ("Figure 3", "Biphasic brain-organoid growth (n=64). (a) Individual trajectories and the "
     "embedding-triggered second wave. (b) Logistic extrapolation fails at every pre-event cutoff; "
     "the regime model succeeds."),
    ("Figure 4", "Early→late forecasting versus baselines (leave-one-organoid-out): regime(clone) "
     "6.9% median MAPE ≥ kNN/RF; pure extrapolators fail at 40–50%; clone ablation doubles error."),
    ("Figure 5", "Leave-one-cell-line-out transfer of the doxorubicin regime. (a) Regime vs "
     "drug-ignorant null per line and time. (b) Held-out prediction card (A375, 96 h)."),
    ("Figure 6", "Generative layer. (a) Residual-covariance generator reproduces per-clone "
     "dispersion and passes KS/adversarial checks. (b) Unified model generates unseen treated "
     "states with calibrated 10–90% bands (74% coverage)."),
    ("Figure 7", "External validation on retinal organoids (n=699, method unchanged): dose-dependent "
     "growth suppression; regime(dose) 4.5% ≥ ML baselines; continuous model R²=0.926, interpolation "
     "2.1%."),
    ("Figure 8", "Dose-axis regime. (a) Hill fits at effect-established timepoints. (b,c) EC50(t) "
     "and Emax(t) with bootstrap CIs. (d) Leave-one-dose-out: log-dose interpolation predicts "
     "unseen doses (8.5% vs 17.4% mean MAPE)."),
]
for tag, txt in CAPS:
    p = rich([(tag + ". ", False, True), (txt, False, False)])
    for r in p.runs:
        r.font.size = Pt(10)

out = ROOT / "paper" / "manuscript_JAR.docx"
doc.save(out)
print("saved", out)
