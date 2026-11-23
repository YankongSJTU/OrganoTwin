"""Build paper/figures_JAR.pptx — editable high-res figure plates (one slide per figure).

Sources are the 600-dpi PNGs in results/; captions are editable text boxes; slide notes
carry the source-file mapping for revision. Also mirrors PNGs to paper/figures_png/ and
lossless TIFFs to paper/figures_tiff/ for journal upload.

Run:  cd src && python build_pptx.py
"""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PAPER = ROOT / "paper"
PNG_DIR = PAPER / "figures_png"
TIFF_DIR = PAPER / "figures_tiff"
for d in (PAPER, PNG_DIR, TIFF_DIR):
    d.mkdir(exist_ok=True)

SW, SH = Inches(13.333), Inches(7.5)
prs = Presentation()
prs.slide_width, prs.slide_height = SW, SH
BLANK = prs.slide_layouts[6]


def copy_sources(names):
    """Mirror each source PNG to paper/figures_png and a lossless LZW TIFF."""
    for n in names:
        src = RES / n
        img = Image.open(src)
        img.save(PNG_DIR / n)
        img.convert("RGB").save(TIFF_DIR / (Path(n).stem + ".tiff"), compression="tiff_lzw")


def add_slide(title, caption, panels, note=""):
    """panels: list of image filenames laid out side-by-side; scaled to fit content area."""
    slide = prs.slides.add_slide(BLANK)
    # title bar
    tb = slide.shapes.add_textbox(Inches(0.35), Inches(0.12), Inches(12.6), Inches(0.5))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run(); r.text = title
    r.font.size = Pt(20); r.font.bold = True; r.font.color.rgb = RGBColor(0x1f, 0x3b, 0x5c)

    # panel area
    top, cap_h = Inches(0.75), Inches(1.15)
    avail_h = SH - top - cap_h - Inches(0.15)
    n = len(panels)
    gap = Inches(0.25) if n > 1 else Inches(0)
    avail_w = SW - Inches(0.7) - gap * (n - 1)

    ars = []
    for name in panels:
        with Image.open(RES / name) as im:
            ars.append(im.width / im.height)
    # scale: fit both width (split across panels) and height
    w_each = avail_w / n
    h_each = min(avail_h, min(w_each / a for a in ars))
    scale = min(avail_h / h_each if h_each else 1, 1e9)
    # recompute each panel size keeping aspect, capped by avail_h
    sizes = []
    for a in ars:
        w = h_each * a
        if w > w_each:
            w = w_each
        h = w / a
        if h > avail_h:
            h = avail_h
            w = h * a
        sizes.append((w, h))
    total_w = sum(w for w, _ in sizes) + gap * (n - 1)
    x0 = (SW - total_w) / 2

    for k, (name, (w, h)) in enumerate(zip(panels, sizes)):
        y = top + (avail_h - h) / 2
        slide.shapes.add_picture(str(RES / name), x0, y, width=w, height=h)
        if n > 1:
            lb = slide.shapes.add_textbox(x0 + Inches(0.02), y - Inches(0.02), Inches(0.5), Inches(0.35))
            lr = lb.text_frame.paragraphs[0].add_run()
            lr.text = "(%s)" % "ab"[k]
            lr.font.size = Pt(18); lr.font.bold = True; lr.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
        x0 += w + gap

    # caption (editable)
    cb = slide.shapes.add_textbox(Inches(0.45), SH - cap_h - Inches(0.05), Inches(12.45), cap_h)
    tf = cb.text_frame; tf.word_wrap = True
    pr = tf.paragraphs[0]; rr = pr.add_run(); rr.text = caption
    rr.font.size = Pt(11); rr.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
    slide.notes_slide.notes_text_frame.text = note or "source: results/" + ", ".join(panels)


FIGS = [
    ("Figure 1 — The baseline ⊗ regime virtual-organoid framework",
     "Figure 1 | Framework overview. (A) The state of an organoid system is decomposed into a "
     "system-specific baseline B(line, t) (control morphology) and an intervention regime R "
     "(multiplicative log-fold-change for size features, additive shift for shape features, "
     "parameterized as a function of dose on the dose axis). The regime is learned from donor "
     "systems and applied to a held-out system's baseline. (B) The framework is tested on three "
     "capabilities — cross-system prediction, generative sampling of virtual individuals, and "
     "re-validation on independent external data — with honest boundaries stated.",
     ["fig1_framework_schematic.png"],
     "Fig1 = src/make_paper_fig1.py；示意图，无数据。"),

    ("Figure 2 — Doxorubicin shrinks spheroid size but preserves shape",
     "Figure 2 | Drug effect on 3D spheroid morphology (n=90 spheroids, 3 cell lines × ±doxorubicin "
     "0.6 µM × 24/48/96 h). (a) Population trajectories of the ten morphological features under "
     "control (blue) and drug (red); size features fall, shape features are stable. (b) Time-resolved "
     "volume sensitivity per cell line reveals three pharmacodynamic patterns: rapid (A375), "
     "cumulative (MG-63), delayed (T-47D). Statistics: Mann–Whitney U with Benjamini–Hochberg FDR "
     "and Cliff's δ effect sizes.",
     ["spheroid3d_trajectories.png", "spheroid3d_sensitivity.png"],
     "Fig2 = results/spheroid3d_trajectories.png + spheroid3d_sensitivity.png；数据 spheroid3d_stats.csv / spheroid3d_sensitivity.csv"),

    ("Figure 3 — Biphasic brain-organoid growth defeats single-curve extrapolation",
     "Figure 3 | Longitudinal brain organoids (n=64, days 2–30, four clones). (a) Individual growth "
     "trajectories show biphasic growth: a fast phase, a plateau (days 5–12), and a second wave "
     "triggered by Matrigel embedding at ~day 12. (b) Scanning the fitting cutoff (day 8→22), a "
     "single logistic curve cannot forecast the second wave (MAPE 30–38% until the cutoff passes "
     "the event), demonstrating that regime shifts cannot be extrapolated.",
     ["brain_growth_trajectories.png", "brain_predict_horizon.png"],
     "Fig3 = brain_growth_trajectories.png + brain_predict_horizon.png；数据 brain_predict_horizon.csv"),

    ("Figure 4 — The interpretable regime model outperforms black-box baselines",
     "Figure 4 | Early→late forecasting on brain organoids (leave-one-organoid-out, n=64). The "
     "clone-specific regime model (6.9% median MAPE) matches or beats kNN (8.3%) and random forest "
     "(9.7%), while all pure extrapolators fail (logistic 39.7%, persistence 44.6%, per-organoid GP "
     "50.5%). Ablating clone information (regime-global, 24.8%) shows group priors are essential.",
     ["brain_baselines.png"],
     "Fig4 = brain_baselines.png；数据 brain_baselines.csv（论文 Table 1）"),

    ("Figure 5 — The drug regime transfers to unseen cell lines",
     "Figure 5 | Leave-one-cell-line-out transfer of the doxorubicin regime (spheroids). (a) Per "
     "held-out line and time point: regime-based prediction (using only the held-out line's control "
     "morphology plus the regime learned from the other two lines) versus a drug-ignorant null. At "
     "the mature time point (96 h) the regime halves the error (8.7% vs 23.7% median MAPE); at 24 h "
     "it does not transfer (honest boundary). (b) A held-out prediction card: predicted 10-feature "
     "vector (open circles) versus measured values (filled) for A375 at 96 h.",
     ["virtual_organoid_transfer.png", "virtual_organoid_card.png"],
     "Fig5 = virtual_organoid_transfer.png + virtual_organoid_card.png；数据 virtual_organoid_transfer.csv"),

    ("Figure 6 — Generative virtual organoids with calibrated uncertainty",
     "Figure 6 | Generative layer. (a) Residual-covariance generator (Ledoit–Wolf shrinkage) "
     "reproduces per-clone dispersion of brain-organoid trajectories (day-30 SD ±0% of real; KS p>0.39; "
     "adversarial AUC≈0.5). (b) Unified generate-and-intervene model: virtual individuals for an "
     "unseen cell line's treated state with 10–90% uncertainty bands (96 h coverage 74%, ideal 80%).",
     ["virtual_organoid_v2.png", "virtual_organoid_unified.png"],
     "Fig6 = virtual_organoid_v2.png + virtual_organoid_unified.png；数据 virtual_organoid_v2.csv / _unified.csv"),

    ("Figure 7 — External validation on independent retinal-organoid data",
     "Figure 7 | External validation (retinal organoids, n=699, four morphogen doses, 144 timepoints; "
     "framework unchanged). (Left) Growth by dose: morphogen suppresses growth dose-dependently. "
     "(Middle) Early→late forecast: regime(dose) 4.5% median MAPE ≥ kNN 4.8% / RF 5.0% > regime-global "
     "8.8% > persistence 9.5% > logistic 11.3%. (Right) Continuous spline model: R²=0.926, interior "
     "leave-one-timepoint interpolation 2.1%.",
     ["retina_external.png"],
     "Fig7 = retina_external.png；数据 retina_forecast.csv"),

    ("Figure 8 — Parameterizing the dose axis: Hill/EC50 and leave-one-dose-out",
     "Figure 8 | Dose-axis regime on retinal organoids (doses 0/1/2/4 nM). (a) Inhibitory Hill fits of "
     "the population dose response at effect-established timepoints. (b,c) EC50(t) and Emax(t) with "
     "200× bootstrap CIs: EC50≈0.8 nM and Emax≈26% late in development; early fits are boundary "
     "artefacts and are masked. (d) Leave-one-DOSE-out: predicting an unseen dose from log-dose "
     "interpolation beats the nearest-dose template at 1 nM (6.6% vs 11.5%) and halves the error of "
     "ignoring the dose (8.5% vs 17.4%).",
     ["retina_dose_hill.png"],
     "Fig8 = retina_dose_hill.png；数据 retina_dose_hill_params.csv / _lodo.csv"),
]

SUPP = [
    ("Supplementary Figure S1 — Spheroid growth fits and PCA",
     "Supplementary Figure S1 | (a) Exponential growth fits and doubling times per model/treatment. "
     "(b) PCA of standardized morphology: treated spheroids shift along PC2 with partial overlap.",
     ["spheroid3d_growth.png", "spheroid3d_pca.png"]),
    ("Supplementary Figure S2 — Mask validation and montage",
     "Supplementary Figure S2 | (a) Recomputed projection areas from official MIP masks versus "
     "published features (Pearson r=1.0000, n=90). (b) Mask montage at 96 h: drug-treated spheroids "
     "are smaller with preserved lumpiness.",
     ["spheroid3d_mask_validation.png", "spheroid3d_mask_montage.png"]),
    ("Supplementary Figure S3 — Regime model vs simple baselines (brain)",
     "Supplementary Figure S3 | The d12-anchor × clone-template regime model (7.6%) versus a single "
     "logistic (36.0%) and persistence (41.4%) on the same task; the regime model wins on 95% of "
     "organoids.",
     ["brain_regime_compare.png"]),
    ("Supplementary Figure S4 — Generative model v1 and continuous-time counterfactuals",
     "Supplementary Figure S4 | (a) v1 hierarchical generator: means match (KS p>0.3) but dispersion "
     "is 28% narrow. (b) Continuous spline model (R²=0.985, interior interpolation 7.9%): zeroing the "
     "embedding coefficient yields the no-embedding counterfactual; endpoint KS marginal.",
     ["virtual_organoid_sim.png", "virtual_organoid_continuous.png"]),
    ("Supplementary Figure S5 — Scratch-assay methodology prototype",
     "Supplementary Figure S5 | 2D wound-healing prototype: dose-dependent closure curves and "
     "early(14-frame)→late(11-frame) forecast (median RMSE≈0.013); the 0.75 mg/ml well is a focus "
     "drift artefact and was excluded.",
     ["curves_by_dose.png", "fit_forecast.png"]),
]

# ---- title slide ----
ts = prs.slides.add_slide(BLANK)
tb = ts.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(2.6))
tf = tb.text_frame; tf.word_wrap = True
p0 = tf.paragraphs[0]
r0 = p0.add_run()
r0.text = ("Baseline ⊗ Regime: an interpretable, transferable virtual-organoid framework\n"
           "for predicting and generating organoid morphology under intervention")
r0.font.size = Pt(28); r0.font.bold = True; r0.font.color.rgb = RGBColor(0x1f, 0x3b, 0x5c)
p1 = tf.add_paragraph(); r1 = p1.add_run()
r1.text = ("Figure plates for the manuscript draft (Journal of Advanced Research style).\n"
           "All panels rendered at 600 dpi from results/; captions are editable text boxes.\n"
           "High-res PNG/TIFF mirrors: paper/figures_png · paper/figures_tiff")
r1.font.size = Pt(13); r1.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
ts.notes_slide.notes_text_frame.text = "作者/单位占位在 manuscript_JAR.docx；每页 notes 记录图源与数据文件。"

for title, caption, panels, note in FIGS:
    add_slide(title, caption, panels, note)
for title, caption, panels in SUPP:
    add_slide(title, caption, panels, "supplementary")

copy_sources([n for _, _, p, _ in FIGS for n in p] + [n for _, _, p in SUPP for n in p])

out = PAPER / "figures_JAR.pptx"
prs.save(out)
print(f"saved {out}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
print(f"mirrored PNGs -> {PNG_DIR}  TIFFs -> {TIFF_DIR}")
