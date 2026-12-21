"""Compose figure plates for the Research (SPJ) submission.

Same plate builder as compose_figures.py (600-dpi PNG + lossless TIFF, lettered
panels), but with the Research layout:
  Fig 1  (a) paradigm overview  (b) framework architecture      [2 rows]
  Fig 2  (a-e) spheroid drug effect + transfer                 [unchanged]
  Fig 3  (a-d) brain growth + forecasting + (e) error vs horizon
         (f) imaging-site robustness                            [3 x 2]
  Fig 4  (a-f) generative layer                                 [unchanged]
  Fig 5  (a-h) retina external + dose axis                      [unchanged]
  Fig 6  (a-d) in-silico design                                 [unchanged]
  Supp: S1-S4 unchanged; S5 statistical engine + band calibration;
        S6 software report (biologist-facing HTML report).

Output: results/figures_png, results/figures_tiff
Run:    cd scripts/analysis && python compose_research.py
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
PNG_DIR = RES / "figures_png"
TIFF_DIR = RES / "figures_tiff"
for d in (PNG_DIR, TIFF_DIR):
    d.mkdir(parents=True, exist_ok=True)

CELL = (2600, 1900)
MARGIN, LETTER_BAND = 50, 170
GAP = 60

PLATES = {
    "fig1_paradigm": ["fig1_paradigm_v3.png", "fig1_framework_v3.png"],
    "fig2_drug_effect": ["spheroid3d_trajectories.png", "spheroid3d_voltraj.png",
                         "spheroid3d_sensitivity.png",
                         "virtual_organoid_transfer.png", "virtual_organoid_card.png"],
    "fig3_brain_forecast": ["brain_growth_trajectories.png", "brain_predict_horizon.png",
                            "brain_regime_compare.png", "brain_baselines.png",
                            "brain_robust_panel_a.png", "brain_robust_panel_c.png"],
    "fig4_generative": ["virtual_organoid_v2.png", "virtual_organoid_unified.png",
                        "joint_traj.png", "joint_sd.png", "joint_corr.png",
                        "joint_ac1.png"],
    "fig5_retina": ["ext_growth.png", "ext_forecast.png", "ext_lodo.png",
                    "ext_multifeat.png", "dose_fits.png", "dose_ec50.png",
                    "dose_emax.png", "dose_lodose.png",
                    "retina_xbatch_panel_a.png", "retina_xbatch_panel_b.png"],
    "fig6_design": ["design_power.png", "design_analytic.png", "design_seq.png",
                    "design_multifeat.png"],
    "figS1_spheroid": ["spheroid3d_growth.png", "spheroid3d_pca.png"],
    "figS2_masks": ["spheroid3d_mask_validation.png", "spheroid3d_mask_montage.png"],
    "figS3_counterfactual": ["virtual_organoid_sim.png", "virtual_organoid_continuous.png"],
    "figS4_scratch": ["curves_by_dose.png", "fit_forecast.png"],
    "figS5_stat_engine": ["stat_engine_v3.png", "brain_robust_panel_b.png"],
    "figS6_software": ["software_report.png"],
}
# column-count overrides (default: 2 cols for <=4 panels, 3 for <=6, else 4)
COLS = {"fig1_paradigm": 1, "figS5_stat_engine": 2, "figS6_software": 1, "fig5_retina": 5}
# per-plate cell size overrides (w, h) in px at 600 dpi
CELLS = {"figS6_software": (2600, 3700), "fig1_paradigm": (2600, 1560)}

LETTERS = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)", "(i)", "(j)"]


def font(size=150):
    for name in ("arialbd.ttf", "Arial Bold.ttf", "dejavu-sans-bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def compose(name, panels):
    n = len(panels)
    cols = COLS.get(name, 2 if n <= 4 else (3 if n <= 6 else 4))
    cw, ch = CELLS.get(name, CELL)
    rows = (n + cols - 1) // cols
    W = cols * cw + (cols + 1) * GAP
    H = rows * (ch + LETTER_BAND) + (rows + 1) * GAP
    plate = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(plate)
    f = font(150)
    for k, pname in enumerate(panels):
        r, c = divmod(k, cols)
        x0 = GAP + c * (cw + GAP)
        y0 = GAP + r * (ch + LETTER_BAND + GAP)
        draw.text((x0 + 10, y0), LETTERS[k], fill="#222222", font=f)
        cell_y0 = y0 + LETTER_BAND
        im = Image.open(RES / pname).convert("RGB")
        avail_w, avail_h = cw - 2 * MARGIN, ch - 2 * MARGIN
        scale = min(avail_w / im.width, avail_h / im.height)
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))),
                       Image.LANCZOS)
        plate.paste(im, (x0 + (cw - im.width) // 2, cell_y0 + (ch - im.height) // 2))
    plate.save(PNG_DIR / f"{name}.png")
    plate.save(TIFF_DIR / f"{name}.tiff", compression="tiff_lzw")
    print(f"{name}: {plate.size[0]}x{plate.size[1]} px, {n} panels, {cols} col(s)")


def compose_single(name, letter, pname):
    """Standalone export of one panel at native resolution, with the same panel
    letter band as the plates (for authors assembling panels in a document)."""
    im = Image.open(RES / pname).convert("RGB")
    plate = Image.new("RGB", (im.width, im.height + LETTER_BAND), "white")
    draw = ImageDraw.Draw(plate)
    draw.text((10, 0), letter, fill="#222222", font=font(150))
    plate.paste(im, (0, LETTER_BAND))
    plate.save(PNG_DIR / f"{name}.png")
    plate.save(TIFF_DIR / f"{name}.tiff", compression="tiff_lzw")
    print(f"{name}: {plate.size[0]}x{plate.size[1]} px, standalone panel from {pname}")


# standalone single-panel exports: name -> (letter, panel image)
STANDALONE = {"Fig3C": ("(c)", "brain_regime_compare.png")}


def main():
    for name, panels in PLATES.items():
        compose(name, panels)
    for name, (letter, pname) in STANDALONE.items():
        compose_single(name, letter, pname)


if __name__ == "__main__":
    main()
