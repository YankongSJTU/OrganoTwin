"""Fig 1 (a): paradigm overview — conventional destructive endpoint assays vs.
the OrganoTwin continuous virtual workflow, with the three public systems and
headline numbers in a bottom strip.

Style matches fig1_redraw.py V3 flat (Arial, validated categorical accents on
light tints, ink #0b0b0b / #52514e / #898781, hairline #e1e0d9), so the new
panel composes with the existing framework panel (b) without visual seam.

Output: results/fig1_paradigm_v3.png  (600 dpi, 13.76 x 7.68 in)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np
from pathlib import Path

plt.rcParams["font.family"] = "Arial"
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Arial"
plt.rcParams["mathtext.it"] = "Arial:italic"
plt.rcParams["mathtext.bf"] = "Arial:bold"

OUT = Path(__file__).resolve().parents[2] / "results"

INK, INK2, MUTED, HAIR = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, BLUE_T = "#2a78d6", "#f0f6fe"
ORANGE, ORANGE_T = "#eb6834", "#fef1ea"
AQUA, AQUA_T = "#1baf7a", "#eaf8f2"
RED, RED_T = "#e34948", "#fdeeee"


def card(ax, x, y, w, h, accent, fill, lw=1.6, rounding=0.35, z=2, bar=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0.02,rounding_size={rounding}",
                                fc=fill, ec=accent, lw=lw, zorder=z))
    if bar:
        ax.add_patch(FancyBboxPatch((x - 0.06, y + 0.35), 0.28, h - 0.7,
                                    boxstyle="round,pad=0.01,rounding_size=0.12",
                                    fc=accent, ec="none", zorder=z + 1))


def arrow(ax, p0, p1, color, lw=2.2, style="-|>", z=4, ms=16, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                                 lw=lw, color=color, zorder=z, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def organoid(ax, x, y, r, fc, ec, z=5, lw=1.2, ls="-"):
    """small spheroid icon: a lumpy blob made of 7 circles"""
    offs = [(0, 0, 0.60), (0.40, 0.20, 0.42), (-0.38, 0.22, 0.40),
            (0.15, -0.40, 0.44), (-0.28, -0.34, 0.38), (0.52, -0.10, 0.34),
            (-0.52, -0.04, 0.34)]
    for dx, dy, rr in offs:
        ax.add_patch(Circle((x + dx * r, y + dy * r), rr * r, fc=fc, ec=ec,
                            lw=lw, zorder=z, ls=ls))


def cross(ax, x, y, s, color=RED, lw=2.2, z=8):
    ax.plot([x - s, x + s], [y - s, y + s], color=color, lw=lw, zorder=z,
            solid_capstyle="round")
    ax.plot([x - s, x + s], [y + s, y - s], color=color, lw=lw, zorder=z,
            solid_capstyle="round")


def camera(ax, x, y, w, color, z=7):
    """simple camera icon: body + lens + top tab"""
    h = w * 0.62
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.01,rounding_size=0.18",
                                fc="white", ec=color, lw=1.6, zorder=z))
    ax.add_patch(Circle((x, y), w * 0.19, fc=color, ec="none", zorder=z + 1))
    ax.add_patch(FancyBboxPatch((x - w * 0.18, y + h / 2 - 0.05), w * 0.36, 0.22,
                                boxstyle="round,pad=0.0,rounding_size=0.05",
                                fc=color, ec="none", zorder=z + 1))


def panel(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

    # ------------------------------------------------------------- header
    ax.text(1.4, 58.6, "Two ways to measure an organoid experiment", fontsize=15.5,
            color=INK, fontweight="bold", va="center")
    ax.plot([1.2, 98.8], [56.9, 56.9], color=HAIR, lw=1.0)

    # vertical zones inside each card (card spans y 17.3 .. 55.4)
    Y_TITLE, Y_LAB, Y_AXIS = 52.8, 48.6, 45.6
    Y_COL_TOP, COL_STEP, R = 42.4, 2.15, 0.95
    Y_NOTE, Y_PLOT_LABEL, Y_PLOT0 = 29.6, 27.6, 22.6
    Y_FOOT = 18.6
    labels = ["day 0", "d 7", "d 14", "d 21", "d 30"]

    # ======================================================= LEFT: conventional
    LX, LW_ = 1.4, 46.2
    card(ax, LX, 17.3, LW_, 38.1, RED, RED_T, lw=1.8)
    ax.text(LX + 1.6, Y_TITLE, "Conventional: destructive endpoint assays", fontsize=11.5,
            color=RED, fontweight="bold", va="center")
    tx = LX + np.array([6.2, 14.2, 22.2, 30.2, 38.2])
    arrow(ax, (LX + 3.0, Y_AXIS), (LX + 43.0, Y_AXIS), MUTED, lw=1.8, ms=13)
    ax.text(LX + 43.3, Y_AXIS, "time", fontsize=8.5, color=MUTED, va="center", style="italic")
    for x, lab in zip(tx, labels):
        ax.text(x, Y_LAB, lab, fontsize=8, color=MUTED, ha="center", va="center")
        for k in range(5):
            yy = Y_COL_TOP - k * COL_STEP
            organoid(ax, x, yy, R, "#ffffff", "#9a9a9a")
            cross(ax, x, yy, 1.45)
    ax.text(LX + 22.2, Y_NOTE, "n = 5 organoids per time point — every column is destroyed for one readout",
            fontsize=8.2, color=INK2, ha="center", va="center")
    # sparse endpoint readouts
    px0, pw = LX + 4.0, 30.0
    ax.text(px0, Y_PLOT_LABEL, "What you learn:", fontsize=8.8, color=INK,
            fontweight="bold", va="center")
    ax.text(px0 + 10.3, Y_PLOT_LABEL, "5 population means; no individual is ever followed",
            fontsize=8.0, color=INK2, va="center")
    ax.plot([px0, px0 + pw], [Y_PLOT0, Y_PLOT0], color=HAIR, lw=1.2)
    pts_x = px0 + np.array([0.5, 7.5, 14.5, 21.5, 28.5])
    pts_y = Y_PLOT0 + np.array([0.8, 1.9, 2.6, 2.9, 3.2])
    ax.scatter(pts_x, pts_y, s=46, color=RED, zorder=6, edgecolor="white", linewidth=1.0)
    ax.text(LX + 1.6, Y_FOOT,
            "Cost = lines × doses × time points × replicates. Each point is a new well.",
            fontsize=8.3, color=INK2, va="center")

    # ======================================================= RIGHT: OrganoTwin
    RX, RW = 52.6, 46.0
    card(ax, RX, 17.3, RW, 38.1, BLUE, BLUE_T, lw=1.8)
    ax.text(RX + 1.6, Y_TITLE, "OrganoTwin: one cohort, imaged, then simulated", fontsize=11.5,
            color=BLUE, fontweight="bold", va="center")
    tx2 = RX + np.array([6.2, 14.2, 22.2, 30.2, 38.2])
    # the time axis starts at a camera: every time point is a non-destructive image
    camera(ax, RX + 2.1, Y_AXIS, 3.2, BLUE)
    arrow(ax, (RX + 4.6, Y_AXIS), (RX + 43.0, Y_AXIS), MUTED, lw=1.8, ms=13)
    ax.text(RX + 43.3, Y_AXIS, "time", fontsize=8.5, color=MUTED, va="center", style="italic")
    for x, lab in zip(tx2, labels):
        ax.text(x, Y_LAB, lab, fontsize=8, color=MUTED, ha="center", va="center")
        for k in range(5):
            organoid(ax, x, Y_COL_TOP - k * COL_STEP, R, BLUE_T, BLUE)
    ax.text(RX + 2.1, Y_LAB, "imaged", fontsize=7.4, color=BLUE, ha="center", va="center",
            fontweight="bold")
    ax.text(RX + 22.2, Y_NOTE, "the same n = 5 organoids are imaged, not destroyed, at every time point",
            fontsize=8.2, color=INK2, ha="center", va="center")
    # trajectory: observed early, forecast late with band
    px1 = RX + 4.0
    ax.text(px1, Y_PLOT_LABEL, "What you learn:", fontsize=8.8, color=INK,
            fontweight="bold", va="center")
    t = np.linspace(0, 1, 80)
    yy = 1 / (1 + np.exp(-5.5 * (t - 0.55))) * 3.1 + 0.5
    band = 0.30 + 0.65 * t
    X = px1 + t * 28.0
    ax.fill_between(X, Y_PLOT0 + yy - band, Y_PLOT0 + yy + band, color=AQUA, alpha=.25, zorder=3)
    ax.plot(X[t <= 0.45], (Y_PLOT0 + yy)[t <= 0.45], color=BLUE, lw=2.4, zorder=5)
    ax.plot(X[t >= 0.45], (Y_PLOT0 + yy)[t >= 0.45], color=BLUE, lw=2.4, ls="--", zorder=5)
    ia = np.searchsorted(t, 0.45)
    ax.plot([X[ia], X[ia]], [Y_PLOT0 - 0.2, Y_PLOT0 + 4.4], color=MUTED, lw=1.0, ls=":", zorder=4)
    ax.text(X[ia] + 0.3, Y_PLOT0 - 0.7, "anchor (day 12)", fontsize=7.4, color=MUTED,
            ha="center", va="center")
    ax.scatter(X[np.searchsorted(t, [0.08, 0.22, 0.36])],
               (Y_PLOT0 + yy)[np.searchsorted(t, [0.08, 0.22, 0.36])],
               s=46, color=BLUE, zorder=6, edgecolor="white", linewidth=1.0)
    ax.text(px1 + 11.2, Y_PLOT_LABEL,
            "every individual, continuous; 6.9% error over days 16–30", fontsize=8.0, color=INK2,
            va="center")
    ax.text(X[-1] - 0.6, Y_PLOT0 + yy[-1] - band[-1] - 0.9, "forecast", fontsize=7.4, color=BLUE,
            ha="right", va="center", fontweight="bold")
    ax.text(RX + 1.6, Y_FOOT,
            "Untested doses and lines are simulated first; only a few confirmatory wells are run.",
            fontsize=8.3, color=INK2, va="center")

    # ---------------------------------------------------------- vs divider
    ax.add_patch(Circle((50.1, 36.4), 1.9, fc="white", ec=INK, lw=1.6, zorder=9))
    ax.text(50.1, 36.4, "vs", fontsize=9.5, color=INK, fontweight="bold",
            ha="center", va="center", zorder=10)

    # ================================================== bottom strip: systems
    ax.text(1.4, 14.8, "Validated without modification on three public systems",
            fontsize=10.5, color=INK, fontweight="bold", va="center")
    sysinfo = [
        ("Tumor spheroids ± doxorubicin", "n = 90 · 3 cell lines · 24 / 48 / 96 h",
         "Drug effect on an unseen line: 8.7% vs 23.7%", ORANGE, ORANGE_T),
        ("Brain organoids, 30-day imaging", "n = 64 · 4 clones · 2 imaging sites",
         "Late growth (days 16–30) from day 12: 6.9% vs 40–50%", BLUE, BLUE_T),
        ("Retinal organoids, 4 morphogen doses", "n = 699 · 8 experiments · external",
         "Unseen experiment forecast: 4.9% vs 7.0%", AQUA, AQUA_T),
    ]
    w, gap = 31.0, 2.45
    for i, (title, sub, headline, ac, tint) in enumerate(sysinfo):
        x = 1.4 + i * (w + gap)
        card(ax, x, 1.9, w, 11.2, ac, tint, lw=1.6, rounding=0.45)
        ax.text(x + 1.6, 10.6, title, fontsize=9.6, color=INK, fontweight="bold", va="center")
        ax.text(x + 1.6, 8.2, sub, fontsize=7.8, color=MUTED, va="center")
        ax.text(x + 1.6, 4.6, headline, fontsize=8.6, color=ac, fontweight="bold", va="center")
    ax.text(98.6, 0.6, "Errors are median absolute percentage errors; comparators in Tables S4 and S7.",
            fontsize=7.2, color=MUTED, ha="right", va="center")


def main():
    fig, ax = plt.subplots(figsize=(13.76, 7.68))
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    panel(ax)
    out = OUT / "fig1_paradigm_v3.png"
    fig.savefig(out, dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    print("saved", out)


if __name__ == "__main__":
    main()
