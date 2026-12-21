"""Redraw Fig 1 (a: OrganoTwin framework, b: statistical engine) in a light,
vivid CNS style. Three style variants are emitted to results/fig1_variants/.

Accents come from the validated dataviz categorical palette (light mode):
blue #2a78d6, orange #eb6834, aqua #1baf7a, violet #6250d6, magenta #e87ba4,
yellow #eda100; tints are high-lightness steps of the same hues; ink/graph
tokens per the reference (primary #0b0b0b, secondary #52514e, muted #898781,
hairline #e1e0d9). Panel output size 2752x1536 px (dpi 200, 13.76x7.68 in).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np
import shutil
from pathlib import Path

plt.rcParams["font.family"] = "Arial"
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Arial"
plt.rcParams["mathtext.it"] = "Arial:italic"
plt.rcParams["mathtext.bf"] = "Arial:bold"

OUT = Path(__file__).resolve().parents[2] / "results" / "fig1_variants"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, HAIR = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

# ---------------------------------------------------------------- variants
VARIANTS = {
    # soft tinted cards, vivid left-bar headers, white surface
    "v1": dict(
        name="v1_aurora",
        surface="#ffffff", page="#f7fafd",
        title_ink="#0b0b0b",
        blue=("#2a78d6", "#eaf2fd"), orange=("#eb6834", "#fdeee6"),
        aqua=("#1baf7a", "#e6f7f0"), violet=("#6250d6", "#eeecfb"),
        magenta=("#e87ba4", "#fbeaf1"), yellow=("#eda100", "#fdf3df"),
        header_fill=True, shadow=False, band=False,
    ),
    # ivory surface, candy pastel pills, rounded everything
    "v2": dict(
        name="v2_candy",
        surface="#fffdf8", page="#fff8ec",
        title_ink="#3a2e5d",
        blue=("#6250d6", "#efedfc"), orange=("#eb6834", "#fdeee6"),
        aqua=("#0f9d6c", "#e4f6ef"), violet=("#6250d6", "#efedfc"),
        magenta=("#e87ba4", "#fceaf2"), yellow=("#eda100", "#fdf3df"),
        header_fill=True, shadow=True, band=False,
    ),
    # flat, fully saturated header chips with white text, pure white
    "v3": dict(
        name="v3_flat",
        surface="#ffffff", page="#ffffff",
        title_ink="#0b0b0b",
        blue=("#2a78d6", "#f0f6fe"), orange=("#eb6834", "#fef1ea"),
        aqua=("#1baf7a", "#eaf8f2"), violet=("#6250d6", "#f1effc"),
        magenta=("#e34948", "#fdeeee"), yellow=("#eda100", "#fef5e3"),
        header_fill=True, shadow=False, band=False,
    ),
}


def tint(hexs, f=0.92):
    """Blend a hex color toward white by fraction f (fallback tint)."""
    hexs = hexs.lstrip("#")
    r, g, b = (int(hexs[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (int(c + (255 - c) * f) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def card(ax, x, y, w, h, accent, fill, style, lw=1.6, rounding=0.35, z=2):
    if style["shadow"]:
        ax.add_patch(FancyBboxPatch((x + 0.15, y - 0.15), w, h,
                                    boxstyle=f"round,pad=0.02,rounding_size={rounding}",
                                    fc="#d9d4c8", ec="none", alpha=.45, zorder=z - 1))
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0.02,rounding_size={rounding}",
                                fc=fill, ec=accent, lw=lw, zorder=z))
    # vivid left bar
    ax.add_patch(FancyBboxPatch((x - 0.06, y + 0.35), 0.28, h - 0.7,
                                boxstyle="round,pad=0.01,rounding_size=0.12",
                                fc=accent, ec="none", zorder=z + 1))


def chip(ax, x, y, w, h, text, accent, fill, fs=8.5, weight="bold", tc=None, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0.02,rounding_size={h/2:.2f}",
                                fc=fill, ec=accent, lw=1.3, zorder=z))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc or accent, fontweight=weight, zorder=z + 1)


def badge(ax, x, y, n, accent, r=0.62, fs=10):
    ax.add_patch(Circle((x, y), r, fc=accent, ec="white", lw=1.4, zorder=6))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=fs,
            color="white", fontweight="bold", zorder=7)


def arrow(ax, p0, p1, color, lw=2.2, style="-|>", rad=0.0, z=4, ms=16):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                                 lw=lw, color=color, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))


def band_icon(ax, x, y, w, h, accent):
    """mini growth curve with uncertainty band, used on the output card"""
    t = np.linspace(0, 1, 60)
    yy = 1 / (1 + np.exp(-6 * (t - 0.45))) * 0.8 + 0.1
    lo, hi = yy - 0.16 - 0.1 * t, yy + 0.16 + 0.1 * t
    ax.fill_between(x + t * w, y + lo * h, y + hi * h, color=accent, alpha=.18, zorder=3)
    ax.plot(x + t * w, y + yy * h, color=accent, lw=2.0, zorder=4)


# ================================================================ panel A
def panel_a(st, path):
    fig, ax = plt.subplots(figsize=(13.76, 7.68))
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    fig.patch.set_facecolor(st["surface"]); ax.set_facecolor(st["surface"])

    blue, blue_f = st["blue"]; orange, orange_f = st["orange"]
    aqua, aqua_f = st["aqua"]; violet, violet_f = st["violet"]
    yellow, yellow_f = st["yellow"]

    # ---- title
    ax.text(1.2, 57.6, "OrganoTwin", fontsize=21, fontweight="bold",
            color=st["title_ink"], va="center")
    ax.text(19.5, 57.6, "architecture: state = baseline × regime", fontsize=13.5,
            color=INK2, va="center")
    ax.plot([1.2, 98.8], [55.3, 55.3], color=HAIR, lw=1.0)

    # ---- input chips (top-left)
    ax.text(1.4, 51.6, "INPUTS", fontsize=10, color=MUTED, fontweight="bold")
    inputs = [("system  $\\ell$", "cell line / clone", blue, blue_f),
              ("intervention  $d$", "drug / dose / protocol", orange, orange_f),
              ("time  $t$", "imaging loop", violet, violet_f)]
    for i, (t1, t2, ac, fl) in enumerate(inputs):
        y = 44.5 - i * 6.2
        chip(ax, 1.4, y, 17.5, 4.6, "", ac, fl)
        ax.text(2.6, y + 2.9, t1, fontsize=10.5, color=INK, fontweight="bold", va="center")
        ax.text(2.6, y + 1.0, t2, fontsize=8, color=INK2, va="center")
    badge(ax, 21.0, 47.6, 1, blue)

    # ---- B card
    card(ax, 25.5, 36.5, 20.5, 19.5, blue, blue_f, st)
    ax.text(27.2, 52.4, "baseline  $B(\\ell, t)$", fontsize=12.5, color=INK, fontweight="bold")
    ax.text(27.2, 49.4, "system-specific", fontsize=9, color=blue, fontweight="bold")
    for j, s in enumerate(["control mean of this line",
                           "carries level & growth",
                           "learned per system"]):
        ax.text(27.4, 46.6 - j * 2.6, "•  " + s, fontsize=8.6, color=INK2)

    # ---- big X
    ax.text(48.0, 46.2, "$\\times$", fontsize=30, color=INK, ha="center", va="center")

    # ---- R card
    card(ax, 50.5, 36.5, 20.5, 19.5, orange, orange_f, st)
    ax.text(52.2, 52.4, "regime  $R(d, t)$", fontsize=12.5, color=INK, fontweight="bold")
    ax.text(52.2, 49.4, "transferable", fontsize=9, color=orange, fontweight="bold")
    for j, s in enumerate(["learned from donor systems",
                           "size: $\\times$ fold-change",
                           "shape: $+$ shift"]):
        ax.text(52.4, 46.6 - j * 2.6, "•  " + s, fontsize=8.6, color=INK2)
    badge(ax, 69.5, 47.6, 2, orange)

    # ---- composition tags under the X
    chip(ax, 37.5, 32.6, 11.4, 3.6, "size: multiply", blue, blue_f, fs=8.2)
    chip(ax, 49.6, 32.6, 11.4, 3.6, "shape: add", aqua, aqua_f, fs=8.2)

    # ---- output card
    card(ax, 74.5, 36.5, 24.0, 19.5, aqua, aqua_f, st)
    ax.text(76.2, 52.4, "predicted morphology", fontsize=12.5, color=INK, fontweight="bold")
    ax.text(76.2, 49.4, "+ calibrated uncertainty", fontsize=9, color=aqua, fontweight="bold")
    band_icon(ax, 76.6, 38.6, 9.5, 8.0, aqua)
    for j, s in enumerate(["10-feature state", "virtual individuals"]):
        ax.text(87.6, 44.9 - j * 2.6, "•  " + s, fontsize=8.6, color=INK2)
    badge(ax, 96.8, 47.6, 3, aqua)

    # arrows inputs -> B / R
    arrow(ax, (19.2, 47.6), (25.2, 47.0), blue)
    arrow(ax, (19.2, 41.4), (50.2, 42.5), orange, rad=-0.22)
    arrow(ax, (19.2, 35.2), (25.2, 38.6), violet, rad=0.18)
    arrow(ax, (71.4, 46.2), (74.2, 46.2), aqua)

    # ---- bottom band: generative twin + validation
    ax.add_patch(FancyBboxPatch((1.4, 3.0), 60.0, 23.5,
                                boxstyle="round,pad=0.02,rounding_size=0.5",
                                fc=st["page"], ec=HAIR, lw=1.2, zorder=1))
    ax.text(3.0, 23.2, "GENERATIVE TWIN", fontsize=10, color=violet, fontweight="bold")
    chip(ax, 3.0, 16.6, 26.0, 5.0, "Ledoit-Wolf trajectories", violet, violet_f, fs=9)
    chip(ax, 3.0, 10.2, 26.0, 5.0, "Kronecker  $A \\otimes B$  joint state", violet, violet_f, fs=9)
    ax.text(31.5, 17.0, "$\\rightarrow$", fontsize=14, color=MUTED, va="center")
    ax.text(3.0, 6.2, "sample virtual organoids, intervene in silico", fontsize=8.6, color=INK2)

    ax.text(34.8, 23.2, "VALIDATION", fontsize=10, color=yellow, fontweight="bold")
    for j, s in enumerate(["KS on marginals  p > 0.075",
                           "adversarial AUC $\\approx$ 0.5",
                           "96 h band coverage 74%",
                           "SD ratio 0.99"]):
        yy = 19.6 - j * 3.4
        ax.plot([35.3], [yy], marker="o", ms=4.5, color=yellow, zorder=5)
        ax.text(36.6, yy, s, fontsize=8.8, color=INK, va="center")

    # ---- outputs band (what the twin powers)
    ax.add_patch(FancyBboxPatch((63.5, 3.0), 35.0, 23.5,
                                boxstyle="round,pad=0.02,rounding_size=0.5",
                                fc=st["page"], ec=HAIR, lw=1.2, zorder=1))
    ax.text(65.1, 23.2, "POWERED BY THE TWIN", fontsize=10, color=INK2, fontweight="bold")
    for j, (s, ac) in enumerate([("forecast unseen lines & doses", blue),
                                 ("power analysis:  n 10 $\\rightarrow$ 4", orange),
                                 ("EB cold start:  11.3% vs 16.9%", aqua),
                                 ("external replication (retina)", violet)]):
        ax.text(65.1, 19.4 - j * 3.6, "→  " + s, fontsize=9.2, color=ac, fontweight="bold")
    arrow(ax, (61.6, 14.7), (63.3, 14.7), MUTED)

    fig.savefig(path, dpi=600, facecolor=st["surface"], bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ================================================================ panel B
def panel_b(st, path):
    fig, ax = plt.subplots(figsize=(13.76, 7.68))
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    fig.patch.set_facecolor(st["surface"]); ax.set_facecolor(st["surface"])

    blue, blue_f = st["blue"]; orange, orange_f = st["orange"]
    aqua, aqua_f = st["aqua"]; magenta, magenta_f = st["magenta"]

    ax.text(1.2, 57.6, "Statistical engine", fontsize=21, fontweight="bold",
            color=st["title_ink"], va="center")
    ax.text(24.5, 57.6, "four reusable pipelines", fontsize=13.5, color=INK2, va="center")
    ax.plot([1.2, 98.8], [55.3, 55.3], color=HAIR, lw=1.0)

    pipes = [
        ("Ledoit-Wolf\nshrinkage", "$\\hat\\Sigma=(1-\\lambda)S+\\lambda I$",
         ["residual covariance", "shrink  $\\lambda$ (oracle)", "sample trajectories"],
         "brain generator", "AUC $\\approx$ 0.5", blue, blue_f),
        ("Kronecker\nflip-flop", "$\\Sigma = A \\otimes B$",
         ["marginals $\\rightarrow$ corr", "flip-flop MLE", "renormalize diag"],
         "joint retina generator", "SD 0.99 · KS 4/4", orange, orange_f),
        ("Empirical-Bayes\nshrinkage", "$w=\\frac{k\\tau^2}{k\\tau^2+\\sigma^2}$",
         ["donor prior $\\tau^2$", "$k$ own pairs", "shrink  $w$"],
         "cold-start lines", "11.3% vs 16.9%", aqua, aqua_f),
        ("Aggregate\nbefore test", "$z=\\overline{z_f}/\\sigma_0$",
         ["anchor per feature", "standardize by null", "one rank test"],
         "multivariate design", "n 10 $\\rightarrow$ 4", magenta, magenta_f),
    ]

    xs = [1.2, 25.9, 50.6, 75.3]
    W = 23.5
    for i, (name, formula, steps, used, result, ac, fl) in enumerate(pipes):
        x = xs[i]
        card(ax, x, 26.5, W, 26.0, ac, fl, st)
        ax.add_patch(FancyBboxPatch((x + 0.9, 45.6), W - 1.8, 5.6,
                                    boxstyle="round,pad=0.02,rounding_size=0.3",
                                    fc=ac, ec="none", zorder=3))
        ax.text(x + W / 2, 48.4, name, fontsize=10.5, color="white",
                fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(x + W / 2, 41.9, formula, fontsize=11.5, color=INK, ha="center", va="center")
        for j, s in enumerate(steps):
            yy = 37.0 - j * 3.3
            ax.add_patch(Circle((x + 2.1, yy), 1.05, fc=ac, ec="none", zorder=3))
            ax.text(x + 2.1, yy, str(j + 1), fontsize=7, color="white",
                    ha="center", va="center", fontweight="bold", zorder=4)
            ax.text(x + 3.8, yy, s, fontsize=8.8, color=INK2, va="center")
        # used-by arrow -> output chip
        arrow(ax, (x + W / 2, 26.2), (x + W / 2, 21.8), ac, lw=2.0)
        chip(ax, x + 0.9, 16.2, W - 1.8, 5.0, used, ac, fl, fs=9)
        chip(ax, x + 0.9, 9.4, W - 1.8, 5.0, result, ac, "white", fs=9.6, tc=INK)

    ax.text(1.4, 4.0, "every pipeline type-I validated  ·  no covariance inversion in (4)  ·  outputs feed Fig. 2-6",
            fontsize=8.8, color=MUTED)

    fig.savefig(path, dpi=600, facecolor=st["surface"], bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    for key, st in VARIANTS.items():
        a = OUT / f"{st['name']}_panelA.png"
        b = OUT / f"{st['name']}_panelB.png"
        panel_a(st, a)
        panel_b(st, b)
        print("wrote", a.name, "and", b.name)
        if key == "v3":   # manuscript style: also under the names compose_research.py uses
            shutil.copy(a, OUT.parent / "fig1_framework_v3.png")
            shutil.copy(b, OUT.parent / "stat_engine_v3.png")


if __name__ == "__main__":
    main()
