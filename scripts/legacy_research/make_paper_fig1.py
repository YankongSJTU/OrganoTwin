"""Paper Figure 1: framework schematic (state = baseline ⊗ regime, + generative layer).

Drawn with matplotlib patches (no data), saved at 600 dpi for the manuscript/PPTX.
Run:  cd src && python make_paper_fig1.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"

# palette (muted, print-safe)
C_DATA = "#c6dbef"     # light blue  - data boxes
C_BASE = "#6baed6"     # mid blue    - baseline
C_REG = "#fd8d3c"      # orange      - regime
C_OUT = "#74c476"      # green       - outputs
C_VAL = "#969696"      # grey        - validation
EDGE = "#3182bd"

fig, ax = plt.subplots(figsize=(11.5, 6.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")


def box(x, y, w, h, text, fc, fs=10.5, ec=EDGE, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.4, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(x0, y0, x1, y1, color="0.25", lw=1.6, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=14,
                                 color=color, lw=lw, linestyle=ls))


# ---------------- left: decomposition concept ----------------
ax.text(1, 58.5, "A  State decomposition (interpretable)", fontsize=12.5,
        fontweight="bold", ha="left")
box(1, 44, 40, 11,
    "Baseline  B(line, t)\ncontrol morphology of the held-out system\n(size + shape feature vector)",
    C_BASE, bold=False)
box(1, 30, 40, 11,
    "Regime  R(intervention, t)\nlearned from OTHER systems: log-FC for size,\nadditive Δ for shape; f(dose) on the dose axis",
    C_REG)
ax.text(24.6, 26.4, "⊗", fontsize=21, ha="center", fontweight="bold")
box(1, 17, 40, 7,
    "Predicted state  x̂(line*, drug, t) = B(line*, t) ⊗ R(drug, t)",
    "#e5f5e0", bold=True, ec="#31a354")
arrow(21, 43.6, 21, 41.5); arrow(21, 29.6, 21, 24.6)
box(1, 1.5, 40, 12.5,
    "Data: public, 4 systems\nspheroids ±dox (3 lines × 3 t) · brain organoids\n(64 longitudinal, embedding event) · retina (699, 4 doses)",
    C_DATA, fs=9.5)
arrow(21, 13.6, 21, 16.6)

# ---------------- right: three capabilities ----------------
ax.text(53, 58.5, "B  What the framework is tested to do", fontsize=12.5,
        fontweight="bold", ha="left")
box(53, 45, 46, 10,
    "①  Transfer  —  predict UNSEEN systems\nleave-one-line-out 96 h: 8.7% vs 23.7% (ignore drug)\nleave-one-dose-out: 8.5% vs 17.4%",
    "#e5f5e0", ec="#31a354", fs=10)
box(53, 33, 46, 10,
    "②  Generate  —  virtual individuals\ncovariance sampling in work space; fidelity:\nKS · adversarial AUC≈0.5 · coverage 74%",
    "#e5f5e0", ec="#31a354", fs=10)
box(53, 21, 46, 10,
    "③  Validate  —  independent external data\nretinal organoids (n=699, 4 doses), method unchanged:\nregime 4.5% ≥ kNN/RF; interp MAPE 2.1%",
    "#e5f5e0", ec="#31a354", fs=10)
box(53, 8, 46, 10,
    "Honest boundaries\nearly (24 h) regime not transferable · Hill slope unidentified\nwith 3 doses · endpoint KS marginal for spline generator",
    "#f0f0f0", ec=C_VAL, fs=9.5, ls="--")
arrow(41.5, 20.5, 52.5, 50, lw=2, color="#31a354")
arrow(41.5, 20.5, 52.5, 38, lw=1.6, color="0.25", ls=(0, (4, 2)))
arrow(41.5, 20.5, 52.5, 26, lw=1.6, color="0.25", ls=(0, (4, 2)))
ax.text(46.8, 44.2, "predict", fontsize=9, rotation=37, color="#31a354", fontweight="bold")
ax.text(46.8, 33.0, "sample", fontsize=9, rotation=26, color="0.3")
ax.text(46.8, 22.0, "re-test", fontsize=9, rotation=13, color="0.3")

fig.tight_layout()
fig.savefig(RESULTS / "fig1_framework_schematic.png", dpi=600, bbox_inches="tight")
print("saved fig1_framework_schematic.png")
