"""Time-resolved drug sensitivity: is the doxorubicin effect time-dependent,
and which tumour model is most sensitive?

For each (cell line, timepoint) we compute the % change in Volume (dox vs
control, n=5 vs 5), its Mann-Whitney p, and Cliff's delta. We then look at
whether |effect| grows from 24 -> 48 -> 96 h, and rank the three lines.

Figures (standalone letterless panels for compose_figures.py, split 2026-11-27):
  spheroid3d_voltraj.png     per-line volume trajectories, control vs dox,
                             mean +/- 95% t-CI, log scale          [Fig 2b]
  spheroid3d_sensitivity.png time-resolved volume sensitivity per line,
                             mean +/- bootstrap 95% CI             [Fig 2c]
The CSV/statistics below are unchanged from the original analysis.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, t as tdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, MODEL_CELLLINE
from spheroid3d_morpho import load, cliffs_delta, bh_fdr

METRIC = "Volume"
TCRIT = tdist.ppf(0.975, 4)          # n=5 replicates per condition


def ci95(x):
    """t-based 95% CI half-width for n=5"""
    x = np.asarray(x, float)
    return TCRIT * x.std(ddof=1) / np.sqrt(len(x))


def main():
    df = load()
    rows = []
    for m in sorted(df.model.unique()):
        for t in sorted(df.time_h.unique()):
            g = df[(df.model == m) & (df.time_h == t)]
            c = g[g.treatment == "control"][METRIC].values
            d = g[g.treatment == "dox"][METRIC].values
            _, p = mannwhitneyu(d, c, alternative="two-sided")
            rows.append({"line": MODEL_CELLLINE[m].split()[0], "time_h": t,
                         "control_mean": c.mean(), "dox_mean": d.mean(),
                         "pct_change": 100 * (d.mean() - c.mean()) / c.mean(),
                         "cliffs_delta": cliffs_delta(d, c), "p": p})
    res = pd.DataFrame(rows)
    res["p_fdr"] = bh_fdr(res["p"].values)
    res.to_csv(RESULTS / "spheroid3d_sensitivity.csv", index=False)

    lines = sorted(res.line.unique())
    times = sorted(res.time_h.unique())

    # bootstrap 95% CI on the % change (resample the 5-vs-5 replicates)
    rng = np.random.default_rng(42)
    boot = {ln: [] for ln in lines}
    for m in sorted(df.model.unique()):
        ln = MODEL_CELLLINE[m].split()[0]
        for t in times:
            g = df[(df.model == m) & (df.time_h == t)]
            c = g[g.treatment == "control"][METRIC].values
            d = g[g.treatment == "dox"][METRIC].values
            draws = []
            for _ in range(2000):
                cb = rng.choice(c, len(c), replace=True)
                db = rng.choice(d, len(d), replace=True)
                draws.append(100 * (db.mean() - cb.mean()) / cb.mean())
            boot[ln].append(np.percentile(draws, [2.5, 97.5]))

    # ---- panel Fig 2b: volume trajectories per line (mean +/- 95% CI) ----
    fig, axes = plt.subplots(1, len(lines), figsize=(10.8, 3.4), sharey=True)
    for ax, ln in zip(axes, lines):
        sub = df[[MODEL_CELLLINE[m].split()[0] == ln for m in df.model]]
        for tr, sty, col, lab in (("control", "-", "C0", "control"),
                                  ("dox", "--", "C3", "doxorubicin")):
            mu, lo, hi = [], [], []
            for t in times:
                v = sub[(sub.time_h == t) & (sub.treatment == tr)][METRIC].values
                mu.append(v.mean()); w = ci95(v)
                lo.append(v.mean() - w); hi.append(v.mean() + w)
            ax.plot(times, mu, sty, color=col, lw=2, label=lab)
            ax.fill_between(times, lo, hi, color=col, alpha=.18, lw=0)
        ax.set_yscale("log")
        ax.set_title(ln)
        ax.set_xlabel("time (h)")
        ax.set_xticks(times)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Volume ($\\mu m^3$)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Volume trajectories by line (mean $\\pm$ 95% CI)", y=1.02)
    fig.tight_layout()
    fig.savefig(RESULTS / "spheroid3d_voltraj.png", dpi=600,
                bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # ---- panel Fig 2c: time-resolved volume sensitivity per line ----
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for k, ln in enumerate(lines):
        s = res[res.line == ln].sort_values("time_h")
        b = np.array(boot[ln])
        ax.plot(s.time_h, s["pct_change"], "o-", ms=6, color=f"C{k}", label=ln)
        ax.fill_between(s.time_h, b[:, 0], b[:, 1], color=f"C{k}", alpha=.18, lw=0)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("Volume change vs control (%)")
    ax.set_title("Time-resolved volume sensitivity per cell line\n(mean $\\pm$ bootstrap 95% CI)")
    ax.set_xticks(times)
    ax.legend(title="cell line")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "spheroid3d_sensitivity.png", dpi=600,
                bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    print(res.round(3).to_string(index=False))
    print("\n-- mean |%change| per line (overall sensitivity ranking) --")
    print(res.assign(abschg=res["pct_change"].abs()).groupby("line")["abschg"]
          .mean().sort_values(ascending=False).round(1).to_string())
    print("saved spheroid3d_voltraj.png, spheroid3d_sensitivity.png, "
          "spheroid3d_sensitivity.csv")


if __name__ == "__main__":
    main()
