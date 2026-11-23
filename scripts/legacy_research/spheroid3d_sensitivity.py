"""Time-resolved drug sensitivity: is the doxorubicin effect time-dependent,
and which tumour model is most sensitive?

For each (cell line, timepoint) we compute the % change in Volume (dox vs
control, n=5 vs 5), its Mann-Whitney p, and Cliff's delta. We then look at
whether |effect| grows from 24 -> 48 -> 96 h, and rank the three lines.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, MODEL_CELLLINE
from spheroid3d_morpho import load, cliffs_delta, bh_fdr

METRIC = "Volume"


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

    lines = res.line.unique()
    times = sorted(res.time_h.unique())

    # ---- panel 1: % volume change vs time per line ; panel 2: heatmap ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for ln in lines:
        s = res[res.line == ln].sort_values("time_h")
        ax1.plot(s.time_h, s["pct_change"], "o-", ms=7, label=ln)
        for _, r in s.iterrows():
            if r.p_fdr < 0.05:
                ax1.annotate("*", (r.time_h, r["pct_change"]), fontsize=15,
                             ha="center", va="bottom")
    ax1.axhline(0, color="k", lw=.8)
    ax1.set_xlabel("time (h)"); ax1.set_ylabel("Volume change vs control (%)")
    ax1.set_title("Time-resolved doxorubicin effect on spheroid volume\n(* = FDR<0.05)")
    ax1.set_xticks(times); ax1.legend(title="cell line"); ax1.grid(alpha=.3)

    piv = res.pivot(index="line", columns="time_h", values="cliffs_delta")
    im = ax2.imshow(piv.values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax2.set_xticks(range(len(times))); ax2.set_xticklabels([f"{t}h" for t in times])
    ax2.set_yticks(range(len(piv.index))); ax2.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax2.text(j, i, f"{piv.values[i,j]:.2f}", ha="center", va="center", fontsize=10)
    ax2.set_title("Effect size (Cliff's delta), Volume: dox vs control")
    fig.colorbar(im, ax=ax2, label="Cliff's delta")
    fig.tight_layout(); fig.savefig(RESULTS / "spheroid3d_sensitivity.png", dpi=600)

    print(res.round(3).to_string(index=False))
    print("\n-- mean |%change| per line (overall sensitivity ranking) --")
    print(res.assign(abschg=res["pct_change"].abs()).groupby("line")["abschg"]
          .mean().sort_values(ascending=False).round(1).to_string())
    print("saved spheroid3d_sensitivity.png, spheroid3d_sensitivity.csv")


if __name__ == "__main__":
    main()
