"""A generative 'virtual organoid' — the consolidating deliverable.

Earlier scripts do point prediction. The essence of a *virtual* organoid is to
GENERATE realistic individuals with proper variability, not just a mean curve.

Model (hierarchical, log-size):
    log size_o(t) = mu_clone(t) + b_o + e_o(t)
        mu_clone(t)  population mean trajectory for the clone
        b_o ~ N(0, sigma_between)   per-organoid growth-capacity offset (individuality)
        e_o(t) ~ N(0, sigma_within) day-to-day noise
sigma_between / sigma_within are estimated per clone, so clone-specific
heterogeneity (e.g. B2A-2 variable, TH2-7 tight) is reproduced.

Validation: generated organoids vs real — trajectory spread and the final-day
(d30) size distribution (two-sample KS test, should NOT differ).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS
from brain_growth import load


class VirtualOrganoid:
    """Fit per-clone hierarchical growth model; generate virtual individuals."""

    def fit(self, g):
        self.days = sorted(g.Day.unique())
        wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")[self.days]
        clone = g.drop_duplicates("org_id").set_index("org_id")["Clone"]
        self.params = {}
        L = np.log(wide)
        for cl in clone.unique():
            sub = L.loc[clone[clone == cl].index]
            mu = sub.mean(0)
            resid = sub.sub(mu, axis=1)
            b = resid.mean(1)
            r = resid.sub(b, axis=0)
            self.params[cl] = dict(mu=mu.values,
                                   s_between=float(b.std(ddof=1)),
                                   s_within=float(r.values.std(ddof=1)))
        return self

    def generate(self, clone, n, rng=None):
        rng = rng or np.random.default_rng(0)
        p = self.params[clone]
        b = rng.normal(0, p["s_between"], size=(n, 1))
        e = rng.normal(0, p["s_within"], size=(n, len(self.days)))
        return np.exp(p["mu"][None, :] + b + e)   # (n, n_days) sizes in mm^2


def main():
    g = load()
    vo = VirtualOrganoid().fit(g)
    rng = np.random.default_rng(42)
    clones = list(vo.params)
    days = np.array(vo.days)

    wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")[vo.days]
    cl_of = g.drop_duplicates("org_id").set_index("org_id")["Clone"]

    # ---- trajectories: real vs virtual, per clone ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ks_rows = []
    for ax, cl in zip(axes.ravel(), clones):
        real = wide.loc[cl_of[cl_of == cl].index].values
        virt = vo.generate(cl, 200, rng)
        for r in real:
            ax.plot(days, r, color="0.5", alpha=.5, lw=.8)
        # virtual mean +- band
        ax.plot(days, virt.mean(0), "g-", lw=2.5, label="virtual mean")
        ax.fill_between(days, np.percentile(virt, 10, 0), np.percentile(virt, 90, 0),
                        color="g", alpha=.18, label="virtual 10-90%")
        ax.plot(days, real.mean(0), "k--", lw=2, label="real mean")
        ks = ks_2samp(real[:, -1], virt[:, -1])     # d30 size distributions
        ks_rows.append({"clone": cl, "real_d30_mean": real[:, -1].mean(),
                        "virt_d30_mean": virt[:, -1].mean(),
                        "real_d30_std": real[:, -1].std(), "virt_d30_std": virt[:, -1].std(),
                        "ks_stat": ks.statistic, "ks_p": ks.pvalue})
        ax.set_title(f"{cl}  (d30 KS p={ks.pvalue:.2f})")
        ax.set_xlabel("Day"); ax.set_ylabel("size (mm^2)"); ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.suptitle("Virtual organoids (green) vs real (grey) — generated individuals match the real spread")
    fig.tight_layout(); fig.savefig(RESULTS / "virtual_organoid_sim.png", dpi=600)

    res = pd.DataFrame(ks_rows)
    res.to_csv(RESULTS / "virtual_organoid_sim.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(f"\nall clones d30 KS p>0.05 (real vs virtual indistinguishable): "
          f"{bool((res.ks_p > 0.05).all())}")
    print("saved virtual_organoid_sim.png, virtual_organoid_sim.csv")


if __name__ == "__main__":
    main()
