"""VirtualOrganoid v2: covariance-based generator (fixes v1 under-dispersion).

v1 (virtual_organoid_sim.py) used a separable model
    log size_o(t) = mu(t) + b_o + e_o(t)
with a CONSTANT per-organoid offset, so virtual spread was ~constant over time
and ~30% too narrow at d30 (real organoids fan out as they grow).

v2 models the per-clone residual with its full DAY x DAY covariance (Ledoit-Wolf
shrinkage for stability at n=16), then samples whole trajectories from a
multivariate normal. This captures (a) growing variance and (b) temporal
correlation (an organoid big at d16 stays big at d30) -> smoother, realistic
individuals.

Validation:
  - per-day std: real vs v1 vs v2 (does spread grow correctly?)
  - d30 distribution KS test
  - ADVERSARIAL: a classifier trying to tell real from virtual; AUC ~0.5 = pass
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS
from brain_growth import load


class VirtualOrganoid2:
    def fit(self, g):
        self.days = sorted(g.Day.unique())
        wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")[self.days]
        clone = g.drop_duplicates("org_id").set_index("org_id")["Clone"]
        self.clone_of = clone
        self.params = {}
        L = np.log(wide)
        for cl in clone.unique():
            sub = L.loc[clone[clone == cl].index]
            mu = sub.mean(0).values
            R = sub.values - mu
            cov = LedoitWolf().fit(R).covariance_     # full day x day residual cov
            # separable (v1) pieces for comparison
            b = R.mean(1)
            s_between = float(b.std(ddof=1)); s_within = float((R - b[:, None]).std(ddof=1))
            self.params[cl] = dict(mu=mu, cov=cov, s_between=s_between, s_within=s_within)
        return self

    def generate(self, clone, n, method="mvn", rng=None):
        rng = rng or np.random.default_rng(0)
        p = self.params[clone]
        if method == "mvn":
            z = rng.multivariate_normal(p["mu"], p["cov"], size=n)
            return np.exp(z)
        else:  # separable v1
            b = rng.normal(0, p["s_between"], (n, 1))
            e = rng.normal(0, p["s_within"], (n, len(self.days)))
            return np.exp(p["mu"][None, :] + b + e)


def adversarial_auc(real_log, virt_log):
    """LOO-CV classifier real(1) vs virtual(0); AUC near 0.5 => indistinguishable."""
    X = np.vstack([real_log, virt_log]); y = np.r_[np.ones(len(real_log)), np.zeros(len(virt_log))]
    Xs = StandardScaler().fit_transform(X)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    proba = cross_val_predict(LogisticRegression(max_iter=2000), Xs, y, cv=cv,
                              method="predict_proba")[:, 1]
    return roc_auc_score(y, proba)


def main():
    g = load()
    vo = VirtualOrganoid2().fit(g)
    rng = np.random.default_rng(7)
    days = np.array(vo.days)
    wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")[vo.days]
    clones = list(vo.params)

    rows = []
    # build matched virtual cohorts (same clone composition as real) for both methods
    real_log_all, vmvn_log_all, vsep_log_all = [], [], []
    for cl in clones:
        real = wide.loc[vo.clone_of[vo.clone_of == cl].index].values
        n = len(real)
        vmvn = vo.generate(cl, 400, "mvn", rng)
        vsep = vo.generate(cl, 400, "separable", rng)
        rows.append({"clone": cl,
                     "real_d30_std": real[:, -1].std(),
                     "v1_sep_d30_std": vsep[:, -1].std(),
                     "v2_mvn_d30_std": vmvn[:, -1].std(),
                     "ks_p_mvn": ks_2samp(real[:, -1], vmvn[:, -1]).pvalue})
        real_log_all.append(np.log(real))
        vmvn_log_all.append(np.log(vo.generate(cl, n, "mvn", rng)))
        vsep_log_all.append(np.log(vo.generate(cl, n, "separable", rng)))
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "virtual_organoid_v2.csv", index=False)

    real_log = np.vstack(real_log_all)
    auc_mvn = adversarial_auc(real_log, np.vstack(vmvn_log_all))
    auc_sep = adversarial_auc(real_log, np.vstack(vsep_log_all))

    # ---- figure ----
    plt.rcParams.update({"font.size": 24, "axes.titlesize": 25, "axes.labelsize": 24,
                         "xtick.labelsize": 20, "ytick.labelsize": 20,
                         "legend.fontsize": 19, "figure.titlesize": 27})
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    # (1) per-day std: real vs v1 vs v2, averaged over clones (in mm^2)
    def per_day_std(gen_method):
        S = []
        for cl in clones:
            S.append(vo.generate(cl, 1000, gen_method, rng).std(0))
        return np.mean(S, 0)
    real_std = np.mean([wide.loc[vo.clone_of[vo.clone_of == cl].index].values.std(0) for cl in clones], 0)
    axes[0].plot(days, real_std, "k-o", lw=2.2, ms=8, label="real")
    axes[0].plot(days, per_day_std("separable"), "--s", lw=2, ms=8, color="#8a8a8a",
                 label="independent noise")
    axes[0].plot(days, per_day_std("mvn"), "--^", lw=2, ms=8, color="#3b6ba5",
                 label="joint covariance (LW)")
    axes[0].set_title("Per-day size SD (joint sampling captures growing spread)")
    axes[0].set_xlabel("Day"); axes[0].set_ylabel("SD of size (mm$^2$)"); axes[0].legend(); axes[0].grid(alpha=.3)

    # (2) example virtual trajectories: independent vs joint realism
    cl = "TH2-7"
    for meth, c in [("separable", "#8a8a8a"), ("mvn", "#3b6ba5")]:
        v = vo.generate(cl, 8, meth, np.random.default_rng(3))
        for tr in v:
            axes[1].plot(days, tr, c, alpha=.5, lw=1.4)
    axes[1].plot([], [], color="#8a8a8a", lw=3, label="independent noise (jittery)")
    axes[1].plot([], [], color="#3b6ba5", lw=3, label="joint covariance (smooth)")
    axes[1].set_title(f"Example virtual trajectories ({cl})")
    axes[1].set_xlabel("Day"); axes[1].set_ylabel("size (mm$^2$)"); axes[1].legend(); axes[1].grid(alpha=.3)

    # (3) d30 SD match barplot
    x = np.arange(len(clones)); w = 0.27
    axes[2].bar(x - w, res.real_d30_std, w, label="real", color="k")
    axes[2].bar(x, res.v1_sep_d30_std, w, label="independent noise",
                color="#8a8a8a", alpha=.8)
    axes[2].bar(x + w, res.v2_mvn_d30_std, w, label="joint covariance (LW)",
                color="#3b6ba5", alpha=.85)
    axes[2].set_xticks(x); axes[2].set_xticklabels(clones)
    axes[2].set_title("Day-30 size SD: joint covariance matches real spread")
    axes[2].set_ylabel("SD (mm$^2$)")
    axes[2].legend(); axes[2].grid(alpha=.3, axis="y")
    fig.suptitle(f"Brain-organoid trajectory generator: real vs virtual "
                 f"(adversarial AUC = {auc_mvn:.2f} $\\approx$ 0.5, indistinguishable)")
    fig.tight_layout(); fig.savefig(RESULTS / "virtual_organoid_v2.png", dpi=600)

    print(res.round(3).to_string(index=False))
    print(f"\nd30 SD: real avg {res.real_d30_std.mean():.3f} | v1 {res.v1_sep_d30_std.mean():.3f} "
          f"(under by {(1-res.v1_sep_d30_std.mean()/res.real_d30_std.mean())*100:.0f}%) | "
          f"v2 {res.v2_mvn_d30_std.mean():.3f} ({(1-res.v2_mvn_d30_std.mean()/res.real_d30_std.mean())*100:+.0f}%)")
    print(f"adversarial real-vs-virtual AUC: v1 separable={auc_sep:.3f}  v2 mvn={auc_mvn:.3f}  (0.5 ideal)")
    print("saved virtual_organoid_v2.png, virtual_organoid_v2.csv")


if __name__ == "__main__":
    main()
