"""In-silico experiment design with the validated generative layer (new Figure).

Turns the Discussion's "outlook" into measured results:

(a) SAMPLE-SIZE PLANNING (power analysis). The brain-organoid generator (v2,
    day-30 dispersion error ~0%) simulates control vs treated cohorts under a
    20% size-regime effect. Two analysis strategies:
      * unanchored -- Mann-Whitney on the day-30 size (current practice);
      * regime-anchored ("borrowing strength") -- Mann-Whitney on the
        day-30 size DIVIDED BY the individual's own day-12 anchor scaled by
        the clone's relative-growth template. The anchor removes the dominant
        between-individual level variance, which the framework explains by
        its baseline term.
    Output: power-vs-n curves, minimal n at 80% power for each strategy, and
    the achieved wet-lab sample-size reduction; empirical type-I error of
    both statistics under the null.

(b) SEQUENTIAL REGIME UPDATING (online learning). A new cell line arrives with
    k dox/control replicate pairs (k = 1..5). Its regime is estimated either
    from its own data alone or shrunk toward the donor-line regime prior with
    the empirical-Bayes weight w = k*tau^2 / (k*tau^2 + sigma^2). Leave-one-
    line-out error vs k shows the closed loop (AIVO-Lab vision) landing:
    with 1 pair the prior dominates; with 5 pairs the line's own data.

Run:  cd scripts/analysis && python in_silico_design.py
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.covariance import LedoitWolf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, DATA

# ---------------- shared loaders (faithful to the original scripts) ----------------
BRAIN_CSV = DATA / "brainOrganoid" / "extracted" / "data" / "dataset_overview.csv"
SPH_CSV = DATA / "spheroid3D_features" / "Features_um.csv"
MULT = ["Volume", "Area", "EquivalentDiameter", "Perimeter"]
ADD = ["Sphericity", "Circularity", "Solidity", "Compactness", "Convexity",
       "FeretAspectRatio"]
FEATURES = MULT + ADD
TIMES = [24, 48, 96]
TREATED_EFFECT = np.log(0.8)                    # 20% size reduction (log space)


def load_brain():
    df = pd.read_csv(BRAIN_CSV)
    df["size_mm2"] = df["org_size_mikrometer2"] / 1e6
    g = df.groupby(["org_id", "Clone", "Day"], as_index=False)["size_mm2"].mean()
    wide = g.pivot_table(index="org_id", columns="Day", values="size_mm2")
    wide = wide[sorted(g.Day.unique())]
    clone = g.drop_duplicates("org_id").set_index("org_id")["Clone"]
    return wide, clone


def load_spheroid():
    df = pd.read_csv(SPH_CSV, sep=";", decimal=",").dropna(subset=["MaskName"])
    code = df["MaskName"].str.extract(r"^([ABC])(\+?)_(\d+)h_")
    df["model"] = code[0]
    df["treatment"] = np.where(code[1] == "+", "dox", "control")
    df["time_h"] = code[2].astype(int)
    return df


def group_mean(df, model, treat, t):
    return df[(df.model == model) & (df.treatment == treat) & (df.time_h == t)][FEATURES].mean()


def regime_of(df, model):
    """Work-space regime vector per timepoint: (3, 10)."""
    out = []
    for t in TIMES:
        c = group_mean(df, model, "control", t)
        d = group_mean(df, model, "dox", t)
        v = np.concatenate([np.log(d[MULT].values) - np.log(c[MULT].values),
                            d[ADD].values - c[ADD].values])
        out.append(v)
    return np.array(out)


def fit_v2(wide, ids):
    """Per-clone log-trajectory mean + Ledoit-Wolf residual covariance."""
    L = np.log(wide)
    params = {}
    for cl in ids.unique():
        sub = L.loc[ids[ids == cl].index]
        mu = sub.mean(0).values
        cov = LedoitWolf().fit(sub.values - mu).covariance_
        params[cl] = (mu, cov)
    return params


# ============================ (a) power analysis ============================
def power_analysis(wide, clone, rng, n_grid=(4, 6, 8, 10, 12, 16, 20, 24, 28, 32),
                   sims=1200):
    L = np.log(wide)
    anchor_idx = list(wide.columns).index(12)
    late_idx = list(wide.columns).index(30)
    out = []
    alpha_checks = []
    for cl in clone.unique():
        sub = L.loc[clone[clone == cl].index]
        mu = sub.mean(0).values
        cov = np.cov(sub.values.T)          # EMPIRICAL covariance: keeps the real
        # d12-d30 rank stability (0.42-0.71); Ledoit-Wolf shrinkage understates it
        # and would bias the anchored strategy pessimistically
        anchor_corr = float(np.corrcoef(sub.values.T)[anchor_idx, late_idx])
        peers = clone[(clone == cl)]
        fold_g = float((wide.loc[peers.index, 30] / wide.loc[peers.index, 12]).mean())
        for n in n_grid:
            p_un, p_an = [], []
            for _ in range(sims):
                zc = rng.multivariate_normal(mu, cov, size=n)
                zt = rng.multivariate_normal(mu, cov, size=n)
                sc, st = np.exp(zc), np.exp(zt)
                st[:, anchor_idx + 1:] *= np.exp(TREATED_EFFECT)
                p_un.append(mannwhitneyu(sc[:, late_idx], st[:, late_idx]).pvalue)
                rc = sc[:, late_idx] / (sc[:, anchor_idx] * fold_g)
                rt = st[:, late_idx] / (st[:, anchor_idx] * fold_g)
                p_an.append(mannwhitneyu(rc, rt).pvalue)
            out.append({"clone": cl, "n": n, "power_unanchored": np.mean(np.array(p_un) < .05),
                        "power_anchored": np.mean(np.array(p_an) < .05)})
        # empirical type-I error at n=12 under the null (control vs control)
        p_un0, p_an0 = [], []
        for _ in range(sims):
            z1 = rng.multivariate_normal(mu, cov, size=12)
            z2 = rng.multivariate_normal(mu, cov, size=12)
            s1, s2 = np.exp(z1), np.exp(z2)
            p_un0.append(mannwhitneyu(s1[:, late_idx], s2[:, late_idx]).pvalue)
            r1 = s1[:, late_idx] / (s1[:, anchor_idx] * fold_g)
            r2 = s2[:, late_idx] / (s2[:, anchor_idx] * fold_g)
            p_an0.append(mannwhitneyu(r1, r2).pvalue)
        alpha_checks.append({"clone": cl, "anchor_end_corr": anchor_corr,
                             "alpha_unanchored": np.mean(np.array(p_un0) < .05),
                             "alpha_anchored": np.mean(np.array(p_an0) < .05)})
    return pd.DataFrame(out), pd.DataFrame(alpha_checks)


def minimal_n(pow_df, target=.8, n_max=32):
    """Smallest n reaching the target power; '>n_max' is recorded as n_max+2
    (conservative) so group means are not biased by silently dropping clones."""
    rows = []
    for cl in pow_df.clone.unique():
        sub = pow_df[pow_df.clone == cl].sort_values("n")
        n_un = sub.loc[sub.power_unanchored >= target, "n"]
        n_an = sub.loc[sub.power_anchored >= target, "n"]
        rows.append({"clone": cl,
                     "n_unanchored": int(n_un.iloc[0]) if len(n_un) else n_max + 2,
                     "n_anchored": int(n_an.iloc[0]) if len(n_an) else n_max + 2})
    return pd.DataFrame(rows)


def analytic_prediction(wide, clone, ntab):
    """The anchored statistic is, in log space, a fold-change from baseline:
    division by the clone template is a within-clone constant and cannot alter
    a two-group ranking. Its variance reduction is therefore given ANALYTICALLY
    by Var(log Y30 - log Y12) = s30^2 + s12^2 - 2 r s30 s12, and minimal n
    scales with that variance. This function computes the analytic prediction
    per clone; the simulation (minimal_n) must agree with it -- that agreement,
    not the Monte Carlo itself, is the point."""
    L = np.log(wide)
    a_i = list(wide.columns).index(12)
    l_i = list(wide.columns).index(30)
    rows = []
    for _, r in ntab.iterrows():
        sub = L.loc[clone[clone == r.clone].index]
        s30 = float(sub.values[:, l_i].std())
        s12 = float(sub.values[:, a_i].std())
        rho = float(np.corrcoef(sub.values.T)[a_i, l_i])
        var_u = s30 ** 2
        var_a = s30 ** 2 + s12 ** 2 - 2 * rho * s30 * s12
        ratio = var_a / var_u
        rows.append({"clone": r.clone, "sigma30": s30, "sigma12": s12, "rho": rho,
                     "var_ratio": ratio,
                     "n_unanchored_sim": int(r.n_unanchored),
                     "n_anchored_sim": int(r.n_anchored),
                     "n_anchored_analytic": float(r.n_unanchored * ratio),
                     "saving_sim_pct": 100 * (1 - r.n_anchored / r.n_unanchored)
                     if r.n_unanchored else 0.0,
                     "saving_analytic_pct": 100 * (1 - ratio)})
    return pd.DataFrame(rows)


# ==================== (b) sequential regime updating (EB) ====================
def sequential_updating(df, rng, n_sub=200, k_grid=(1, 2, 3)):
    lines = sorted(df.model.unique())
    regimes = {m: regime_of(df, m) for m in lines}
    # sigma^2 of a SINGLE-pair regime estimate, pooled over donors
    sq = []
    for m in lines:
        c5 = df[(df.model == m) & (df.treatment == "control")]
        d5 = df[(df.model == m) & (df.treatment == "dox")]
        for t_i, t in enumerate(TIMES):
            cm = group_mean(df, m, "control", t)
            dm = group_mean(df, m, "dox", t)
            for _, di in d5[d5.time_h == t].iterrows():
                for _, ci in c5[c5.time_h == t].iterrows():
                    v = np.concatenate([np.log(di[MULT].astype(float).values)
                                        - np.log(ci[MULT].astype(float).values),
                                        di[ADD].astype(float).values
                                        - ci[ADD].astype(float).values])
                    sq.append(v - regimes[m][t_i])
    sigma2_1 = float(np.mean(np.var(np.array(sq), axis=0)))     # pooled scalar
    # tau^2 via LEAVE-ONE-OUT among donors: how far one line's regime sits from
    # the other lines' pooled regime -- exactly the quantity that matters when
    # the prior is applied to a held-out line (with 2 donors this is simply
    # their squared difference / 2, a conservative over-estimate)
    diffs = []
    for m in lines:
        others = [r for m2, r in regimes.items() if m2 != m]
        diffs.append(np.mean((regimes[m] - np.mean(others, axis=0)) ** 2))
    tau2 = float(np.mean(diffs))
    rows = []
    for held in lines:
        donors = [m for m in lines if m != held]
        prior = np.mean([regimes[m] for m in donors], axis=0)   # (3, 10)
        # actual treated state and own baseline of the held line
        base = {t: group_mean(df, held, "control", t) for t in TIMES}
        actual = {t: group_mean(df, held, "dox", t) for t in TIMES}

        def mape_of(R):
            errs = []
            for t_i, t in enumerate(TIMES):
                pred = base[t].copy()
                pred[MULT] = np.exp(np.log(pred[MULT].values) + R[t_i][:len(MULT)])
                pred[ADD] = pred[ADD].values + R[t_i][len(MULT):]
                act = actual[t]
                errs.append(np.mean(np.abs(pred[FEATURES].values - act[FEATURES].values)
                                    / np.abs(act[FEATURES].values)) * 100)
            return float(np.median(errs))

        # DISJOINT split: k pairs train the regime, the REMAINING pairs define
        # the validation target -- no shared data between estimate and target
        d5 = df[(df.model == held) & (df.treatment == "dox")]
        c5 = df[(df.model == held) & (df.treatment == "control")]
        for k in k_grid:
            kv = 5 - k                                   # validation replicates
            w = k * tau2 / (k * tau2 + sigma2_1)
            err_shrunk, err_own, err_prior = [], [], []
            for _ in range(n_sub):
                perm_d = rng.permutation(5)
                perm_c = rng.permutation(5)
                tr_d, va_d = perm_d[:k], perm_d[k:]
                tr_c, va_c = perm_c[:k], perm_c[k:]
                R_own = np.zeros((3, 10))
                valid_ok = True
                for t_i, t in enumerate(TIMES):
                    sub_d = d5[d5.time_h == t]
                    sub_c = c5[c5.time_h == t]
                    dm = sub_d.iloc[tr_d][FEATURES].astype(float).mean()
                    cm = sub_c.iloc[tr_c][FEATURES].astype(float).mean()
                    R_own[t_i] = np.concatenate([np.log(dm[MULT].astype(float).values)
                                                 - np.log(cm[MULT].astype(float).values),
                                                 dm[ADD].astype(float).values
                                                 - cm[ADD].astype(float).values])
                for t_i, t in enumerate(TIMES):
                    sub_d = d5[d5.time_h == t]
                    sub_c = c5[c5.time_h == t]
                    # validation target: mean of the held-out replicates
                    dmv = sub_d.iloc[va_d][FEATURES].astype(float).mean()
                    cmv = sub_c.iloc[va_c][FEATURES].astype(float).mean()
                    base_v = cmv                         # treated/control share the well
                    act = dmv
                    for err_list, R in ((err_own, R_own),
                                        (err_shrunk, w * R_own + (1 - w) * prior),
                                        (err_prior, prior)):
                        pred = base_v.copy()
                        pred[MULT] = np.exp(np.log(pred[MULT].astype(float).values)
                                            + R[t_i][:len(MULT)])
                        pred[ADD] = pred[ADD].astype(float).values + R[t_i][len(MULT):]
                        err_list.append(np.mean(np.abs(pred[FEATURES].astype(float).values
                                                       - act[FEATURES].astype(float).values)
                                                / np.abs(act[FEATURES].astype(float).values)) * 100)
            rows.append({"held": held, "k": k, "strategy": "prior only",
                         "mape": float(np.median(err_prior))})
            rows.append({"held": held, "k": k, "strategy": "own data only",
                         "mape": float(np.median(err_own))})
            rows.append({"held": held, "k": k, "strategy": "EB-shrunk (prior + own)",
                         "mape": float(np.median(err_shrunk))})
    meta = pd.DataFrame([{"sigma2_single_pair": sigma2_1, "tau2_between_lines": tau2}])
    return pd.DataFrame(rows), meta


# ================================== main ==================================
def main():
    rng = np.random.default_rng(0)
    wide, clone = load_brain()
    print(f"brain organoids: {len(wide)} | clones: {sorted(clone.unique())}")

    pow_df, alpha = power_analysis(wide, clone, rng)
    ntab = minimal_n(pow_df)
    ana = analytic_prediction(wide, clone, ntab)
    pow_df.to_csv(RESULTS / "insilico_power_curves.csv", index=False)
    ntab.to_csv(RESULTS / "insilico_minimal_n.csv", index=False)
    alpha.to_csv(RESULTS / "insilico_typeI.csv", index=False)
    ana.to_csv(RESULTS / "insilico_analytic.csv", index=False)
    print("\nminimal n for 80% power (20% effect):")
    print(ntab.to_string(index=False))
    mean_un = ntab.n_unanchored.mean()
    mean_an = ntab.n_anchored.mean()
    reduction = (1 - mean_an / mean_un) * 100
    print(f"mean n: unanchored {mean_un:.1f} vs anchored {mean_an:.1f} "
          f"-> {reduction:.0f}% wet-lab sample reduction "
          f"(analytic prediction: {ana.saving_analytic_pct.mean():.0f}%)")
    print("type-I error check:", alpha.round(3).to_dict("records"))
    print(ana.round(3).to_string(index=False))

    seq, seqmeta = sequential_updating(load_spheroid(), rng)
    seq.to_csv(RESULTS / "insilico_sequential_updating.csv", index=False)
    print("\nsequential updating (median over held lines)::")
    print(seq.groupby(["strategy", "k"]).mape.median().round(1).unstack(0).to_string())
    print("EB meta:", seqmeta.round(4).to_dict("records"))

    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    # ---- panels (letters are added by compose_figures.py) ----
    # panel: power curves
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ns = sorted(pow_df.n.unique())
    mean_u = pow_df.groupby("n").power_unanchored.mean()
    mean_a = pow_df.groupby("n").power_anchored.mean()
    for cl in pow_df.clone.unique():
        sub = pow_df[pow_df.clone == cl].sort_values("n")
        ax.plot(sub.n, sub.power_unanchored, color="tab:red", alpha=.25, lw=.8)
        ax.plot(sub.n, sub.power_anchored, color="tab:green", alpha=.25, lw=.8)
    ax.plot(ns, mean_u.values, "r-o", ms=5, lw=2, label="unanchored (day-30 size)")
    ax.plot(ns, mean_a.values, "g-s", ms=5, lw=2,
            label="baseline-anchored (fold-change from day 12)")
    ax.axhline(.8, color="0.4", ls=":", lw=1)
    ax.text(ns[0], .815, "power = 0.8", fontsize=8, color="0.4")
    ax.axhline(.05, color="0.6", ls="--", lw=.8)
    ax.text(ns[0], .065, "type-I = 0.05", fontsize=11, color="0.6")
    ax.set_xlabel("organoids per group (n)")
    ax.set_ylabel("empirical power (detect 20% effect)")
    ax.set_title("In-silico power analysis: anchoring absorbs\n"
                 "between-individual variance → fewer organoids needed")
    ax.legend(loc="lower right"); ax.grid(alpha=.3)
    for j, r in enumerate(ntab.itertuples()):
        if r.n_unanchored == r.n_anchored:
            continue                       # no reduction to annotate (TH2-7)
        y = .34 - .05 * j                  # stagger arrows so they don't overlap
        ax.annotate("", xy=(r.n_anchored, y), xytext=(r.n_unanchored, y),
                    arrowprops=dict(arrowstyle="<->", color="0.3", lw=.8))
        ax.text((r.n_anchored + r.n_unanchored) / 2, y + .012, r.clone,
                fontsize=7, color="0.3", ha="center")
    fig.tight_layout()
    fig.savefig(RESULTS / "design_power.png", dpi=600)
    plt.close(fig)

    # panel: analytic variance prediction vs simulation
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    x = np.arange(len(ana))
    ax.bar(x - .2, ana.n_anchored_sim, .4, color="tab:green",
           label="simulated minimal n")
    ax.bar(x + .2, ana.n_anchored_analytic, .4, color="0.55",
           label=r"analytic: $n\cdot\mathrm{Var}(\Delta\log)/\mathrm{Var}(\log Y_{30})$")
    for xi, v in zip(x - .2, ana.n_anchored_sim):
        ax.text(xi, v + .5, f"{int(v)}", ha="center", fontsize=9)
    ax.set_xticks(x, ana.clone)
    ax.set_xlabel("clone")
    ax.set_ylabel("minimal n (anchored)")
    ax.set_title("The anchored statistic is a baseline fold-change:\n"
                 "simulation matches the analytic variance prediction")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "design_analytic.png", dpi=600)
    plt.close(fig)

    # panel: sequential updating
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    styles = {"prior only": dict(color="0.4", ls=":", lw=1.5),
              "own data only": dict(color="tab:red", marker="o", lw=2),
              "EB-shrunk (prior + own)": dict(color="tab:green", marker="s", lw=2)}
    for strat, st in styles.items():
        med = seq[seq.strategy == strat].groupby("k").mape.median()
        ax.plot(med.index, med.values, label=strat, **st)

    # null reference: ignore drug
    df = load_spheroid()
    errs = []
    for held in sorted(df.model.unique()):
        for t in TIMES:
            base = group_mean(df, held, "control", t)
            act = group_mean(df, held, "dox", t)
            errs.append(np.mean(np.abs(base[FEATURES].values - act[FEATURES].values)
                                / np.abs(act[FEATURES].values)) * 100)
    ax.axhline(np.median(errs), color="tab:blue", ls="--", lw=1.2,
               label="null (ignore drug)")
    ax.set_xlabel("replicate pairs k observed for a new line")
    ax.set_ylabel("median feature-vector MAPE (%)")
    ax.set_title("Sequential regime updating: the prior carries early,\n"
                 "the line's own data takes over (empirical-Bayes shrinkage)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "design_seq.png", dpi=600)
    plt.close(fig)

    print("\nsaved design_power.png, design_analytic.png, design_seq.png, insilico_*.csv")


if __name__ == "__main__":
    main()
