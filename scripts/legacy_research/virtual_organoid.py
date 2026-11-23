"""Unified regime-aware 'virtual organoid' prototype on the 3D spheroid data.

Framework (same abstraction as brain_regime_model, generalized to many features
and to drug as the regime):

    state(line, treatment, time) = baseline(line, time)  (X)  regime(treatment, time)

  - baseline   = control-group feature vector for that line & time
  - regime     = the drug's effect, learned as a transferable modifier:
                   * multiplicative (log fold-change) for SIZE features
                   * additive (delta) for SHAPE features
  - a "virtual organoid" = the generated feature vector for any (line, treat, time)

Key test of the virtual-organoid claim: predict the drug response of a cell line
the drug-modifier was NOT trained on (leave-one-cell-line-out). If a shared drug
regime transfers, we can forecast an unseen line's treated morphology from its
control morphology alone.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, MODEL_CELLLINE
from spheroid3d_morpho import load

MULT = ["Volume", "Area", "EquivalentDiameter", "Perimeter"]            # log space
ADD = ["Sphericity", "Circularity", "Solidity", "Compactness",
       "Convexity", "FeretAspectRatio"]                                 # linear
FEATURES = MULT + ADD
TIMES = [24, 48, 96]


def group_mean(df, model, treat, t):
    return df[(df.model == model) & (df.treatment == treat) & (df.time_h == t)][FEATURES].mean()


def learn_regime(df, lines, time_pooled=False):
    """Drug modifier from the given lines. Returns dict feature-> (per-time array or scalar)."""
    mod = {}
    for f in FEATURES:
        per_t = []
        for t in TIMES:
            vals = []
            for m in lines:
                c = group_mean(df, m, "control", t)[f]
                d = group_mean(df, m, "dox", t)[f]
                vals.append(np.log(d) - np.log(c) if f in MULT else d - c)
            per_t.append(np.mean(vals))
        mod[f] = np.mean(per_t) if time_pooled else np.array(per_t)
    return mod


def apply_regime(baseline_vec, mod, ti):
    out = {}
    for f in FEATURES:
        m = mod[f] if np.isscalar(mod[f]) else mod[f][ti]
        out[f] = np.exp(np.log(baseline_vec[f]) + m) if f in MULT else baseline_vec[f] + m
    return pd.Series(out)


def mape(pred, actual):
    return np.mean(np.abs(pred.values - actual.values) / np.abs(actual.values)) * 100


def main():
    df = load()
    lines = sorted(df.model.unique())

    # ---- leave-one-cell-line-out transfer test ----
    rows = []
    for held in lines:
        others = [m for m in lines if m != held]
        mod_tr = learn_regime(df, others, time_pooled=False)
        mod_pool = learn_regime(df, others, time_pooled=True)
        for ti, t in enumerate(TIMES):
            ctrl = group_mean(df, held, "control", t)
            actual_dox = group_mean(df, held, "dox", t)
            pred_tr = apply_regime(ctrl, mod_tr, ti)
            pred_pool = apply_regime(ctrl, mod_pool, ti)
            rows.append({
                "line": MODEL_CELLLINE[held].split()[0], "time_h": t,
                "null_mape": mape(ctrl, actual_dox),               # ignore drug
                "regime_timeres_mape": mape(pred_tr, actual_dox),  # shared, per-time
                "regime_pooled_mape": mape(pred_pool, actual_dox), # shared, time-pooled
            })
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "virtual_organoid_transfer.csv", index=False)

    summ = res.groupby("time_h")[["null_mape", "regime_timeres_mape", "regime_pooled_mape"]].median()

    # ---- figure 1: transfer error by time ----
    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(TIMES)); w = 0.27
    ax.bar(x - w, summ["null_mape"], w, label="null (ignore drug)")
    ax.bar(x, summ["regime_timeres_mape"], w, label="regime: shared drug, per-time")
    ax.bar(x + w, summ["regime_pooled_mape"], w, label="regime: shared drug, time-pooled")
    ax.set_xticks(x); ax.set_xticklabels([f"{t}h" for t in TIMES])
    ax.set_xlabel("timepoint"); ax.set_ylabel("median feature-vector MAPE (%)")
    ax.set_title("Virtual organoid: predict an UNSEEN line's drug response\n"
                 "(leave-one-cell-line-out; lower = transferable drug regime)")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(RESULTS / "virtual_organoid_transfer.png", dpi=600)

    # ---- figure 2: virtual-organoid card for held-out line at 96h ----
    held = "B"  # A375
    others = [m for m in lines if m != held]
    mod_tr = learn_regime(df, others, time_pooled=False)
    t, ti = 96, 2
    ctrl = group_mean(df, held, "control", t)
    actual = group_mean(df, held, "dox", t)
    pred = apply_regime(ctrl, mod_tr, ti)
    # express as fraction of control (so all features comparable on one axis)
    frac_actual = actual / ctrl
    frac_pred = pred / ctrl
    fig, ax = plt.subplots(figsize=(11, 5))
    xx = np.arange(len(FEATURES))
    ax.axhline(1.0, color="k", lw=.8, ls=":")
    ax.bar(xx - 0.2, frac_actual.values, 0.4, label="actual dox / control", color="tab:red", alpha=.8)
    ax.bar(xx + 0.2, frac_pred.values, 0.4, label="predicted dox / control (regime from other lines)",
           color="tab:green", alpha=.8)
    ax.set_xticks(xx); ax.set_xticklabels(FEATURES, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("feature value / control")
    ax.set_title(f"Virtual {MODEL_CELLLINE[held]} at {t}h under doxorubicin\n"
                 f"(predicted using ONLY its control + drug regime from the other 2 lines)")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(RESULTS / "virtual_organoid_card.png", dpi=600)

    print("median feature-vector MAPE for predicting an UNSEEN line's dox response:")
    print(summ.round(1).to_string())
    print("\noverall medians:")
    print(res[["null_mape", "regime_timeres_mape", "regime_pooled_mape"]].median().round(1).to_string())
    print("saved virtual_organoid_transfer.png, virtual_organoid_card.png, virtual_organoid_transfer.csv")


if __name__ == "__main__":
    main()
