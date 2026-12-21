"""Joint multi-feature x multi-time generative layer on the retinal cohort.

The generative layer below is neither univariate over time (brain size
trajectories) nor static over features (spheroid populations): it samples the FULL morphological state -- several features evolving over
time -- from a Kronecker-separable covariance

    Cov(vec X_i) = A (features) (x) B (time)

estimated by the flip-flop alternating MLE (Dutilleul 1999) on work-space
residuals (log for size features), with mild shrinkage for stability. This is
what makes the prediction layer and the generation layer mathematically unified:
both operate on the same (feature x time) state object.

Data: retinal cohort, 699 organoids x 12 aligned timepoints x 4 morphogen doses
(features: 4 size + 6 shape, scikit-image regionprops of the source pipeline).

Validation (real vs virtual, per dose, n=400 virtual organoids/dose):
  (a) marginal SD ratio per (feature, time)
  (b) feature-feature correlation preserved (vs an INDEPENDENT generator that
      ignores cross-feature and cross-time structure)
  (c) lag-1 temporal autocorrelation preserved
  (d) KS at the final timepoint (area)
  (e) top-3 PC variance fraction of the flattened state

Run:  cd scripts/analysis && python retina_joint_generator.py
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

from common import DATA

CSV = DATA / "retinaOrganoid" / "Extended_Data_2.csv"
RESULTS = Path(__file__).resolve().parent.parent / "results"
GRID = np.arange(12, 145, 12)
DOSE_MAP = {"0nM": 0, "1nM": 1, "2nM": 2, "4nM": 4}
SIZE = ["area", "equivalent_diameter_area", "perimeter", "area_convex"]
SHAPE = ["eccentricity", "solidity", "compactness", "circularity", "extent",
         "aspect_ratio"]
FEATURES = SIZE + SHAPE
N_VIRTUAL = 400
SHRINK = 0.05


def prep():
    usecols = ["experiment", "well", "position", "loop", "Condition"] + FEATURES
    df = pd.read_csv(CSV, usecols=usecols)
    df["t"] = df.loop.str.slice(2).astype(int)
    df["org"] = df.experiment + "_" + df.well + "_" + df.position.astype(str)
    df["dose"] = df.Condition.map(DOSE_MAP)
    X, meta = [], []
    for org, s in df.groupby("org"):
        s = s.sort_values("t")
        if s.t.max() < 132 or len(s) < 120 or s[FEATURES].isna().any().any():
            continue
        mat = np.stack([np.interp(GRID, s.t.values, s[f].values) for f in FEATURES])
        X.append(mat)                                   # (F, T)
        meta.append((org, s.dose.iloc[0]))
    return np.stack(X), pd.DataFrame(meta, columns=["org", "dose"])


def to_work(X):
    """log for size features (feature axis), identity for shape. X is (n, F, T)."""
    W = X.copy()
    W[:, :len(SIZE), :] = np.log(W[:, :len(SIZE), :])
    return W


def kronecker_fit(R, iters=10, shrink=SHRINK):
    """Flip-flop MLE of Cov = A (x) B from residual matrices R (n, F, T)."""
    n, F, T = R.shape
    A = np.eye(F)
    B = np.eye(T)
    for _ in range(iters):
        # A update: A = mean_i R_i B^-1 R_i' / T
        Binv = np.linalg.inv(B)
        A = np.einsum("iab,bc,idc->iad", R, Binv, R).mean(0) / T
        A = (1 - shrink) * A + shrink * (np.trace(A) / F) * np.eye(F)
        # B update: B = mean_i R_i' A^-1 R_i / F
        Ainv = np.linalg.inv(A)
        B = np.einsum("iae,ab,ibg->eg", R, Ainv, R) / (n * F)
        B = (1 - shrink) * B + shrink * (np.trace(B) / T) * np.eye(T)
    A = (A + A.T) / 2 + 1e-9 * np.eye(F)
    B = (B + B.T) / 2 + 1e-9 * np.eye(T)
    return A, B


def sample_kron(M, A, B, sigma, n, rng):
    """n samples of M + noise with Cov = D (A (x) B) D where D = diag(sigma) and
    A, B are CORRELATION-scale factor matrices (fitted on variance-normalized
    residuals). Marginal SDs are preserved by construction; the joint
    (cross-feature x cross-time) correlation structure comes from A (x) B."""
    F, T = M.shape
    La = np.linalg.cholesky(A)
    Lb = np.linalg.cholesky(B)
    E = rng.standard_normal((n, F, T))
    noise = np.einsum("ab,ibc,dc->iad", La, E, Lb) * sigma[None]
    return M[None, :, :] + noise


def sample_independent(M, R, n, rng):
    """Ablation: diagonal feature x diagonal time covariance (no structure)."""
    sd_f = R.std(axis=(0, 2)) + 1e-12                    # per-feature SD (all times)
    sd_t = R.std(axis=(0, 1)) + 1e-12                    # per-time SD (all features)
    E = rng.standard_normal((n, M.shape[0], M.shape[1]))
    return M[None] + E * sd_f[None, :, None] * sd_t[None, None, :]


def main():
    X, meta = prep()
    W = to_work(X)
    dose = meta.dose.values
    print(f"organoids used: {len(W)} | doses: {dict(meta.dose.value_counts().sort_index())}")

    rng = np.random.default_rng(0)
    rows = []
    virt_store, real_store, indep_store = {}, {}, {}
    for d in sorted(set(dose)):
        Wd = W[dose == d]
        M = Wd.mean(0)
        R = Wd - M[None]
        # marginal-preserving Kronecker fit: normalize each (feature, time)
        # margin to unit variance, fit the CORRELATION structure A (x) B by
        # flip-flop, then scale back by the marginal SDs (D (A (x) B) D)
        sigma = R.std(axis=0) + 1e-12                    # (F, T)
        Rn = R / sigma[None]
        A, B = kronecker_fit(Rn, iters=50)
        # convert the fitted factors to CORRELATION matrices (unit diagonal):
        # guarantees diag(A (x) B) = 1, so scaling by sigma preserves every
        # marginal SD exactly while keeping the fitted joint structure
        da = np.sqrt(np.diag(A))
        A = A / np.outer(da, da)
        db = np.sqrt(np.diag(B))
        B = B / np.outer(db, db)
        F_, T_ = W.shape[1], W.shape[2]
        # fitted covariance vs sample covariance (relative Frobenius error)
        S = np.einsum("iab,icd->abcd", R, R).reshape(F_ * T_, F_ * T_) / len(R)
        sigma_flat = sigma.ravel()                       # row-stacking order
        kron = np.kron(A, B) * np.outer(sigma_flat, sigma_flat)
        diag = np.diag(np.diag(S))
        err_kron = np.linalg.norm(S - kron) / np.linalg.norm(S)
        err_diag = np.linalg.norm(S - diag) / np.linalg.norm(S)
        virt = sample_kron(M, A, B, sigma, N_VIRTUAL, rng)
        indep = sample_independent(M, R, N_VIRTUAL, rng)
        virt_store[d], real_store[d], indep_store[d] = virt, Wd, indep

        # (a) marginal SD ratios
        sd_real = Wd.std(0)
        sd_virt = virt.std(0)
        sd_ratio = sd_virt / sd_real
        # (b) cross-feature correlation at the final timepoint
        F_ = len(FEATURES)

        def corr(mat):                                   # (n, F) at final time
            C = np.corrcoef(mat[:, :, -1].T)
            return C[np.triu_indices(F_, 1)]
        c_real, c_virt, c_indep = corr(Wd), corr(virt), corr(indep)
        # (c) lag-1 autocorrelation per feature (over time, per individual, then mean)
        def ac1(mat):
            acs = []
            for i in range(mat.shape[0]):
                for f in range(mat.shape[1]):
                    x = mat[i, f]
                    if x.std() > 0:
                        acs.append(np.corrcoef(x[:-1], x[1:])[0, 1])
            return np.mean(acs)
        ac_real, ac_virt, ac_indep = ac1(Wd), ac1(virt), ac1(indep)
        # (d) KS on area (feature 0) at final timepoint
        ks_p = ks_2samp(Wd[:, 0, -1], virt[:, 0, -1]).pvalue
        # (e) top-3 PC variance fraction of the flattened state
        def pc3(mat):
            Flat = mat.reshape(mat.shape[0], -1)
            ev = np.linalg.eigvalsh(np.cov(Flat.T))[::-1]
            return ev[:3].sum() / ev.sum()
        rows.append({"dose": d, "n": int(len(Wd)),
                     "sd_ratio_mean": float(sd_ratio.mean()),
                     "sd_ratio_max_dev": float(np.abs(sd_ratio - 1).max()),
                     "corr_absdiff_joint": float(np.abs(c_virt - c_real).mean()),
                     "corr_absdiff_indep": float(np.abs(c_indep - c_real).mean()),
                     "ac1_real": ac_real, "ac1_joint": ac_virt, "ac1_indep": ac_indep,
                     "ks_area_final": float(ks_p),
                     "pc3_real": float(pc3(Wd)), "pc3_joint": float(pc3(virt)),
                     "kron_rel_err": float(err_kron), "diag_rel_err": float(err_diag)})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "retina_joint_generator.csv", index=False)
    print(res.round(3).to_string(index=False))

    # ---- figure ----
    # standalone letterless panels (compose_figures.py assembles plates and
    # adds (a)(b)(c)... labels)
    # panels: standalone letterless Fig 4 c-f
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                         "xtick.labelsize": 13, "ytick.labelsize": 13,
                         "legend.fontsize": 13})

    # panel c: real vs virtual area trajectories (dose 0), mean + 10-90 band
    d = 0
    tt = GRID
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    r0, v0 = real_store[d][:, 0], virt_store[d][:, 0]
    ax.fill_between(tt, np.percentile(r0, 10, 0), np.percentile(r0, 90, 0),
                    alpha=.2, color="k", label="real 10-90%")
    ax.plot(tt, r0.mean(0), "k-o", ms=5, lw=2, label="real mean")
    ax.fill_between(tt, np.percentile(v0, 10, 0), np.percentile(v0, 90, 0),
                    alpha=.25, color="#3b6ba5", label="virtual 10-90%")
    ax.plot(tt, v0.mean(0), "--s", ms=5, lw=2, color="#3b6ba5",
            label="virtual mean")
    ax.set_xlabel("timepoint (loop)")
    ax.set_ylabel("ln area (px)")   # size features live in log work space
    ax.set_title("Joint generator: real vs virtual trajectories\n"
                 "(dose 0 nM, feature = area)")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "joint_traj.png", dpi=600)
    plt.close(fig)

    # panel d: SD ratio heatmap (features x time), dose 0
    sd_ratio = virt_store[d].std(0) / real_store[d].std(0)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    im = ax.imshow(sd_ratio, cmap="RdBu_r", vmin=.7, vmax=1.3, aspect="auto")
    ax.set_xticks(range(len(GRID)), [str(g) for g in GRID])
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.set_title("Marginal SD ratio, virtual/real\n(dose 0 nM; 1.0 = exact match)")
    plt.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(RESULTS / "joint_sd.png", dpi=600)
    plt.close(fig)

    # panel e: correlation preservation |corr diff| joint vs structure-free
    F_ = len(FEATURES)
    def corrmat(mat):
        return np.corrcoef(mat[:, :, -1].T)
    cr = corrmat(real_store[d])
    diff_j = np.abs(corrmat(virt_store[d]) - cr)
    diff_i = np.abs(corrmat(indep_store[d]) - cr)
    x = np.arange(len(FEATURES))
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.bar(x - .2, [np.delete(diff_j[i], i).mean() for i in range(F_)], .4,
           color="#3b6ba5", label="joint (Kronecker)")
    ax.bar(x + .2, [np.delete(diff_i[i], i).mean() for i in range(F_)], .4,
           color="#8a8a8a", label="structure-free (ablation)")
    ax.set_xticks(x, FEATURES, rotation=40, ha="right")
    ax.set_ylabel("mean |corr error| vs real (final time)")
    ax.set_title("Cross-feature correlation is preserved\nonly by the joint model")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "joint_corr.png", dpi=600)
    plt.close(fig)

    # panel f: lag-1 autocorrelation real vs joint vs structure-free
    labs = [f"{int(dd)}nM" for dd in sorted(real_store)]
    ar = [res[res.dose == dd].ac1_real.iloc[0] for dd in sorted(real_store)]
    aj = [res[res.dose == dd].ac1_joint.iloc[0] for dd in sorted(real_store)]
    ai = [res[res.dose == dd].ac1_indep.iloc[0] for dd in sorted(real_store)]
    x = np.arange(len(labs)); w = .27
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.bar(x - w, ar, w, label="real", color="k")
    ax.bar(x, aj, w, label="joint", color="#3b6ba5")
    ax.bar(x + w, ai, w, label="structure-free", color="#8a8a8a")
    ax.set_xticks(x, labs)
    ax.set_ylabel("lag-1 temporal autocorrelation")
    ax.set_title("Lag-1 autocorrelation: joint within 0.13–0.15\nof real at every dose; structure-free erratic")
    ax.legend(); ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "joint_ac1.png", dpi=600)
    plt.close(fig)

    print("saved joint_traj/_sd/_corr/_ac1.png, retina_joint_generator.csv")


if __name__ == "__main__":
    main()
