"""HTML report builder for biologists (run_analysis.py backend).

Produces a single self-contained HTML file (figures embedded as base64 PNGs, no
external JS/CSS) covering: dataset summary, QC findings, per-condition
trajectories, regime/transfer effects, dose response, and virtual-organoid
samples with uncertainty bands.

Run:  python run_analysis.py --input my_features.csv --output report_dir
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
try:
    from scipy.optimize import OptimizeWarning
    warnings.filterwarnings("ignore", category=OptimizeWarning)
except ImportError:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dataset import OrganoidDataset
from .dose import DoseResponseModel
from .generator import VirtualOrganoidGenerator
from .regime import RegimeModel, group_template_forecast

_CSS = """body{font-family:'Segoe UI',Arial,sans-serif;margin:0;background:#f5f7fa;color:#223}
header{background:#1f3b5c;color:#fff;padding:22px 36px}
header h1{margin:0;font-size:22px} header p{margin:4px 0 0;opacity:.8;font-size:13px}
section{background:#fff;margin:18px 36px;padding:18px 24px;border-radius:8px;
        box-shadow:0 1px 3px rgba(0,0,0,.08)}
h2{font-size:17px;color:#1f3b5c;margin:4px 0 10px}
table{border-collapse:collapse;font-size:13px;width:100%}
th,td{border:1px solid #d5dce4;padding:5px 9px;text-align:left}
th{background:#eef3f8}
.err{color:#b00020;font-weight:600}.warn{color:#b26a00;font-weight:600}
img{max-width:100%;height:auto;margin:8px 0;border:1px solid #e2e6ea;border-radius:4px}
code{background:#eef3f8;padding:1px 5px;border-radius:3px;font-size:12px}
.note{color:#667;font-size:12px}"""


def _fig64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _qc_table(rep) -> str:
    df = rep.to_dataframe()
    if df.empty:
        return "<p>No QC issues.</p>"
    rows = "".join(
        f"<tr><td class='{r.level if r.level in ('error','warning') else ''}'>{r.level}</td>"
        f"<td>{r.code}</td><td>{r.message}</td><td>{r.detail}</td></tr>"
        for r in rep.items)
    return (f"<table><tr><th>level</th><th>code</th><th>message</th><th>detail</th></tr>"
            f"{rows}</table>")


def _overview(ds: OrganoidDataset) -> str:
    s = ds.summary()
    rows = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in s.items()
                   if k not in ("size_features", "shape_features"))
    rows += (f"<tr><th>size features (log space)</th><td>{s['size_features']}</td></tr>"
             f"<tr><th>shape features (additive)</th><td>{s['shape_features']}</td></tr>")
    return f"<table>{rows}</table>"


def _plot_trajectories(ds: OrganoidDataset) -> str:
    feats = (ds.size_features + ds.shape_features)[:4] or ds.features[:4]
    if ds.mode == "longitudinal":
        fig, axes = plt.subplots(1, len(feats), figsize=(4.2 * len(feats), 3.6))
        axes = np.atleast_1d(axes)
        conds = ds.conditions
        cmap = plt.cm.tab10(np.linspace(0, 1, max(len(conds), 1)))
        for ax, f in zip(axes, feats):
            for k, cond in enumerate(conds):
                for oid, sub in ds.df[ds.df[ds.condition_col] == cond].groupby(ds.id_col):
                    sub = sub.sort_values(ds.time_col)
                    ax.plot(sub[ds.time_col], sub[f], color=cmap[k], alpha=.25, lw=.8)
                m = ds.df[ds.df[ds.condition_col] == cond].groupby(ds.time_col)[f].mean()
                ax.plot(m.index, m.values, color=cmap[k], lw=2.4, label=cond)
            ax.set_title(f, fontsize=11)
            ax.set_xlabel(ds.time_col)
            ax.grid(alpha=.3)
        axes[0].set_ylabel("feature value")
        axes[0].legend(fontsize=8)
        fig.suptitle("Individual trajectories (thin) and group means (bold)", fontsize=12)
        fig.tight_layout()
        return _fig64(fig)
    # cross-sectional: mean +- sem per condition/treatment
    fig, axes = plt.subplots(1, len(feats), figsize=(4.2 * len(feats), 3.6))
    axes = np.atleast_1d(axes)
    palette = plt.cm.tab10(np.linspace(0, 1, max(len(ds.conditions), 1)))
    for ax, f in zip(axes, feats):
        for k, cond in enumerate(ds.conditions):
            for tr, ls in zip(ds.treatments, ["-", "--"]):
                sub = ds.df[(ds.df[ds.condition_col] == cond) & (ds.df[ds.treatment_col] == tr)]
                g = sub.groupby(ds.time_col)[f].agg(["mean", "sem"])
                ax.errorbar(g.index, g["mean"], yerr=g["sem"], fmt="o-",
                            color=palette[k], ls=ls, capsize=3,
                            label=f"{cond} {tr}" if f == feats[0] else None)
        ax.set_title(f, fontsize=11)
        ax.set_xlabel(ds.time_col)
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Group means ± SEM (solid = control, dashed = treated)", fontsize=12)
    fig.tight_layout()
    return _fig64(fig)


def _regime_section(ds: OrganoidDataset, regime: RegimeModel) -> tuple[str, str]:
    tr = next(iter(regime.regime_pooled_), None)
    if tr is None:
        return "", ""
    try:
        table = regime.transfer_table()
    except Exception:
        table = pd.DataFrame()
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(table):
        summ = table.groupby("time")[["null_mape", "regime_timeres_mape",
                                      "regime_pooled_mape"]].median()
        x = np.arange(len(summ))
        w = .27
        ax.bar(x - w, summ.null_mape, w, label="null (ignore treatment)")
        ax.bar(x, summ.regime_timeres_mape, w, label="regime (per-time)")
        ax.bar(x + w, summ.regime_pooled_mape, w, label="regime (pooled)")
        ax.set_xticks(x, [str(t) for t in summ.index])
        for i, t in enumerate(summ.index):
            for off, v in ((-w, summ.null_mape.iloc[i]), (0, summ.regime_timeres_mape.iloc[i]),
                           (w, summ.regime_pooled_mape.iloc[i])):
                ax.text(i + off, v + .3, f"{v:.1f}", ha="center", fontsize=8)
        ax.set_ylabel("median feature-vector MAPE (%)")
        ax.set_title(f"Cross-system transfer of the '{tr}' regime "
                     "(leave-one-condition-out)")
        ax.legend(fontsize=8)
        ax.grid(alpha=.3, axis="y")
        fig.tight_layout()
        img = _fig64(fig)
        tbl_html = table.round(1).to_html(index=False, classes="t")
    else:
        img, tbl_html = "", "<p>No treated group found to learn a regime from.</p>"
    return img, tbl_html


def _dose_section(ds: OrganoidDataset, dose: DoseResponseModel) -> str:
    try:
        ph = dose.pharmacology()
        doses = [d for d in dose.doses_ if d > 0]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        dd = np.linspace(0, max(doses) * 1.25, 200)
        cmap = plt.cm.Blues(np.linspace(.45, .85, len(dose.times_)))
        for k, t in enumerate(dose.times_[::max(1, len(dose.times_) // 4)][:4]):
            e = [dose.effect_.loc[d, t] if d in dose.effect_.index else np.nan
                 for d in sorted(dose.effect_.index)]
            a1.plot(sorted(dose.effect_.index), 100 * (1 - np.exp(e)), "o",
                    color=cmap[k], label=f"t={t}")
        # predicted curves at the same chosen times
        for k, t in enumerate(dose.times_[::max(1, len(dose.times_) // 4)][:4]):
            eff = [_interp_for_plot(dose, d, t) for d in dd]
            a1.plot(dd, 100 * (1 - np.exp(np.array(eff))), color=cmap[k], lw=2)
        a1.set_xlabel("dose"); a1.set_ylabel("suppression vs control (%)")
        a1.set_title("Dose-response (points = observed, lines = log-dose interp)")
        a1.legend(fontsize=8); a1.grid(alpha=.3)
        hi = ph.get("Emax_hi")
        a2.plot(ph.index, 100 * (1 - np.exp(-ph["Emax"].fillna(0))), "ro-", label="Emax")
        if hi is not None:
            a2.fill_between(ph.index, 100 * (1 - np.exp(-ph["Emax_hi"].fillna(3))),
                            100 * (1 - np.exp(-ph["Emax_lo"].fillna(0))),
                            alpha=.2, color="r", label="95% bootstrap CI")
        a2.set_xlabel("time"); a2.set_ylabel("max suppression Emax (%)")
        a2.set_title("Pharmacology over time"); a2.legend(fontsize=8); a2.grid(alpha=.3)
        fig.tight_layout()
        img = _fig64(fig)
        tbl = ph.round(3).to_html(classes="t")
        note = ("<p class='note'>Hill parameters are descriptive: with fewer than 3 "
                "nonzero doses the Hill slope is not identified. Predictions use the "
                "saturating log-dose interpolator.</p>")
        return f"<img src='data:image/png;base64,{img}'/>" + tbl + note
    except Exception as e:
        return f"<p class='warn'>dose-response analysis skipped: {e}</p>"


def _interp_for_plot(dose, d, t):
    from .dose import _interp_effect
    nz = [x for x in dose.doses_ if x > 0]
    return _interp_effect(d, nz, dose.effect_.loc[nz, t].values.astype(float))


def _forecast_section(ds: OrganoidDataset, gen: VirtualOrganoidGenerator) -> str:
    if ds.mode != "longitudinal":
        return ("<p class='note'>Cross-sectional data: virtual individuals are sampled per "
                "(condition, treatment, time) with <code>generate_group()</code> (see README).</p>")
    days = gen.wide_.columns
    anchor = days[len(days) // 2 - 1] if len(days) > 4 else days[1]
    late = [d for d in days if d > anchor]
    if not late:
        return ""
    cond = ds.conditions[0]
    try:
        templ = group_template_forecast(gen.wide_, gen.groups_, anchor, late)
        fig, ax = plt.subplots(figsize=(8, 4.4))
        sub = gen.wide_[gen.groups_ == cond]
        for oid in sub.index[:40]:
            ax.plot(days, gen.wide_.loc[oid], color="0.6", alpha=.4, lw=.7)
        band = np.percentile(templ.loc[gen.groups_ == cond].values, [10, 90], axis=0)
        ax.fill_between(late, band[0], band[1], alpha=.25, color="tab:green",
                        label=f"forecast 10-90% band (anchor t={anchor:g})")
        ax.plot(late, templ.loc[gen.groups_ == cond].mean(), "g-", lw=2, label="mean forecast")
        ax.axvline(anchor, color="r", ls="--", lw=1)
        ax.set_xlabel(ds.time_col); ax.set_ylabel(gen.feature)
        ax.set_title(f"Mid-experiment forecast for '{cond}' (group-template regime)")
        ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.tight_layout()
        img = _fig64(fig)
        fid = gen.fidelity_report(n_gen=400)
        return f"<img src='data:image/png;base64,{img}'/>" + fid.round(3).to_html(classes="t")
    except Exception as e:
        return f"<p class='warn'>forecast skipped: {e}</p>"


def build_report(ds: OrganoidDataset, regime: RegimeModel | None = None,
                 dose: DoseResponseModel | None = None,
                 generator: VirtualOrganoidGenerator | None = None,
                 out_path: str | Path = "organotwin_report.html",
                 title: str | None = None) -> Path:
    title = title or f"OrganoTwin analysis report -- {ds.name}"
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title>"
             f"<style>{_CSS}</style></head><body><header><h1>{title}</h1>"
             f"<p>generated by OrganoTwin {__import__('virtual_organoid').__version__} · "
             f"virtual-organoid framework (baseline ⊗ regime)</p></header>"]
    def _section(title: str, body: str) -> str:
        _section.n += 1                      # sections are numbered as they are emitted
        return f"<section><h2>{_section.n} · {title}</h2>{body}</section>"
    _section.n = 0

    parts.append(_section("Dataset summary", _overview(ds)))
    parts.append(_section("Automatic QC", _qc_table(ds.qc()) +
                 "<p class='note'>QC rules encode known pitfalls: step-jump acquisition "
                 "artifacts, misaligned time grids, n&lt;5 power limits, non-positive size "
                 "features, duplicates.</p>"))
    parts.append(_section("Trajectories",
                 f"<img src='data:image/png;base64,{_plot_trajectories(ds)}'/>"))
    if regime is not None:
        img, tbl = _regime_section(ds, regime)
        parts.append(_section("Regime & cross-system transfer",
                     (f"<img src='data:image/png;base64,{img}'/>" if img else "") + tbl))
    if dose is not None:
        parts.append(_section("Dose response & pharmacology", _dose_section(ds, dose)))
    if generator is not None:
        parts.append(_section("Virtual organoids & mid-experiment forecast",
                     _forecast_section(ds, generator)))
    parts.append("<section><h2>How to cite / reproduce</h2><p class='note'>Framework: "
                 "state(system, intervention, t) = baseline(system, t) ⊗ regime(intervention, t). "
                 "Regimes are learned across systems and tested by leaving one system/dose out. "
                 "See the OrganoTwin README for the reproduction entry point.</p></section>")
    parts.append("</body></html>")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def main(argv=None) -> int:
    """Biologist entry point: CSV in -> QC -> analysis -> HTML report out."""
    import argparse
    ap = argparse.ArgumentParser(
        prog="organotwin-report",
        description="OrganoTwin: auto-QC + regime/dose/generation analysis -> HTML report")
    ap.add_argument("--input", "-i", required=True, help="feature CSV (long format)")
    ap.add_argument("--output", "-o", default="organotwin_report", help="output dir")
    ap.add_argument("--control", default="control",
                    help="treatment value meaning 'no intervention' (default: control)")
    ap.add_argument("--sep", default=None, help="CSV separator (auto if omitted)")
    ap.add_argument("--decimal", default=None, help="decimal mark (auto if omitted)")
    a = ap.parse_args(argv)

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    try:
        ds = OrganoidDataset.from_csv(a.input, sep=a.sep, decimal=a.decimal,
                                      name=Path(a.input).stem)
    except ValueError as e:
        print(f"\nSchema problem: {e}")
        print("Expected long-format columns: organoid_id, condition, treatment, time, "
              "<numeric features>.\nColumn aliases (org_id/Clone/time_h/Day/dose/...) are "
              "auto-detected; pass --sep/--decimal for non-standard CSVs, or map columns "
              "with pandas first. Try `python -c \"from virtual_organoid import load_bundled;"
              " print(load_bundled('brain'))\"` for a working example.")
        return 2
    # tolerate single-arm / no-treatment designs
    if ds.treatment_col is None or ds.df[ds.treatment_col].isna().all():
        ds.df["treatment"] = "culture"
        ds.treatment_col = "treatment"
    if ds.condition_col is None or ds.df[ds.condition_col].isna().all():
        ds.df["condition"] = "sample"
        ds.condition_col = "condition"
    print(ds)
    rep = ds.qc()
    print(rep)
    if not rep.ok:
        print("\nQC errors -- fix the input before modelling; report still generated.")

    regime = dose = gen = None
    treatments = ds.treatments
    n_doses = 0
    for t in treatments:
        s = str(t)
        if s.rstrip("nMmMµu").replace(".", "", 1).isdigit():
            n_doses += 1
    treated = [t for t in treatments if str(t) != str(a.control)]

    if len(treatments) >= 2 and not (n_doses == len(treatments) and n_doses >= 3):
        try:
            regime = RegimeModel().fit(ds, control_label=a.control)
            print(f"regime learned for: {list(regime.regime_pooled_)}")
        except Exception as e:
            print("regime fit skipped:", e)
    if n_doses >= 3:
        try:
            dose = DoseResponseModel(n_boot=200).fit(ds, dose_col=ds.treatment_col)
            print("dose-response fitted on", dose.doses_)
        except Exception as e:
            print("dose fit skipped:", e)
    try:
        gen = VirtualOrganoidGenerator()
        if ds.mode == "longitudinal":
            gen.fit_cohort(ds)
            gen.fit_continuous()
        else:
            gen.fit_groups(ds, control_label=a.control)
        print("generator ready (%s mode)" % gen.mode)
    except Exception as e:
        print("generator skipped:", e)

    out_html = build_report(ds, regime, dose, gen, out_path=out / "report.html")
    ds.qc().to_dataframe().to_csv(out / "qc_report.csv", index=False)
    ds.n_per_group().to_csv(out / "group_sizes.csv", index=False)
    print(f"\nreport -> {out_html}")
    return 0
