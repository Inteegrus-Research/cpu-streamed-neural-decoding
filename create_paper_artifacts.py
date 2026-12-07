#!/usr/bin/env python3
"""Create eight publication-style figures and eight LaTeX tables for the NRD paper.

Run from the realtime-neural-decoder repository root:
  python scripts/create_paper_artifacts.py
or:
  python create_paper_artifacts.py --root /path/to/realtime-neural-decoder

Outputs:
  figures/paper_artifacts/figure_01...figure_08.{tif,png,pdf}
  tables/paper_artifacts/table_01...table_08.tex
  paper_artifacts_manifest.json, PAPER_ARTIFACTS_README.md, figure_includes.tex

This script does not train models, edit raw data, or make up missing results. It
searches known Phase 2/3-4/5/system-benchmark locations, records its sources, and
stops if the core benchmark or Phase 5 ablation data are unavailable.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, re, sys, textwrap, warnings
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

SCRIPT_VERSION = "1.0.0"
FIG_DPI = 600
COLORS = {
    "navy": "#243B53", "blue": "#3E78A6", "teal": "#2A9D8F",
    "orange": "#E09F3E", "red": "#C65D4B", "purple": "#7567A8",
    "gray": "#667085", "light": "#E8EEF3", "dark": "#1D2939",
}
MODEL_ORDER = ["B0 Mean Velocity", "B1 Wiener/Ridge", "B2 MLP", "B3 GRU", "B4 LSTM",
               "B5 TCN-Small", "M1 TCN-V1", "M2 Causal Transformer", "M3 TCN+Attention"]

# ---------- paths and input discovery ----------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root (default: current directory)")
    ap.add_argument("--dpi", type=int, default=FIG_DPI, help="Raster export DPI (default: 600)")
    return ap.parse_args()


def canon(s) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_json(p: Path):
    if not p or not p.is_file(): return None
    try: return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        warnings.warn(f"Could not parse JSON {p}: {e}")
        return None


def read_csv(p: Path):
    if not p or not p.is_file(): return None
    try:
        df = pd.read_csv(p)
        df.columns = [str(c).strip() for c in df.columns]
        return df
    except Exception as e:
        warnings.warn(f"Could not read CSV {p}: {e}")
        return None


def find_named(root: Path, names: list[str], extra_roots: list[Path] | None = None) -> Path | None:
    """Prioritized non-recursive candidates first, then bounded-depth recursive scan."""
    roots = [root, *[p for p in (extra_roots or []) if p.exists()]]
    seen = set()
    for r in roots:
        try: rr = r.resolve()
        except Exception: rr = r
        if rr in seen or not r.exists(): continue
        seen.add(rr)
        for name in names:
            candidates = [r / name]
            # Common result locations and sibling phase outputs.
            candidates += [r / "results" / "phase5" / "tables" / name,
                           r / "research_data" / "phase3_4_benchmark" / name,
                           r / "phase3_4_benchmark_final" / name,
                           r / "phase-3-4-models-outpus" / "phase3_4_benchmark_final" / name,
                           r / "phase-2-datapipeline-outputs" / "neural_decoder" / "artifacts" / name,
                           r / "artifacts" / name]
            for c in candidates:
                if c.is_file(): return c.resolve()
    # Only search relevant folder trees, avoid hidden environments / dependency caches.
    skip = {".git", ".venv", "venv", "node_modules", "__pycache__", ".cache", "site-packages"}
    for r in roots:
        if not r.exists(): continue
        try:
            for cur, dirs, files in os.walk(r):
                dirs[:] = [d for d in dirs if d not in skip]
                # do not crawl parent folders outside project content for long
                depth = len(Path(cur).relative_to(r).parts)
                if depth > 7:
                    dirs[:] = []
                for name in names:
                    if name in files:
                        return (Path(cur) / name).resolve()
        except (OSError, ValueError):
            continue
    return None


def find_system_run(root: Path):
    candidates = []
    for base in [root / "results" / "system_benchmarks", root.parent / "realtime-neural-decoder" / "results" / "system_benchmarks"]:
        if base.exists():
            latest = base / "latest"
            if latest.exists():
                try: candidates.append(latest.resolve())
                except Exception: pass
            candidates += sorted([p for p in base.iterdir() if p.is_dir() and p.name != "latest"], key=lambda p:p.name, reverse=True)
    for p in candidates:
        if (p / "runtime" / "runtime_benchmark_summary.json").exists() or (p / "streaming" / "streaming_benchmark_summary.json").exists():
            return p.resolve()
    # Recursive fallback for timestamped benchmark reports.
    p = find_named(root, ["streaming_benchmark_summary.json"])
    if p and p.parent.name == "streaming": return p.parent.parent.resolve()
    return None


def col(df: pd.DataFrame | None, aliases: list[str], contains: list[str] | None = None):
    if df is None: return None
    mapping = {canon(c): c for c in df.columns}
    for a in aliases:
        if canon(a) in mapping: return mapping[canon(a)]
    if contains:
        for c in df.columns:
            cc = canon(c)
            if all(x in cc for x in contains): return c
    return None


def numeric_col(df, aliases, contains=None):
    c = col(df, aliases, contains)
    if c is None: return None
    values = pd.to_numeric(df[c], errors="coerce")
    return c if values.notna().any() else None


def metric_column(df: pd.DataFrame, want: str):
    """Resolve common Phase 3-4 and Phase 5 metric names to one numeric column."""
    aliases = {
        "r": ["physical_r_mean", "r_mean", "pearson_r_mean", "mean_r", "r", "correlation", "corr_mean"],
        "r2": ["physical_r2_mean", "r2_mean", "r2", "r_squared", "r_squared_mean", "r2_score"],
        "rmse": ["physical_rmse_mean", "rmse_mean", "rmse", "physical_rmse"],
        "mae": ["physical_mae_mean", "mae_mean", "mae", "physical_mae"],
        "nrmse": ["nrmse_mean", "nrmse", "normalized_rmse"],
        "params": ["params", "parameters", "parameter_count", "n_parameters", "trainable_parameters"],
    }
    c = numeric_col(df, aliases[want])
    if c: return c
    # Controlled fallbacks; prefer physical aggregate metrics over axis columns.
    candidates = []
    for cc in df.columns:
        k = canon(cc)
        if want == "r2" and ("r2" in k or "r_squared" in k) and not any(x in k for x in ["_vx", "_vy", "_x", "_y"]): candidates.append(cc)
        elif want == "r" and (k.endswith("r_mean") or k == "r" or "corr" in k) and not any(x in k for x in ["_vx", "_vy", "_x", "_y"]): candidates.append(cc)
        elif want == "rmse" and "rmse" in k and not any(x in k for x in ["_vx", "_vy", "_x", "_y"]): candidates.append(cc)
        elif want == "mae" and "mae" in k and not any(x in k for x in ["_vx", "_vy", "_x", "_y"]): candidates.append(cc)
        elif want == "nrmse" and "nrmse" in k: candidates.append(cc)
        elif want == "params" and any(x in k for x in ["param", "n_parameters"]): candidates.append(cc)
    for c in candidates:
        if pd.to_numeric(df[c], errors="coerce").notna().any(): return c
    return None


def standardize_benchmark(df: pd.DataFrame | None):
    if df is None: return None
    d = df.copy()
    mcol = col(d, ["model", "model_name", "architecture", "decoder", "method"])
    scol = col(d, ["session", "session_id", "session_key"])
    subj = col(d, ["subject", "subject_id", "animal", "monkey"])
    if not mcol: return None
    out = pd.DataFrame()
    out["model"] = d[mcol].astype(str)
    out["session"] = d[scol].astype(str) if scol else [f"run_{i+1}" for i in range(len(d))]
    out["subject"] = d[subj].astype(str) if subj else "unknown"
    for metric in ["r", "r2", "rmse", "mae", "nrmse", "params"]:
        mc = metric_column(d, metric)
        if mc: out[metric] = pd.to_numeric(d[mc], errors="coerce")
    for outname, aliases in {
        "p50_ms": ["p50_ms", "device_latency_p50_ms", "latency_p50_ms"],
        "p95_ms": ["p95_ms", "device_latency_p95_ms", "latency_p95_ms"],
        "p99_ms": ["p99_ms", "device_latency_p99_ms", "latency_p99_ms"],
        "params_mb": ["parameter_mb", "parameter_mb_fp32", "parameter_mb_mean"],
    }.items():
        c = numeric_col(d, aliases)
        if c: out[outname] = pd.to_numeric(d[c], errors="coerce")
    return out


def load_inputs(root: Path):
    # Search the project root and nearby sibling phase folders where earlier outputs were stored.
    extra = [root.parent, root.parent.parent]
    sources = {}
    source_files = {}
    file_specs = {
        "benchmark": ["all_experiments.csv"],
        "axis": ["axis_metrics_summary.csv"],
        "complexity": ["complexity_summary.csv"],
        "session_manifest": ["session_manifest.csv"],
        "dataset_manifest": ["dataset_manifest.csv"],
        "ablation": ["ablation_metrics.csv"],
        "ablation_summary": ["ablation_condition_summary.csv"],
        "temporal_stats": ["temporal_context_statistics.csv"],
        "channel_stats": ["channel_reduction_statistics.csv"],
        "session_condition": ["session_condition_metrics.csv"],
        "channel_seed_var": ["channel_subset_seed_variability.csv"],
    }
    for key, names in file_specs.items():
        p = find_named(root, names, extra)
        if p:
            source_files[key] = p
            sources[key] = read_csv(p)
    # Prefer Phase 5's copied benchmark if present, otherwise use Phase 3-4 location.
    if sources.get("benchmark") is None:
        p = find_named(root, ["all_experiments.csv"], extra)
        if p:
            source_files["benchmark"] = p
            sources["benchmark"] = read_csv(p)
    sysrun = find_system_run(root)
    sources["system_run"] = sysrun
    if sysrun:
        for key, rel in {
            "runtime_json": "runtime/runtime_benchmark_summary.json",
            "stream_json": "streaming/streaming_benchmark_summary.json",
            "stream_csv": "streaming/stream_log.csv",
            "runtime_csv": "runtime/latency_samples.csv",
            "manifest_json": "final_benchmark_manifest.json",
        }.items():
            p = sysrun / rel
            if p.is_file():
                source_files[key] = p
                sources[key] = safe_json(p) if p.suffix == ".json" else read_csv(p)
    # Search Phase 2 manifest/corpus audit in usual locations if not found above.
    for key, names in [("phase2_audit", ["phase2_artifact_audit.csv"]), ("phase2_spec", ["phase2_specification.json"])]:
        p = find_named(root, names, extra)
        if p:
            source_files[key] = p
            sources[key] = safe_json(p) if p.suffix == ".json" else read_csv(p)
    return sources, source_files

# ---------- statistics and rendering ----------
def ci95(values):
    x = np.asarray(values, dtype=float); x = x[np.isfinite(x)]
    if not len(x): return (np.nan, np.nan, np.nan)
    mean = float(np.mean(x))
    if len(x) == 1: return mean, mean, mean
    # t critical values for n=2..30; 1.96 is the conservative normal fallback.
    tcrit = {2:12.706,3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,8:2.365,9:2.306,10:2.262,
             11:2.228,12:2.201,13:2.179,14:2.160,15:2.145,16:2.131,17:2.120,18:2.110,19:2.101,
             20:2.093,21:2.086,22:2.080,23:2.074,24:2.069,25:2.064,26:2.060,27:2.056,28:2.052,29:2.048,30:2.045}
    crit = tcrit.get(len(x), 1.96)
    se = np.std(x, ddof=1) / np.sqrt(len(x))
    return mean, float(mean - crit * se), float(mean + crit * se)


def summary_by_group(df, group, metric):
    rows = []
    for g, part in df.groupby(group, dropna=False):
        x = pd.to_numeric(part[metric], errors="coerce").dropna().to_numpy()
        m, lo, hi = ci95(x)
        rows.append({group: g, "n": len(x), "mean": m, "sd": float(np.std(x, ddof=1)) if len(x)>1 else np.nan,
                     "median": float(np.median(x)) if len(x) else np.nan,
                     "q1": float(np.quantile(x,.25)) if len(x) else np.nan,
                     "q3": float(np.quantile(x,.75)) if len(x) else np.nan, "ci_low":lo, "ci_high":hi})
    return pd.DataFrame(rows)


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "figure.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "axes.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "axes.grid": True, "grid.alpha": .22,
        "grid.linewidth": .5, "grid.linestyle": "-",
    })


def save_figure(fig, outdir: Path, stem: str, dpi: int):
    fig.tight_layout()
    fig.savefig(outdir / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(outdir / f"{stem}.tif", dpi=dpi, bbox_inches="tight", facecolor="white", pil_kwargs={"compression":"tiff_lzw"})
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def short_model(s):
    s = str(s)
    maps = {
        "B0 Mean Velocity": "B0 Mean", "B1 Wiener/Ridge": "B1 Ridge", "B2 MLP": "B2 MLP",
        "B3 GRU": "B3 GRU", "B4 LSTM": "B4 LSTM", "B5 TCN-Small": "B5 TCN-S",
        "M1 TCN-V1": "M1 TCN-V1", "M2 Causal Transformer": "M2 C-Transf.", "M3 TCN+Attention": "M3 TCN+Attn",
    }
    # Canonicalize only when labels are close to expected labels.
    for k,v in maps.items():
        if canon(k) == canon(s) or canon(k).replace("_", "") in canon(s).replace("_", ""):
            return v
    s = re.sub(r"(?i)causal_transformer", "Causal Transformer", s)
    s = re.sub(r"(?i)wiener.*ridge|ridge.*wiener", "Wiener/Ridge", s)
    return s


def format_value(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)): return "--"
    if isinstance(v, (float, np.floating)):
        if abs(v) >= 10000: return f"{v:,.0f}"
        if abs(v) >= 100: return f"{v:.1f}"
        if abs(v) >= 10: return f"{v:.2f}"
        return f"{v:.3f}"
    if isinstance(v, (int, np.integer)): return f"{v:,}"
    return str(v)


def latex_escape(s):
    # Single-pass escaping avoids re-escaping braces inserted by prior replacements.
    mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
               "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
               "²": r"$^2$", "±": r"$\pm$", "µ": r"$\mu$",
               "–": "--", "—": "---", "×": r"$\times$", "°": r"$^\circ$",
               "≤": r"$\leq$", "≥": r"$\geq$"}
    return "".join(mapping.get(ch, ch) for ch in str(s))


def write_latex_table(path: Path, df: pd.DataFrame, caption: str, label: str, note: str = ""):
    d = df.copy().fillna("--")
    cols = list(d.columns)
    # Keep tables self-contained and Overleaf-ready; \\resizebox prevents wide tables overflowing.
    align = "l" + "r" * max(0, len(cols)-1)
    lines = [r"\begin{table}[H]", r"\caption{" + latex_escape(caption) + "}", r"\label{" + label + "}", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.12}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{"+align+"}", r"\toprule"]
    lines.append(" & ".join(latex_escape(c) for c in cols) + r" \\")
    lines.append(r"\midrule")
    for _, row in d.iterrows():
        vals = [format_value(v) if isinstance(v, (int,float,np.integer,np.floating)) else latex_escape(v) for v in row.tolist()]
        lines.append(" & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}"]
    if note:
        lines += [r"\vspace{1.5mm}", r"\begin{minipage}{0.96\textwidth}\footnotesize " + latex_escape(note) + r"\end{minipage}"]
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fig1_pipeline(outdir, dpi):
    fig, ax = plt.subplots(figsize=(11.4, 5.8)); ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
    def box(x,y,w,h,title,body,color):
        p = FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04,rounding_size=0.12", linewidth=1.1,
                           edgecolor=color, facecolor="white")
        ax.add_patch(p); ax.text(x+w/2,y+h-.27,title,ha="center",va="top",fontweight="bold",color=color,fontsize=9)
        ax.text(x+w/2,y+h-.64,body,ha="center",va="top",fontsize=8,color=COLORS["dark"],linespacing=1.35)
    def arrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=12,linewidth=1,color=COLORS["gray"]))
    box(.25,4.45,2.2,1.55,"DANDI 000404","13 monkey recording sessions\nNWB neural + kinematic data",COLORS["navy"])
    box(3.0,4.45,2.2,1.55,"Pre-processing","20 ms bins (50 Hz)\ncausal 64-bin history\ntrial-level 70/15/15 split",COLORS["blue"])
    box(5.75,4.45,2.2,1.55,"Model benchmark","9 decoder families\ntrain/validation/test by trial\nmetrics in physical units",COLORS["teal"])
    box(8.5,4.45,2.95,1.55,"Research ablations","Context: 16 / 32 / 64 bins\nChannels: 100 / 50 / 25%\n13 sessions; subset seeds",COLORS["purple"])
    arrow(2.45,5.22,3.0,5.22); arrow(5.2,5.22,5.75,5.22); arrow(7.95,5.22,8.5,5.22)
    box(1.25,1.3,2.65,1.65,"Statistical evaluation","Session-level summaries\npaired comparisons\nlag-1 / persistence diagnostics",COLORS["orange"])
    box(4.7,1.3,2.65,1.65,"Runtime characterization","PyTorch vs ONNX CPU\nnumerical parity\nlatency percentiles",COLORS["blue"])
    box(8.15,1.3,2.65,1.65,"Stream replay","C++ / ONNX localhost UDP\n30,000 paced cycles\nsequence + deadline audit",COLORS["red"])
    arrow(9.85,4.45,9.45,3.0); arrow(6.85,4.45,6.0,3.0); arrow(3.8,4.45,2.7,3.0)
    ax.text(6,6.58,"End-to-end workflow and evidence layers",ha="center",va="center",fontsize=13,fontweight="bold",color=COLORS["navy"])
    ax.text(6,.55,"Session-specific decoding and same-host replay; no cross-session transfer, clinical validation, or implant validation",ha="center",va="center",fontsize=8.5,color=COLORS["gray"])
    save_figure(fig,outdir,"figure_01_study_workflow",dpi)


def main():
    args = parse_args(); root = args.root.expanduser().resolve(); dpi = max(300, int(args.dpi))
    if not root.exists(): raise SystemExit(f"Root does not exist: {root}")
    fig_dir = root / "figures" / "paper_artifacts"; tab_dir = root / "tables" / "paper_artifacts"
    fig_dir.mkdir(parents=True, exist_ok=True); tab_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    sources, source_paths = load_inputs(root)
    raw_benchmark = sources.get("benchmark")
    benchmark = standardize_benchmark(raw_benchmark)
    ablation = sources.get("ablation")
    if ablation is None: ablation = sources.get("session_condition")
    if benchmark is None or not len(benchmark):
        raise SystemExit("STOP: Could not locate a usable Phase 3–4 all_experiments.csv (must have a model column and predictive metrics).\n"
                         "Place it at research_data/phase3_4_benchmark/all_experiments.csv or restore the documented Phase 3–4 output folder.")
    if ablation is None or not len(ablation):
        raise SystemExit("STOP: Could not locate Phase 5 tables/ablation_metrics.csv or session_condition_metrics.csv.\n"
                         "Restore results/phase5/tables/ before generating submission figures.")
    metric = "r2" if "r2" in benchmark.columns and benchmark["r2"].notna().any() else ("r" if "r" in benchmark.columns else None)
    if metric is None: raise SystemExit("STOP: benchmark has no identifiable R² or correlation metric; inspect all_experiments.csv columns.")
    metric_label = "R²" if metric == "r2" else "Pearson r"
    if "model" not in benchmark: raise SystemExit("STOP: benchmark model column could not be resolved.")
    benchmark = benchmark.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric])
    # Save a standardized, provenance-backed working copy in tab artifact area.
    benchmark.to_csv(tab_dir / "benchmark_rows_standardized.csv", index=False)
    # Resolve Phase 5 columns.
    amodel = col(ablation, ["model", "model_name", "architecture", "decoder"])
    context_col = numeric_col(ablation, ["context_bins", "context_length", "window_bins"])
    fraction_col = numeric_col(ablation, ["channel_fraction", "channel_ratio", "fraction_channels"])
    sess_col = col(ablation, ["session", "session_id", "session_key"])
    subj_col = col(ablation, ["subject", "subject_id", "animal", "monkey"])
    if context_col is None: raise SystemExit("STOP: Phase 5 data has no context_bins field.")
    if fraction_col is None: raise SystemExit("STOP: Phase 5 data has no channel_fraction field.")
    ablation = ablation.copy()
    ablation["_ctx"] = pd.to_numeric(ablation[context_col], errors="coerce")
    ablation["_frac"] = pd.to_numeric(ablation[fraction_col], errors="coerce")
    ablation["_session"] = ablation[sess_col].astype(str) if sess_col else [f"run_{i}" for i in range(len(ablation))]
    ablation["_subject"] = ablation[subj_col].astype(str) if subj_col else "unknown"
    # identify main ablation metric columns
    ametrics = {}
    for key, aliases in {"r":["r_mean","physical_r_mean","r"], "r2":["r2_mean","physical_r2_mean","r2"],
                         "rmse":["rmse_mean","physical_rmse_mean","rmse"], "mae":["mae_mean","physical_mae_mean","mae"],
                         "params":["parameters","params","parameter_count"]}.items():
        cc = numeric_col(ablation, aliases)
        if cc: ametrics[key] = cc
    if not any(k in ametrics for k in ["r2","r"]): raise SystemExit("STOP: Phase 5 ablation metrics have no identifiable r2_mean/r_mean columns.")
    p5metric = "r2" if "r2" in ametrics else "r"
    p5metric_col = ametrics[p5metric]
    # Context conditions use full channel count; channel conditions use 64 bins and average seeds within session.
    context_data = ablation[np.isclose(ablation["_frac"], 1.0) & ablation["_ctx"].isin([16,32,64])].copy()
    channel_data = ablation[np.isclose(ablation["_ctx"], 64) & ablation["_frac"].isin([1.0,.5,.25])].copy()
    if context_data.empty or channel_data.empty:
        raise SystemExit("STOP: Phase 5 ablation rows do not include full-channel context=16/32/64 and context=64 channel fractions=1/.5/.25.")

    # Locate useful supplementary sources.
    axis_df = sources.get("axis")
    complexity_df = sources.get("complexity")
    session_manifest = sources.get("session_manifest")
    dataset_manifest = sources.get("dataset_manifest")
    sysrun = sources.get("system_run")
    runtime = sources.get("runtime_json") if isinstance(sources.get("runtime_json"), dict) else None
    stream = sources.get("stream_json") if isinstance(sources.get("stream_json"), dict) else None
    stream_csv = sources.get("stream_csv") if isinstance(sources.get("stream_csv"), pd.DataFrame) else None

    # ---------- FIGURES (exactly eight conceptual figures; each in TIF/PNG/PDF) ----------
    fig1_pipeline(fig_dir, dpi)

    # F2: across-session model performance; each dot is one session/run, not a window.
    model_rank = list(benchmark.groupby("model")[metric].median().sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    data = [benchmark.loc[benchmark.model == m, metric].dropna().to_numpy() for m in model_rank]
    bp = ax.boxplot(data, positions=np.arange(1,len(model_rank)+1), widths=.52, patch_artist=True, showfliers=False,
                    medianprops={"color":COLORS["dark"],"linewidth":1.4}, whiskerprops={"linewidth":.8}, capprops={"linewidth":.8})
    palette = [COLORS["blue"],COLORS["teal"],COLORS["orange"],COLORS["purple"],COLORS["red"]]
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(palette[i % len(palette)]); patch.set_alpha(.24); patch.set_edgecolor(palette[i % len(palette)])
    rng = np.random.default_rng(42)
    for i, vals in enumerate(data,1):
        if len(vals): ax.scatter(i+rng.uniform(-.12,.12,len(vals)), vals, s=17, alpha=.75, color=COLORS["blue"], edgecolors="white", linewidths=.35, zorder=3)
    ax.set_xticks(np.arange(1,len(model_rank)+1)); ax.set_xticklabels([short_model(m) for m in model_rank], rotation=28, ha="right")
    ax.set_ylabel(metric_label + (" (session-level)" if metric=="r2" else " (session-level)")); ax.set_title(f"Decoder performance across sessions ({metric_label})", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False); ax.text(.99,.02,f"Dots: session/run-level values; n={benchmark[['subject','session']].drop_duplicates().shape[0]} recording sessions",transform=ax.transAxes,ha="right",va="bottom",fontsize=7,color=COLORS["gray"])
    save_figure(fig,fig_dir,"figure_02_model_performance",dpi)

    # F3: session by model heat map.
    heat_src = benchmark.copy(); heat_src["session_label"] = heat_src.apply(lambda r: f"{r.subject}/{r.session}" if str(r.subject)!="unknown" else str(r.session),axis=1)
    heat = heat_src.pivot_table(index="session_label",columns="model",values=metric,aggfunc="mean")
    heat = heat.reindex(columns=model_rank)
    fig, ax = plt.subplots(figsize=(10.3, max(4.3, .31*len(heat)+1.5)))
    arr = heat.to_numpy(dtype=float); im = ax.imshow(arr, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_xticks(np.arange(len(heat.columns))); ax.set_xticklabels([short_model(m) for m in heat.columns], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(heat.index))); ax.set_yticklabels(heat.index, fontsize=7)
    ax.set_xlabel("Decoder"); ax.set_ylabel("Recording session"); ax.set_title(f"Session-wise {metric_label} matrix", loc="left", fontweight="bold")
    cb=fig.colorbar(im,ax=ax,pad=.015,fraction=.025); cb.set_label(metric_label)
    save_figure(fig,fig_dir,"figure_03_session_model_heatmap",dpi)

    # F4: accuracy-complexity tradeoff across models.
    perf = benchmark.groupby("model")[metric].agg(perf_median="median", perf_mean="mean", perf_sd="std", n="count").reset_index()
    params_col = "params" if "params" in benchmark else None
    if params_col:
        comp = benchmark.groupby("model")[params_col].median().rename("complexity").reset_index(); xlab="Trainable parameters (median across sessions)"; xlog=True
    else:
        lat_col = "p50_ms" if "p50_ms" in benchmark else None
        comp = benchmark.groupby("model")[lat_col].median().rename("complexity").reset_index() if lat_col else pd.DataFrame({"model":perf.model,"complexity":np.arange(1,len(perf)+1)})
        xlab="Median inference latency (ms)" if lat_col else "Decoder index (complexity data unavailable)"; xlog=bool(lat_col)
    trade = perf.merge(comp,on="model",how="left")
    fig, ax = plt.subplots(figsize=(7.4,5.3))
    for i,row in trade.iterrows():
        if pd.notna(row.get("complexity")) and pd.notna(row.get("perf_median")):
            c=palette[i%len(palette)]; ax.scatter(row.complexity,row.perf_median,s=60+10*(i%3),color=c,edgecolors="white",linewidths=.7,zorder=3)
            ax.annotate(short_model(row.model),(row.complexity,row.perf_median),xytext=(5,4),textcoords="offset points",fontsize=7)
    if xlog and trade.complexity.gt(0).any(): ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel(xlab); ax.set_ylabel(f"Median session {metric_label}"); ax.set_title("Predictive performance versus model complexity",loc="left",fontweight="bold")
    if not params_col and "p50_ms" not in benchmark:
        ax.text(.02,.02,"Complexity/latency column absent: x-axis is categorical index, not a complexity estimate.",transform=ax.transAxes,fontsize=7,color=COLORS["red"])
    save_figure(fig,fig_dir,"figure_04_accuracy_complexity_tradeoff",dpi)

    # F5: axis-specific metrics from original model benchmark.
    axis_aliases = {
        "vx_r": ["physical_r_vx","r_vx","vx_r"], "vy_r": ["physical_r_vy","r_vy","vy_r"],
        "vx_r2": ["physical_r2_vx","r2_vx","vx_r2"], "vy_r2": ["physical_r2_vy","r2_vy","vy_r2"],
        "vx_rmse": ["physical_rmse_vx","rmse_vx","vx_rmse"], "vy_rmse": ["physical_rmse_vy","rmse_vy","vy_rmse"],
    }
    axdata = {}
    if raw_benchmark is not None:
        for name,aliases in axis_aliases.items():
            cc = numeric_col(raw_benchmark,aliases)
            if cc: axdata[name] = pd.to_numeric(raw_benchmark[cc],errors="coerce")
        mcol_raw = col(raw_benchmark,["model","model_name","architecture","decoder"])
        if mcol_raw:
            adf = pd.DataFrame({"model":raw_benchmark[mcol_raw].astype(str),**axdata})
        else: adf = pd.DataFrame()
    else: adf=pd.DataFrame()
    use_axis = [k for k in ["vx_r","vy_r"] if k in adf.columns]
    axis_metric_label = "Pearson r"
    if not use_axis:
        use_axis = [k for k in ["vx_r2","vy_r2"] if k in adf.columns]; axis_metric_label="R²"
    fig, ax = plt.subplots(figsize=(10,5.3))
    if use_axis:
        x=np.arange(len(model_rank)); width=.36
        for j,k in enumerate(use_axis):
            grp=adf.groupby("model")[k].agg(["mean","std"])
            means=[grp.loc[m,"mean"] if m in grp.index else np.nan for m in model_rank]
            sds=[grp.loc[m,"std"] if m in grp.index and pd.notna(grp.loc[m,"std"]) else 0 for m in model_rank]
            offset=(-.5 if j==0 else .5)*width
            ax.bar(x+offset,means,width,yerr=sds,capsize=2,label=("Cursor x velocity" if k.startswith("vx") else "Cursor y velocity"),color=(COLORS["blue"] if j==0 else COLORS["orange"]),alpha=.85,error_kw={"linewidth":.7})
        ax.set_xticks(x); ax.set_xticklabels([short_model(m) for m in model_rank],rotation=28,ha="right"); ax.set_ylabel(axis_metric_label+" (mean ± SD across runs)"); ax.legend(frameon=False,ncol=2)
    else:
        ax.axis("off"); ax.text(.5,.55,"Per-axis metrics not found in all_experiments.csv",ha="center",va="center",fontsize=12); ax.text(.5,.43,"Figure reserved; do not use for submission until source metrics are restored.",ha="center",va="center",fontsize=8,color=COLORS["red"])
    ax.set_title("Axis-specific kinematic decoding performance",loc="left",fontweight="bold")
    save_figure(fig,fig_dir,"figure_05_axis_specific_performance",dpi)

    # Helpers for Phase 5 session-level aggregation, never treat windows or channel subset seeds as independent sessions.
    def per_session(df, metriccol, condition_col):
        z=df.copy(); z["_value"]=pd.to_numeric(z[metriccol],errors="coerce")
        return z.groupby(["_subject","_session",condition_col],dropna=False)["_value"].mean().reset_index()

    # F6: temporal context response, full channel fraction, per-session means.
    ctx_s = per_session(context_data,p5metric_col,"_ctx")
    contexts=sorted([int(v) for v in ctx_s["_ctx"].dropna().unique()])
    fig, ax = plt.subplots(figsize=(7.4,4.7))
    for j,c in enumerate(contexts):
        vals=ctx_s.loc[np.isclose(ctx_s._ctx,c),"_value"].dropna().to_numpy(); mean,lo,hi=ci95(vals)
        ax.errorbar(c,mean,yerr=[[mean-lo],[hi-mean]],fmt="o",capsize=4,markersize=6,color=palette[j%len(palette)],linewidth=1.5,label=f"{c} bins ({c*20} ms history)")
        rng=np.random.default_rng(500+c); ax.scatter(c+rng.uniform(-1.2,1.2,len(vals)),vals,s=18,color=palette[j%len(palette)],alpha=.65,edgecolors="white",linewidths=.3,zorder=3)
    ax.set_xticks(contexts); ax.set_xlabel("Causal context length (bins; 20 ms/bin)"); ax.set_ylabel(f"Session-mean {p5metric.upper()} (95% CI)")
    ax.set_title("Temporal-context ablation",loc="left",fontweight="bold"); ax.legend(frameon=False,ncol=1)
    save_figure(fig,fig_dir,"figure_06_temporal_context_ablation",dpi)

    # F7: channel reduction; average subset seeds within each session × fraction first.
    ch_s = per_session(channel_data,p5metric_col,"_frac")
    fractions=sorted([float(v) for v in ch_s["_frac"].dropna().unique()],reverse=True)
    fig, ax = plt.subplots(figsize=(7.4,4.7))
    for j,f in enumerate(fractions):
        vals=ch_s.loc[np.isclose(ch_s._frac,f),"_value"].dropna().to_numpy(); mean,lo,hi=ci95(vals)
        ax.errorbar(100*f,mean,yerr=[[mean-lo],[hi-mean]],fmt="o",capsize=4,markersize=6,color=palette[j%len(palette)],linewidth=1.5)
        rng=np.random.default_rng(1000+int(f*100)); ax.scatter(100*f+rng.uniform(-1.2,1.2,len(vals)),vals,s=18,color=palette[j%len(palette)],alpha=.65,edgecolors="white",linewidths=.3,zorder=3)
    ax.set_xticks([100*f for f in fractions]); ax.set_xlabel("Channels retained (%)"); ax.set_ylabel(f"Session-mean {p5metric.upper()} (95% CI)")
    ax.set_title("Channel-reduction robustness (64-bin context)",loc="left",fontweight="bold")
    ax.text(.99,.02,"Subset seeds averaged within each session before CI",transform=ax.transAxes,ha="right",va="bottom",fontsize=7,color=COLORS["gray"])
    save_figure(fig,fig_dir,"figure_07_channel_reduction",dpi)

    # F8: measured runtime modes (left) + 30k streamed-cycle latency distribution/quantiles (right).
    fig, axs = plt.subplots(1,2,figsize=(11.2,4.6),gridspec_kw={"width_ratios":[1.05,1.25]})
    runtime_modes = []
    if runtime and isinstance(runtime.get("benchmarks"),dict):
        for name,rec in runtime["benchmarks"].items():
            lat=rec.get("latency_us",{}) if isinstance(rec,dict) else {}
            if lat: runtime_modes.append((name,lat.get("p50"),lat.get("p99")))
    if runtime_modes:
        names=[x[0].replace("_"," ") for x in runtime_modes]; x=np.arange(len(names)); w=.36
        axs[0].bar(x-w/2,[float(xi[1]) if xi[1] is not None else np.nan for xi in runtime_modes],w,label="P50",color=COLORS["blue"])
        axs[0].bar(x+w/2,[float(xi[2]) if xi[2] is not None else np.nan for xi in runtime_modes],w,label="P99",color=COLORS["orange"])
        axs[0].set_xticks(x); axs[0].set_xticklabels(names,rotation=25,ha="right"); axs[0].set_ylabel("Single-call latency (µs)"); axs[0].legend(frameon=False,ncol=2)
    else:
        axs[0].text(.5,.5,"runtime_benchmark_summary.json\nnot found",ha="center",va="center",transform=axs[0].transAxes); axs[0].set_axis_off()
    axs[0].set_title("Local CPU inference",loc="left",fontweight="bold")
    # Try sample-level send-to-completion latency; otherwise use summary quantiles.
    stream_lat_col = col(stream_csv,["send_to_inference_completion_us","send_to_completion_us","end_to_end_latency_us","completion_latency_us","total_us","latency_us"])
    if stream_csv is not None and stream_lat_col:
        vals=pd.to_numeric(stream_csv[stream_lat_col],errors="coerce").dropna().to_numpy()
        if len(vals):
            vals=np.sort(vals); y=np.arange(1,len(vals)+1)/len(vals)
            # plot on log x only if useful but preserve the 20 ms deadline visualization.
            axs[1].plot(vals,y,color=COLORS["teal"],lw=1.6)
            axs[1].axvline(20000,color=COLORS["red"],ls="--",lw=1.2,label="20 ms deadline")
            axs[1].set_xlabel("UDP send-to-completion latency (µs)"); axs[1].set_ylabel("Empirical cumulative probability"); axs[1].legend(frameon=False)
            axs[1].set_xscale("log"); axs[1].set_xlim(left=max(1.0, float(np.nanmin(vals))))
            axs[1].text(.98,.05,f"n = {len(vals):,} cycles",transform=axs[1].transAxes,ha="right",va="bottom",fontsize=7,color=COLORS["gray"])
        else: stream_lat_col=None
    if not (stream_csv is not None and stream_lat_col):
        srec = stream.get("send_to_inference_completion_us",{}) if stream else {}
        qs = [("P50",srec.get("p50")),("P95",srec.get("p95")),("P99",srec.get("p99")),("P99.9",srec.get("p99_9")),("Max",srec.get("max"))]
        good=[(n,float(v)) for n,v in qs if v is not None and np.isfinite(float(v))]
        if good:
            axs[1].bar([x[0] for x in good],[x[1] for x in good],color=[COLORS["blue"],COLORS["teal"],COLORS["orange"],COLORS["purple"],COLORS["red"]][:len(good)],alpha=.9)
            axs[1].axhline(20000,color=COLORS["red"],ls="--",lw=1.2,label="20 ms deadline")
            axs[1].set_ylabel("UDP send-to-completion latency (µs)"); axs[1].legend(frameon=False)
        else:
            axs[1].text(.5,.5,"streaming summary/log not found",ha="center",va="center",transform=axs[1].transAxes); axs[1].set_axis_off()
    axs[1].set_title("50 Hz C++/ONNX replay",loc="left",fontweight="bold")
    fig.suptitle("Inference and streaming latency characterization",x=.02,ha="left",fontweight="bold")
    save_figure(fig,fig_dir,"figure_08_deployment_latency",dpi)

    # ---------- TABLES ----------
    # T1: session audit/inventory: use session manifest if available, otherwise benchmark + Phase5 session counts.
    if session_manifest is not None and len(session_manifest):
        sm = session_manifest.copy()
        keep=[]
        for aliases,label in [(["subject","animal","monkey"],"Subject"),(["session","session_id","session_key"],"Session"),(["n_channels","channel_count","channels"],"Channels"),(["n_trials","trial_count","trials"],"Trials"),(["sampling_rate_hz","sampling_rate","fs"],"Sampling rate (Hz)")]:
            cc=col(sm,aliases)
            if cc: keep.append((cc,label))
        t1=sm[[x[0] for x in keep]].copy() if keep else sm.iloc[:,:min(5,len(sm.columns))].copy()
        t1.columns=[x[1] for x in keep] if keep else [str(c) for c in t1.columns]
    else:
        t1=benchmark[["subject","session"]].drop_duplicates().sort_values(["subject","session"]).copy()
        phase5_sessions=ablation[["_subject","_session"]].drop_duplicates().groupby("_subject")["_session"].nunique().to_dict()
        t1.columns=["Subject", "Session"]
        t1["Model runs present"] = [int(((benchmark.subject==r.Subject)&(benchmark.session==r.Session)).sum()) for _,r in t1.iterrows()]
        t1["Phase 5 session found"] = ["Yes" if ((ablation._subject==r.Subject)&(ablation._session==r.Session)).any() else "Check ID mapping" for _,r in t1.iterrows()]
    write_latex_table(tab_dir/"table_01_dataset_sessions.tex",t1,"Dataset/session inventory used in the offline benchmark.","tab:dataset_sessions",
                      "Session is the unit for aggregate uncertainty; adjacent overlapping windows are not treated as independent observations. Verify any inferred inventory columns against the NWB session manifest.")

    # T2: model-level, across-session summary with median/IQR + mean/sd.
    rows=[]
    for m,g in benchmark.groupby("model",sort=False):
        row={"Decoder":short_model(m),"Sessions":int(g[["subject","session"]].drop_duplicates().shape[0])}
        for k,label in [("r","Pearson r"),("r2","R²"),("rmse","RMSE"),("mae","MAE")]:
            if k in benchmark:
                v=pd.to_numeric(g[k],errors="coerce").dropna()
                row[label+" median [IQR]"] = f"{v.median():.3f} [{v.quantile(.25):.3f}, {v.quantile(.75):.3f}]" if len(v) else "--"
        rows.append(row)
    t2=pd.DataFrame(rows).sort_values("Decoder")
    write_latex_table(tab_dir/"table_02_decoder_performance.tex",t2,"Session-level predictive performance for the benchmarked decoders.","tab:decoder_performance",
                      "Summaries are across recorded sessions, not across individual time bins. Correlation and R² are complementary and should be interpreted with persistence/target-autocorrelation diagnostics.")

    # T3 axis-specific summary (mean±SD across experiment rows, not inferential CI).
    axis_rows=[]
    if not adf.empty:
        for m,g in adf.groupby("model",sort=False):
            row={"Decoder":short_model(m)}
            for k,label in [("vx_r","r(vx)"),("vy_r","r(vy)"),("vx_r2","R²(vx)"),("vy_r2","R²(vy)"),("vx_rmse","RMSE(vx)"),("vy_rmse","RMSE(vy)")]:
                if k in adf:
                    vals=pd.to_numeric(g[k],errors="coerce").dropna()
                    row[label] = f"{vals.mean():.3f} ± {vals.std(ddof=1):.3f}" if len(vals)>1 else (format_value(vals.iloc[0]) if len(vals) else "--")
            axis_rows.append(row)
    t3=pd.DataFrame(axis_rows) if axis_rows else pd.DataFrame([{"Availability":"Per-axis raw metric columns were not detected in all_experiments.csv."}])
    write_latex_table(tab_dir/"table_03_axis_metrics.tex",t3,"Axis-specific cursor-velocity decoding metrics.","tab:axis_metrics",
                      "Values are mean ± SD across session-level experiment records; x/y axes are not pooled as independent observations. If metrics are unavailable, restore the original axis columns before manuscript submission.")

    # T4 complexity/accuracy trade-off.
    t4=trade.copy(); t4["Decoder"] = t4["model"].map(short_model)
    outcols=["Decoder","n"]
    if "params" in benchmark: outcols += ["complexity"]
    outcols += ["perf_median","perf_mean","perf_sd"]
    outcols=[c for c in outcols if c in t4.columns]
    rename={"n":"Session records","complexity":"Parameters / complexity","perf_median":f"Median {metric_label}","perf_mean":f"Mean {metric_label}","perf_sd":f"SD {metric_label}"}
    t4=t4[outcols].rename(columns=rename).sort_values(by=f"Median {metric_label}",ascending=False)
    write_latex_table(tab_dir/"table_04_complexity_tradeoff.tex",t4,"Predictive-performance and model-complexity summary.","tab:complexity_tradeoff",
                      "Complexity is a model descriptor, not a claim of deployment latency. Deployment timings are reported separately from Phase 3–4/Kaggle timings.")

    # T5 context ablation: table contains session-level mean and CI; contexts paired within sessions.
    rows=[]
    for c in sorted(context_data._ctx.dropna().unique()):
        vals=per_session(context_data[context_data._ctx==c],p5metric_col,"_ctx")["_value"].dropna().to_numpy(); mean,lo,hi=ci95(vals)
        rr={"Context (bins)":int(c),"Window (s)":float(c)*0.02,"Sessions":len(vals),f"Mean {p5metric.upper()}":mean,"95% CI":f"[{lo:.3f}, {hi:.3f}]"}
        for k,label in [("rmse","RMSE"),("mae","MAE")]:
            if k in ametrics:
                x=context_data[context_data._ctx==c].copy(); x["_met"]=pd.to_numeric(x[ametrics[k]],errors="coerce")
                pv=x.groupby(["_subject","_session"])["_met"].mean().dropna().to_numpy()
                rr[label+" mean"] = float(np.mean(pv)) if len(pv) else np.nan
        rows.append(rr)
    t5=pd.DataFrame(rows)
    write_latex_table(tab_dir/"table_05_temporal_context.tex",t5,"Effect of causal input-context length on session-level decoding performance.","tab:temporal_context",
                      "Context variants are separately trained models. Confidence intervals use session-level means; overlapping windows are not the sample size for inferential uncertainty.")

    # T6 channel reduction: seed draws averaged within session before stats.
    rows=[]
    for f in sorted(channel_data._frac.dropna().unique(),reverse=True):
        vals=per_session(channel_data[np.isclose(channel_data._frac,f)],p5metric_col,"_frac")["_value"].dropna().to_numpy(); mean,lo,hi=ci95(vals)
        n_channels_col=numeric_col(channel_data,["n_channels_used","n_channels","channels_used"])
        nchan="--"
        if n_channels_col:
            temp=channel_data[np.isclose(channel_data._frac,f)].copy(); temp["_nc"]=pd.to_numeric(temp[n_channels_col],errors="coerce")
            nc=temp.groupby(["_subject","_session"])["_nc"].mean().dropna(); nchan=f"{nc.mean():.1f} ± {nc.std(ddof=1):.1f}" if len(nc)>1 else (format_value(nc.iloc[0]) if len(nc) else "--")
        rows.append({"Channels retained (%)":int(round(100*f)),"Mean channels used":nchan,"Sessions":len(vals),f"Mean {p5metric.upper()}":mean,"95% CI":f"[{lo:.3f}, {hi:.3f}]"})
    t6=pd.DataFrame(rows)
    write_latex_table(tab_dir/"table_06_channel_reduction.tex",t6,"Session-level robustness under channel reduction.","tab:channel_reduction",
                      "For reduced-channel settings, random subset seeds are averaged within each session before across-session confidence intervals; this is not cross-session transfer evaluation.")

    # T7 CPU runtime modes from exact JSON source.
    rows=[]
    if runtime and isinstance(runtime.get("benchmarks"),dict):
        for name,rec in runtime["benchmarks"].items():
            lat=rec.get("latency_us",{}) if isinstance(rec,dict) else {}
            rows.append({"Mode":name.replace("_"," "),"Timed calls":rec.get("n","--"),"P50 (µs)":lat.get("p50"),"P95 (µs)":lat.get("p95"),"P99 (µs)":lat.get("p99"),"P99.9 (µs)":lat.get("p99_9"),"Maximum (µs)":lat.get("max"),"Throughput (calls/s)":rec.get("wall_throughput_calls_s")})
    t7=pd.DataFrame(rows) if rows else pd.DataFrame([{"Availability":"runtime_benchmark_summary.json not found"}])
    write_latex_table(tab_dir/"table_07_cpu_runtime.tex",t7,"Measured local CPU inference latency and throughput by execution path.","tab:cpu_runtime",
                      "Measurements are specific to the reported host, operating system, build, and runtime configuration; do not generalize as hardware-independent latency guarantees.")

    # T8 stream replay acceptance and parity.
    rows=[]
    if stream:
        integ=stream.get("integrity",{}) if isinstance(stream.get("integrity"),dict) else {}
        for label,key in [("C++ model inference","inference_latency_us"),("UDP send-to-completion","send_to_inference_completion_us")]:
            rec=stream.get(key,{}) or {}
            rows.append({"Measurement":label,"N":rec.get("n","--"),"P50 (µs)":rec.get("p50"),"P95 (µs)":rec.get("p95"),"P99 (µs)":rec.get("p99"),"P99.9 (µs)":rec.get("p99_9"),"Maximum (µs)":rec.get("max"),"Deadline misses":integ.get("deadline_misses","--") if key=="send_to_inference_completion_us" else "--"})
        parity=stream.get("cpp_vs_saved_python_reference",{}) or {}
        rows.append({"Measurement":"C++ vs Python reference parity","N":parity.get("n","--"),"P50 (µs)":"--","P95 (µs)":"--","P99 (µs)":"--","P99.9 (µs)":"--","Maximum (µs)":parity.get("max_abs_error","--"),"Deadline misses":"not applicable"})
        rows.append({"Measurement":"Integrity / sequence","N":integ.get("expected_cycles","--"),"P50 (µs)":"--","P95 (µs)":"--","P99 (µs)":"--","P99.9 (µs)":"--","Maximum (µs)":"--","Deadline misses":f"{integ.get('deadline_misses','--')}; missing={integ.get('outputs_missing','--')}; dup={integ.get('duplicate_sequences','--')}"})
    else:
        rows=[{"Measurement":"Streaming summary not found","N":"--","P50 (µs)":"--","P95 (µs)":"--","P99 (µs)":"--","P99.9 (µs)":"--","Maximum (µs)":"--","Deadline misses":"--"}]
    t8=pd.DataFrame(rows)
    write_latex_table(tab_dir/"table_08_streaming_validation.tex",t8,"Sustained local streaming replay latency, integrity, and numerical parity.","tab:streaming_validation",
                      "The 30,000-cycle replay is a runtime stress test and may reuse held-out windows; repeated cycles are not independent model-validation samples. Localhost UDP does not establish implant or clinical readiness.")

    # figure include snippet + manifest + concise readme
    fig_lines=["% Generated figure includes. Keep figure captions and interpretation in the manuscript.","% MDPI Bioengineering usually accepts vector PDF; TIFF is exported at 600 dpi as well."]
    fig_caps=[
      "End-to-end research workflow from NWB preprocessing through session-level decoder benchmarking, ablation, and same-host deployment replay.",
      f"Distribution of session-level {metric_label} across benchmarked decoder families. Each point represents one session/run record.",
      f"Session-wise decoder performance matrix using {metric_label}; blank cells indicate missing session-model results.",
      "Relationship between across-session predictive performance and measured model complexity; local deployment timing is reported separately.",
      "Axis-specific velocity decoding performance (mean and standard deviation across session-level experiment records).",
      f"Temporal-context ablation for 16-, 32-, and 64-bin causal inputs; estimates and confidence intervals are calculated over session-level means.",
      f"Channel-reduction analysis at 100%, 50%, and 25% retained channels; subset draws are averaged within session before uncertainty estimation.",
      "Local CPU inference and sustained C++/ONNX replay latency; the 20-ms reference is the nominal 50-Hz cycle deadline."
    ]
    for i,cap in enumerate(fig_caps,1):
        stem=f"figure_{i:02d}_"+[
          "study_workflow","model_performance","session_model_heatmap","accuracy_complexity_tradeoff",
          "axis_specific_performance","temporal_context_ablation","channel_reduction","deployment_latency"][i-1]
        fig_lines += [r"\begin{figure}[H]",r"\centering",r"\includegraphics[width=\textwidth]{figures/paper_artifacts/"+stem+".pdf}",r"\caption{"+latex_escape(cap)+"}",r"\label{fig:"+stem+"}",r"\end{figure}",""]
    (fig_dir/"figure_includes.tex").write_text("\n".join(fig_lines),encoding="utf-8")

    manifest = {
      "script_version": SCRIPT_VERSION, "generated_utc": datetime.now(timezone.utc).isoformat(), "root": str(root),
      "outputs": {"figures_dir": str(fig_dir), "tables_dir": str(tab_dir), "raster_dpi": dpi,
                  "conceptual_figures": 8, "figure_formats": ["PDF vector", "TIFF LZW 600 dpi", "PNG 600 dpi"], "latex_tables": 8},
      "data": {"benchmark_metric": metric, "benchmark_metric_label": metric_label,
               "benchmark_rows_used": int(len(benchmark)), "benchmark_unique_models": int(benchmark.model.nunique()),
               "benchmark_unique_session_labels": int(benchmark[["subject","session"]].drop_duplicates().shape[0]),
               "phase5_ablation_rows_used": int(len(ablation)), "phase5_context_rows": int(len(context_data)),
               "phase5_channel_rows": int(len(channel_data)), "system_run": str(sysrun) if sysrun else None,
               "sources": {k:{"path":str(p),"sha256":sha256_file(p)} for k,p in source_paths.items() if p and p.is_file()}},
      "interpretation_guardrails": [
        "Use session-level inferential units (13 recording sessions); overlapping windows are not independent observations.",
        "Model comparison is session-specific; no cross-session or cross-subject generalization is established.",
        "Use the persistence/lag-1 diagnostic in the Discussion; high temporal autocorrelation can inflate apparently strong prediction metrics.",
        "Phase 5 CSV acceptance did not itself re-check raw prediction pairs in the latest audit; verify prediction_integrity_audit.csv or compare saved y_test/y_pred pairs before claiming prediction-level reproducibility.",
        "Local C++/ONNX stream replay on one CPU host is not clinical/implant validation and does not justify a safety claim.",
        "Do not interpret reused replay windows in the 30,000-cycle runtime test as independent holdout observations."
      ]
    }
    (root/"paper_artifacts_manifest.json").write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    readme = f"""# Paper artifacts — generated {manifest['generated_utc']}

This directory pair contains **8 conceptual figures** and **8 standalone LaTeX tables** for the manuscript draft.

- Figures: `figures/paper_artifacts/` — each figure has vector PDF, TIFF (LZW; {dpi} dpi), and PNG ({dpi} dpi).
- Tables: `tables/paper_artifacts/` — `table_01_...tex` through `table_08_...tex`, each a standalone `table` environment.
- `figures/paper_artifacts/figure_includes.tex` gives draft figure inclusion blocks (edit captions after scientific review).
- Root `paper_artifacts_manifest.json` records source paths and SHA-256 hashes.

## Overleaf notes

Include these packages in the preamble if not already present: `\\usepackage{{graphicx}}`, `\\usepackage{{booktabs}}`, and `\\usepackage{{float}}`. Upload the `figures/paper_artifacts/` directory and `tables/paper_artifacts/` directory preserving their paths. Insert tables using `\\input{{tables/paper_artifacts/table_02_decoder_performance.tex}}` (and similarly for the others). For figures, use the PDF files in `\\includegraphics` for scalable vector output.

## Mandatory scientific checks before submission

1. **Prediction-level integrity:** the latest Phase 5 audit confirmed CSV structure/metrics but rechecked zero raw prediction pairs. Verify `prediction_integrity_audit.csv` and compare saved test targets/predictions before claiming reproducibility.
2. **Session-level statistics:** all CIs shown from ablations are based on session means; channel subset seeds are averaged within session. Do not treat overlapping windows as independent n.
3. **Session-specific scope:** channel identities/counts vary and models are session-specific; do not claim cross-session or cross-subject generalization.
4. **Persistence diagnostics:** interpret high r/R² alongside target lag-1 autocorrelation and persistence baselines.
5. **Deployment scope:** system measurements are same-host CPU/ONNX and localhost UDP replay; they are not TensorRT, implant, clinical, or safety validation.
6. **No experimental overclaim:** the 30,000-cycle replay is a load/timing test; repeated/replayed windows are not independent scientific test samples.
7. **Check generated figure 5:** if the source per-axis columns were unavailable, that figure says so and must be rebuilt after restoring axis metrics before paper submission.

## Detected data summary

- Benchmark source: `{source_paths.get('benchmark','NOT FOUND')}`
- Phase 5 source: `{source_paths.get('ablation','NOT FOUND')}`
- Benchmark rows used: {len(benchmark)}; models: {benchmark.model.nunique()}; unique subject/session pairs: {benchmark[['subject','session']].drop_duplicates().shape[0]}
- Phase 5 rows used: {len(ablation)}; context rows: {len(context_data)}; channel rows: {len(channel_data)}
- System benchmark run: `{sysrun if sysrun else 'NOT FOUND'}`
"""
    (root/"PAPER_ARTIFACTS_README.md").write_text(readme,encoding="utf-8")

    print("\nPAPER ARTIFACT GENERATION COMPLETE")
    print(f"Root: {root}")
    print(f"Figures: {fig_dir} (8 figure IDs × PDF/TIFF/PNG)")
    print(f"Tables:  {tab_dir} (8 .tex tables)")
    print(f"Manifest: {root/'paper_artifacts_manifest.json'}")
    print(f"README: {root/'PAPER_ARTIFACTS_README.md'}")
    print(f"Data: {len(benchmark)} benchmark rows; {benchmark.model.nunique()} models; {benchmark.session.nunique()} session labels; {len(ablation)} Phase 5 rows")
    if not sysrun:
        print("WARNING: system benchmark source not found; Figure 8/Table 7/Table 8 may show availability notes. Restore results/system_benchmarks/<run-id> before submission.")
    if "vx_r" not in (adf.columns if not adf.empty else []):
        print("WARNING: per-axis r(vx)/r(vy) columns were not detected. Review Figure 5 and Table 3 before submission.")
    print("REMINDER: verify raw prediction-pair integrity before claiming prediction-level reproducibility.")

if __name__ == "__main__":
    main()
