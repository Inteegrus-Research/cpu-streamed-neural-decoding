#!/usr/bin/env python3
"""One-pass evidence extractor for the three remaining NRD manuscript gaps.
Run from realtime-neural-decoder repository root inside its venv.
Does not train models or edit manuscript/source files.
"""
from pathlib import Path
import json, csv, re, zipfile, shutil, traceback
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path.cwd()
PARENT = ROOT.parent
OUT = ROOT / "results" / "gap_closure_evidence"
OUT.mkdir(parents=True, exist_ok=True)

# Candidate source files: exact original Phase-2 notebook and canonical repo notebooks.
notebooks = [
    PARENT / "project-1-phase-2-dandi-000404-data-pipeline.ipynb",
    ROOT / "notebooks/kaggle/01_phase2_dandi_000404_data_pipeline.ipynb",
    ROOT / "notebooks/kaggle/02_phase3_4_continuous_decoder_benchmark.ipynb",
    PARENT / "phase3_4_FINAL_ready_to_commit.ipynb",
    ROOT / "notebooks/kaggle/03_phase5_ablation_and_robustness_experiments.ipynb",
]

# 1) Dump complete relevant notebook cells, preserving exact implementation code.
terms = re.compile(
    r"cursor|decoder_state|velocity|target|np\.diff|gradient|differentiat|"
    r"resampl|interp|sampling|bin_|binning|TCN|TemporalBlock|TCNDecoder|"
    r"MODEL|model_factory|AdamW|MSELoss|learning_rate|LEARNING_RATE|"
    r"BATCH_SIZE|MAX_EPOCHS|PATIENCE|EARLY_STOPPING|WEIGHT_DECAY|"
    r"dropout|dilation|kernel|hidden|Transformer|GRU|LSTM|Ridge|seed",
    re.I,
)
notebook_out = []
for nb in notebooks:
    if not nb.exists():
        continue
    try:
        data = json.loads(nb.read_text(encoding="utf-8"))
        notebook_out.append(f"\n{'='*100}\nNOTEBOOK: {nb}\n{'='*100}\n")
        for i, cell in enumerate(data.get("cells", [])):
            src = cell.get("source", [])
            txt = "".join(src) if isinstance(src, list) else str(src)
            if cell.get("cell_type") == "code" and terms.search(txt):
                notebook_out.append(f"\n--- CELL {i} ---\n{txt}\n")
    except Exception:
        notebook_out.append(f"\nFAILED TO READ {nb}\n{traceback.format_exc()}\n")
(OUT / "source_cells_phase2_and_benchmark.txt").write_text(
    "\n".join(notebook_out) if notebook_out else "No candidate notebooks found."
)

# 2) Rebuild target-series metadata directly from the original NWB files.
raw_roots = [
    PARENT / "phase-2-datapipeline-outputs/neural_decoder/raw/000404",
    PARENT / "phase-2-datapipeline-outputs/raw/000404",
]
raw_root = next((p for p in raw_roots if p.exists()), None)
nwb_rows = []
if raw_root:
    from pynwb import NWBHDF5IO
    for f in sorted(raw_root.rglob("*.nwb")):
        with NWBHDF5IO(str(f), "r", load_namespaces=True) as io:
            nwb = io.read()
            for obj in nwb.objects.values():
                if type(obj).__name__ != "TimeSeries":
                    continue
                if getattr(obj, "name", "") not in {"cursor", "decoder_state", "spike_counts"}:
                    continue
                try: shape = tuple(obj.data.shape)
                except Exception: shape = "unknown"
                nwb_rows.append({
                    "file": f.name, "series": obj.name,
                    "unit": getattr(obj, "unit", ""),
                    "description": getattr(obj, "description", ""),
                    "rate_hz": getattr(obj, "rate", ""),
                    "conversion": getattr(obj, "conversion", ""),
                    "offset": getattr(obj, "offset", ""),
                    "shape": shape,
                })
with (OUT / "nwb_target_series.csv").open("w", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=["file","series","unit","description","rate_hz","conversion","offset","shape"])
    w.writeheader(); w.writerows(nwb_rows)

# Include the Phase-2 session manifest if present; it records target/rate/preprocessing.
manifest_candidates = [
    PARENT / "phase-2-datapipeline-outputs/neural_decoder/artifacts/session_manifest.csv",
    PARENT / "phase-2-datapipeline-outputs/neural_decoder/session_manifest.csv",
    ROOT / "kaggle_upload/neural-decoder-phase2/session_manifest.csv",
]
for p in manifest_candidates:
    if p.exists():
        shutil.copy2(p, OUT / "phase2_session_manifest.csv")
        break

# Inventory actual saved labels and scaling metadata without loading full signal arrays.
artifact_root = PARENT / "phase-2-datapipeline-outputs/neural_decoder/artifacts"
artifact_rows = []
if artifact_root.exists():
    for d in sorted(p for p in artifact_root.rglob("*") if p.is_dir()):
        files = {x.name: x for x in d.iterdir() if x.is_file()}
        if not any(n in files for n in ("Y_train.npy", "y_train.npy")):
            continue
        row = {"directory": str(d)}
        for name in ["Y_train.npy","Y_val.npy","Y_test.npy","velocity_mu.npy","velocity_sigma.npy",
                     "metadata_train.csv","metadata_val.csv","metadata_test.csv"]:
            p = files.get(name)
            if p is None:
                row[name] = "MISSING"
            elif p.suffix == ".npy":
                a = np.load(p, mmap_mode="r")
                row[name] = f"shape={a.shape}; dtype={a.dtype}"
            else:
                row[name] = f"rows={max(0,sum(1 for _ in p.open())-1)}"
        artifact_rows.append(row)
if artifact_rows:
    pd.DataFrame(artifact_rows).to_csv(OUT / "phase2_label_artifact_inventory.csv", index=False)

# 3) Session-paired analysis from original 117-run benchmark (no retraining).
result_candidates = [
    ROOT / "results/phase3_4_benchmark_final/all_experiments.csv",
    PARENT / "phase-3-4-models-outpus/phase3_4_benchmark_final/all_experiments.csv",
    ROOT / "kaggle_upload/neural-decoder-phase3-4-results/all_experiments.csv",
]
result_file = next((p for p in result_candidates if p.exists()), None)
stat_lines = []
if result_file:
    df = pd.read_csv(result_file)
    metric = "norm_r2_mean"
    wide = df.pivot(index=["subject", "session"], columns="model", values=metric).sort_index()
    desc = wide.agg(["mean", "std", "median", "min", "max"]).T
    desc.to_csv(OUT / "model_session_descriptives_norm_r2.csv")
    stat_lines += [f"Source: {result_file}", f"Rows={len(df)}; sessions={df.session.nunique()}; subjects={df.subject.nunique()}; models={df.model.nunique()}"]
    stat_lines += [f"Status counts: {df.status.value_counts().to_dict()}", f"Distinct run seeds={df.seed.nunique()}"]
    stat_lines += ["\nDescriptive normalized mean-axis R2 by model:\n" + desc.to_string(float_format=lambda x:f"{x:.4f}")]
    stat_lines += ["\nBy-animal normalized mean-axis R2:\n" + df.pivot_table(index="subject", columns="model", values=metric, aggfunc="mean").to_string(float_format=lambda x:f"{x:.4f}")]
    f = friedmanchisquare(*[wide[c].values for c in wide.columns])
    kendall_w = float(f.statistic / (len(wide) * (len(wide.columns)-1)))
    stat_lines += [f"\nFriedman repeated-measures test: Q={f.statistic:.6f}; df={len(wide.columns)-1}; p={f.pvalue:.8g}; Kendall_W={kendall_w:.4f}"]
    ref = "TCN-V1"
    rng = np.random.default_rng(42)
    pair_rows = []
    for model in wide.columns:
        if model == ref: continue
        delta = (wide[model] - wide[ref]).dropna().to_numpy()
        if len(delta) < 2: continue
        try: p = float(wilcoxon(delta, zero_method="wilcox", alternative="two-sided", method="auto").pvalue)
        except Exception: p = float("nan")
        boots = np.mean(rng.choice(delta, size=(30000, len(delta)), replace=True), axis=1)
        pair_rows.append({
            "candidate": model, "reference": ref, "n_sessions": len(delta),
            "mean_delta_candidate_minus_tcnv1": float(np.mean(delta)),
            "median_delta": float(np.median(delta)),
            "candidate_wins": int(np.sum(delta > 0)), "candidate_losses": int(np.sum(delta < 0)),
            "bootstrap_mean_delta_ci95_low": float(np.quantile(boots, .025)),
            "bootstrap_mean_delta_ci95_high": float(np.quantile(boots, .975)),
            "wilcoxon_p_unadjusted": p,
        })
    # Holm family-wise correction over the eight planned comparisons.
    valid = sorted([r for r in pair_rows if np.isfinite(r["wilcoxon_p_unadjusted"])], key=lambda r:r["wilcoxon_p_unadjusted"])
    running = 0.0
    m = len(valid)
    for i, r in enumerate(valid):
        running = max(running, min(1.0, (m-i)*r["wilcoxon_p_unadjusted"]))
        r["wilcoxon_p_holm"] = running
    for r in pair_rows:
        r.setdefault("wilcoxon_p_holm", np.nan)
    pd.DataFrame(pair_rows).to_csv(OUT / "paired_model_comparisons_vs_TCN_V1.csv", index=False)
    stat_lines += ["\nPaired comparisons: candidate minus TCN-V1 (session resampling; exploratory only):\n" + pd.DataFrame(pair_rows).to_string(index=False)]
    # Session counts, seed uniqueness, and split sizes.
    stat_lines += [f"\nUnique seeds={df.seed.nunique()} / runs={len(df)}. This is one run per session-model, not repeated seeds."]
    stat_lines += ["\nSplit-size summary by model:\n" + df.groupby("model")[["n_train","n_val","n_test"]].agg(["min","median","max"]).to_string()]
    stat_lines += ["\nInterpretation limit: only two animals (9 sessions monk_g; 4 monk_j). Session-level tests are exploratory and do not establish population-level animal generalization."]
else:
    stat_lines.append("Could not find all_experiments.csv in expected locations.")
(OUT / "statistical_strength_report.txt").write_text("\n".join(stat_lines))

# Capture environment and file locations.
summary = {
    "root": str(ROOT), "raw_nwb_root": str(raw_root) if raw_root else None,
    "nwb_target_rows": len(nwb_rows),
    "notebooks_found": [str(p) for p in notebooks if p.exists()],
    "benchmark_csv": str(result_file) if result_file else None,
    "label_artifact_sessions": len(artifact_rows),
}
(OUT / "inventory.json").write_text(json.dumps(summary, indent=2))

zip_path = ROOT / "results" / "gap_closure_evidence.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file(): z.write(p, p.relative_to(ROOT))
print(json.dumps(summary, indent=2))
print("\nCreated:", zip_path)
