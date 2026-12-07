# Experiments

This directory is the working area for experiment execution and runtime validation.

## Subdirectories

- `benchmark/` — benchmark and comparison runs
- `ablations/` — ablation studies and sensitivity analyses
- `system_profiling/` — timing, latency, and local profiling outputs

## Workflow

1. Use the Kaggle notebook to generate benchmark outputs and exported result tables.
2. Copy or export those outputs into `results/`.
3. Run local validation with the C++ and benchmarking scripts under `scripts/`.
4. Keep results in clearly time-stamped or experiment-labeled folders.

## Goal

The experiments directory is for ongoing work and should remain separate from the historical notebook archive in `notebooks/archive/`.
