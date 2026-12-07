# Mean Velocity baseline diagnosis

- Benchmark CSV: `<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/phase-3-4-models-outpus/phase3_4_benchmark_final/all_experiments.csv`
- Mean Velocity CSV rows: **13**
- Mean Velocity run metric records found: **13**
- Raw prediction pairs successfully audited: **13**
- Pairs constant in both axes: **13**
- Pairs with stored zero Pearson r in both axes: **13**

## Interpretation

CONFIRMED_FROM_SAVED_ARRAYS: constant predictions make Pearson r mathematically undefined; the current safe_r implementation maps this to 0.0, creating zero-height bars.

The implementation defines Mean Velocity as a repeated training-target mean vector. A constant prediction has zero variance, so Pearson r is mathematically undefined. The existing `safe_r()` routine converts that case to 0.0, which produces zero-height bars in a Pearson-r plot.

## Suggested publication handling

1. Report Pearson r for this baseline as N/A/undefined, with a footnote explaining the constant prediction.
2. Keep valid per-axis R², RMSE and MAE results, recomputed from the stored physical-unit test arrays.
3. Do not replace undefined Pearson r with an invented nonzero value. Do not delete the baseline from other valid metrics.
4. If the audit shows inconsistent stored metrics, stop figure regeneration until the session-level mismatch is understood.

## Files produced

- `mean_velocity_source_rows.csv` — original CSV rows.
- `mean_velocity_metrics_from_csv.csv` — key CSV metrics.
- `mean_velocity_prediction_audit.csv` — saved-array diagnostics by session.
- `mean_velocity_diagnosis.json` — machine-readable summary.
