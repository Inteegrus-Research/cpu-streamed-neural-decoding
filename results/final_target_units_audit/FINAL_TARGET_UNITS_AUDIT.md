# Final target-units and scaling audit

- Root: `<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder`
- Phase 2: `<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/phase-2-datapipeline-outputs`
- Phase 3–4: `<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/phase-3-4-models-outpus/phase3_4_benchmark_final`
- Raw NWB root: `<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/phase-2-datapipeline-outputs/raw/000404`

## Summary

- Mean Velocity audit: `COMPLETED`; 13 rows; output `<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/results/final_target_units_audit/phase34_mean_velocity_prediction_audit.csv`.
- Preprocessing keyword hits: 223; inspect `preprocessing_source_keyword_hits.csv`.
- NWB metadata audit: `RAW_ROOT_NOT_FOUND`; ? files found.

## Interpretation guardrails

- Matching saved and recomputed metrics establishes arithmetic consistency only.
- Large differences in target scale between animals are not proof of a unit error.
- Before pooling physical RMSE/MAE, verify the original NWB variable units and every preprocessing transformation.
- If the original target variable is position and velocity is derived, verify the time base and differencing formula.
- If units/conversion cannot be established, do not claim cross-session physical-error comparability.

## Files

- `FINAL_TARGET_UNITS_AUDIT.json` — machine-readable summary.
- `nwb_target_metadata.json` / `nwb_kinematic_series.csv` — NWB series metadata, when pynwb is installed.
- `preprocessing_source_keyword_hits.csv` — target/scaling-related source and manifest lines.
- `phase34_mean_velocity_prediction_audit.csv` — saved prediction stats and recomputed error metrics.
