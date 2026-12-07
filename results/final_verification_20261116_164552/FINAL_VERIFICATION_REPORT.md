# Final verification report

Generated: 2026-11-16T16:45:52

Repository: `/home/keerthi_kumar/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder`

This report is a verification snapshot, not proof of scientific validity by itself. A `PASS` means only the stated check passed.

## Repository and version control
```text
/home/keerthi_kumar/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder

```
```text
## No commits yet on main
AM .gitignore
AD PAPER_ARTIFACTS_README.md
AD PHASE8_DEBUG_SUMMARY.md
AM README.md
AD codebase_snapshot.txt
AD configs/project_defaults.json
A  cpp/CMakeLists.txt
A  cpp/include/neural_decoder.hpp
A  cpp/phase8/CMakeLists.txt
A  cpp/phase8/stream_server.cpp
A  cpp/src/main.cpp
A  create_paper_artifacts.py
AD data/README.md
A  deployment/deployment_manifest.json
AD docs/command_registry.md
AD docs/legacy_file_inventory.csv
AD docs/migration_plan.md
AD docs/reproduction.md
A  experiments/README.md
A  export/export_deploy.py
A  notebooks/README.md
A  notebooks/kaggle/01_phase2_dandi_000404_data_pipeline.ipynb
A  notebooks/kaggle/02_phase3_4_continuous_decoder_benchmark.ipynb
A  notebooks/kaggle/03_phase5_ablation_and_robustness_experiments.ipynb
AD paper/figures/figure_00_architecture.pdf
AD paper/figures/figure_02_model_performance.pdf
AD paper/figures/figure_02_model_performance.png
AD paper/figures/figure_02_model_performance.tif
AD paper/figures/figure_03_session_model_heatmap.pdf
AD paper/figures/figure_03_session_model_heatmap.png
AD paper/figures/figure_03_session_model_heatmap.tif
AD paper/figures/figure_04_accuracy_complexity_tradeoff.pdf
AD paper/figures/figure_04_accuracy_complexity_tradeoff.png
AD paper/figures/figure_04_accuracy_complexity_tradeoff.tif
AD paper/figures/figure_05_axis_specific_performance.pdf
AD paper/figures/figure_05_axis_specific_performance.png
AD paper/figures/figure_05_axis_specific_performance.tif
AD paper/figures/figure_06_temporal_context_ablation.pdf
AD paper/figures/figure_06_temporal_context_ablation.png
AD paper/figures/figure_06_temporal_context_ablation.tif
AD paper/figures/figure_07_channel_reduction.pdf
AD paper/figures/figure_07_channel_reduction.png
AD paper/figures/figure_07_channel_reduction.tif
AD paper/figures/figure_08_deployment_latency.pdf
AD paper/figures/figure_08_deployment_latency.png
AD paper/figures/figure_08_deployment_latency.tif
AD paper/figures/figure_includes.tex
AD paper/tables/benchmark_rows_standardized.csv
AD paper/tables/mean_velocity_session_metrics.csv
AD paper/tables/table_01_dataset_sessions.tex
AD paper/tables/table_02_decoder_performance.tex
AD paper/tables/table_03_axis_metrics.tex
AD paper/tables/table_04_complexity_tradeoff.tex
AD paper/tables/table_05_temporal_context.tex
AD paper/tables/table_06_channel_reduction.tex
AD paper/tables/table_07_cpu_runtime.tex
AD paper/tables/table_08_streaming_validation.tex
A  paper_artifacts/Neural-Decoding-2.pdf
A  paper_artifacts/figures/figure_00_architecture.pdf
A  paper_artifacts/figures/figure_02_model_performance.pdf
A  paper_artifacts/figures/figure_02_model_performance.png
A  paper_artifacts/figures/figure_02_model_performance.tif
A  paper_artifacts/figures/figure_03_session_model_heatmap.pdf
A  paper_artifacts/figures/figure_03_session_model_heatmap.png
A  paper_artifacts/figures/figure_03_session_model_heatmap.tif
A  paper_artifacts/figures/figure_04_accuracy_complexity_tradeoff.pdf
A  paper_artifacts/figures/figure_04_accuracy_complexity_tradeoff.png
A  paper_artifacts/figures/figure_04_accuracy_complexity_tradeoff.tif
A  paper_artifacts/figures/figure_05_axis_specific_performance.pdf
A  paper_artifacts/figures/figure_05_axis_specific_performance.png
A  paper_artifacts/figures/figure_05_axis_specific_performance.tif
A  paper_artifacts/figures/figure_06_temporal_context_ablation.pdf
A  paper_artifacts/figures/figure_06_temporal_context_ablation.png
A  paper_artifacts/figures/figure_06_temporal_context_ablation.tif
A  paper_artifacts/figures/figure_07_channel_reduction.pdf
A  paper_artifacts/figures/figure_07_channel_reduction.png
A  paper_artifacts/figures/figure_07_channel_reduction.tif
A  paper_artifacts/figures/figure_08_deployment_latency.pdf
A  paper_artifacts/figures/figure_08_deployment_latency.png
A  paper_artifacts/figures/figure_08_deployment_latency.tif
A  paper_artifacts/figures/figure_includes.tex
A  paper_artifacts/main.tex
A  paper_artifacts/references.md
A  paper_artifacts/tables/benchmark_rows_standardized.csv
A  paper_artifacts/tables/mean_velocity_session_metrics.csv
A  paper_artifacts/tables/table_01_dataset_sessions.tex
A  paper_artifacts/tables/table_02_decoder_performance.tex
A  paper_artifacts/tables/table_03_axis_metrics.tex
A  paper_artifacts/tables/table_04_complexity_tradeoff.tex
A  paper_artifacts/tables/table_05_temporal_context.tex
A  paper_artifacts/tables/table_06_channel_reduction.tex
A  paper_artifacts/tables/table_07_cpu_runtime.tex
A  paper_artifacts/tables/table_08_streaming_validation.tex
AM paper_artifacts_manifest.json
AM paper_artifacts_mean_velocity_validation.json
AD requirements/base.txt
AD requirements/dev.txt
AD results/ablations/phase5/LOCAL_COPY_PROVENANCE.txt
AD results/ablations/phase5/PHASE5_HANDOFF.md
AD results/ablations/phase5/environment_and_config.json
AD results/ablations/phase5/figures/accuracy_kaggle_latency_tradeoff.png
AD results/ablations/phase5/figures/accuracy_parameter_tradeoff.png
AD results/ablations/phase5/figures/channel_reduction_accuracy.png
AD results/ablations/phase5/figures/session_context_heatmap.png
AD results/ablations/phase5/figures/temporal_context_accuracy.png
AD results/ablations/phase5/reproducibility_manifest.json
AD results/ablations/phase5/run_summary.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session0/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session1/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session2/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session3/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session4/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session5/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session6/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session7/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_g/sub-monk-g_ses-session8/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session0/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session1/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session2/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_16/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_16/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_32/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_32/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/all_channels/none/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/all_channels/none/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_25pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_25pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_25pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_25pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_25pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_25pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_50pct/subsetseed_42/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_50pct/subsetseed_42/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_50pct/subsetseed_43/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_50pct/subsetseed_43/training_history.csv
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_50pct/subsetseed_44/metrics.json
AD results/ablations/phase5/runs/monk_j/sub-monk-j_ses-session3/context_64/channels_50pct/subsetseed_44/training_history.csv
AD results/ablations/phase5/tables/ablation_condition_summary.csv
AD results/ablations/phase5/tables/ablation_failures.csv
AD results/ablations/phase5/tables/ablation_metrics.csv
AD results/ablations/phase5/tables/ablation_metrics_partial.csv
AD results/ablations/phase5/tables/accuracy_latency_parameter_tradeoff.csv
AD results/ablations/phase5/tables/baseline_diagnostics.csv
AD results/ablations/phase5/tables/channel_reduction_statistics.csv
AD results/ablations/phase5/tables/channel_subset_seed_variability.csv
AD results/ablations/phase5/tables/existing_all_experiments.csv
AD results/ablations/phase5/tables/existing_benchmark_audit.json
AD results/ablations/phase5/tables/existing_benchmark_matrix_physical_mae_mean.csv
AD results/ablations/phase5/tables/existing_benchmark_matrix_physical_r2_mean.csv
AD results/ablations/phase5/tables/existing_benchmark_matrix_physical_r_mean.csv
AD results/ablations/phase5/tables/existing_benchmark_matrix_physical_rmse_mean.csv
AD results/ablations/phase5/tables/existing_benchmark_model_summary.csv
AD results/ablations/phase5/tables/matrix_mae_mean.csv
AD results/ablations/phase5/tables/matrix_nrmse_mean.csv
AD results/ablations/phase5/tables/matrix_r2_mean.csv
AD results/ablations/phase5/tables/matrix_r_mean.csv
AD results/ablations/phase5/tables/matrix_rmse_mean.csv
AD results/ablations/phase5/tables/phase2_artifact_audit.csv
AD results/ablations/phase5/tables/phase5_acceptance.json
AD results/ablations/phase5/tables/session_condition_metrics.csv
AD results/ablations/phase5/tables/target_lag1_autocorrelation.csv
AD results/ablations/phase5/tables/temporal_context_statistics.csv
AD results/ablations/phase5/tables/training_history_all.csv
AM results/final_target_units_audit/FINAL_TARGET_UNITS_AUDIT.json
AM results/final_target_units_audit/FINAL_TARGET_UNITS_AUDIT.md
AM results/final_target_units_audit/phase34_mean_velocity_prediction_audit.csv
AM results/final_target_units_audit/preprocessing_source_keyword_hits.csv
AM results/mean_velocity_diagnosis/MEAN_VELOCITY_DIAGNOSIS.md
AM results/mean_velocity_diagnosis/mean_velocity_diagnosis.json
A  results/mean_velocity_diagnosis/mean_velocity_metrics_from_csv.csv
AM results/mean_velocity_diagnosis/mean_velocity_prediction_audit.csv
A  results/mean_velocity_diagnosis/mean_velocity_source_rows.csv
AD results/system_profiling/system_benchmarks/20261010_121211/SYSTEMS_BENCHMARK_REPORT.md
AD results/system_profiling/system_benchmarks/20261010_121211/final_benchmark_manifest.json
AD results/system_profiling/system_benchmarks/20261010_121211/git_commit.txt
AD results/system_profiling/system_benchmarks/20261010_121211/git_status_before.txt
AD results/system_profiling/system_benchmarks/20261010_121211/lscpu.txt
AD results/system_profiling/system_benchmarks/20261010_121211/meminfo_start.txt
AD results/system_profiling/system_benchmarks/20261010_121211/paper_ready_runtime_table.csv
AD results/system_profiling/system_benchmarks/20261010_121211/paper_ready_streaming_table.csv
AD results/system_profiling/system_benchmarks/20261010_121211/runtime/environment.json
AD results/system_profiling/system_benchmarks/20261010_121211/runtime/latency_samples.csv
AD results/system_profiling/system_benchmarks/20261010_121211/runtime/pytorch_onnx_equivalence.json
AD results/system_profiling/system_benchmarks/20261010_121211/runtime/runtime_benchmark_summary.json
AD results/system_profiling/system_benchmarks/20261010_121211/streaming/cpp_server_summary.json
AD results/system_profiling/system_benchmarks/20261010_121211/streaming/resource_usage_samples.csv
AD results/system_profiling/system_benchmarks/20261010_121211/streaming/sender_timing.csv
AD results/system_profiling/system_benchmarks/20261010_121211/streaming/server_workdir/results/phase8/phase8_server_summary.json
AD results/system_profiling/system_benchmarks/20261010_121211/streaming/server_workdir/results/phase8/phase8_summary.json
AD results/system_profiling/system_benchmarks/20261010_121211/streaming/server_workdir/results/phase8/stream_log.csv
AD results/system_profiling/system_benchmarks/20261010_121211/streaming/stream_chain_summary.json
AD results/system_profiling/system_benchmarks/20261010_121211/streaming/stream_log.csv
AD results/system_profiling/system_benchmarks/20261010_121211/streaming/streaming_benchmark_summary.json
AD results/system_profiling/system_benchmarks/20261010_121211/uname.txt
AD results/system_profiling/system_benchmarks/latest
AD results/system_profiling/system_benchmarks/streaming_smoke_20261010_135327/cpp_server_summary.json
AD results/system_profiling/system_benchmarks/streaming_smoke_20261010_135327/resource_usage_samples.csv
AD results/system_profiling/system_benchmarks/streaming_smoke_20261010_135327/sender_timing.csv
AD results/system_profiling/system_benchmarks/streaming_smoke_20261010_135327/server_workdir/results/phase8/phase8_server_summary.json
AD results/system_profiling/system_benchmarks/streaming_smoke_20261010_135327/server_workdir/results/phase8/stream_log.csv
AD results/system_profiling/system_benchmarks/streaming_smoke_20261010_135327/stream_chain_summary.json
AD results/system_profiling/system_benchmarks/streaming_smoke_20261010_135327/stream_log.csv
AD results/system_profiling/system_benchmarks/streaming_smoke_20261010_135327/streaming_benchmark_summary.json
A  scripts/analyze_phase8.py
A  scripts/benchmark_runtime.py
A  scripts/benchmark_streaming.py
A  scripts/build_phase8.sh
A  scripts/further_research_experiments.py
A  scripts/install_phase8_deps.sh
A  scripts/make_final_report.py
A  scripts/phase8_protocol.py
A  scripts/phase8_visualizer.py
AD scripts/phase8_visualizer_buggy.py
A  scripts/phase8_visualizer_final.py
AD scripts/phase8_visualizer_v2.py
A  scripts/prepare_research_artifacts.sh
A  scripts/run_phase8.sh
A  scripts/run_phase8_final.sh
A  scripts/run_system_benchmarks.sh
A  scripts/stream_sender.py
?? CITATION.cff
?? LICENSE
?? archive/
?? nrd_final_verification.py
?? results/phase8_live_20261116_132206/

```
Latest commit:
```text
fatal: your current branch 'main' does not have any commits yet

```

## Runtime environment
- Python: `3.11.14`
- Platform: `Linux-7.2.8-arch1-2-x86_64-with-glibc2.44`
- Processor: ``
```text
numpy: 2.4.6
pandas: 3.0.6
scipy: NOT AVAILABLE (ModuleNotFoundError: No module named 'scipy')
sklearn: NOT AVAILABLE (ModuleNotFoundError: No module named 'sklearn')
torch: 2.14.1+cpu
onnx: 1.23.1
onnxruntime: 1.30.0
pynwb: NOT AVAILABLE (ModuleNotFoundError: No module named 'pynwb')
h5py: NOT AVAILABLE (ModuleNotFoundError: No module named 'h5py')
```
```text
No broken requirements found.

```

## Source and artifact integrity

## Manuscript asset completeness (no manuscript edits)

## Deployment artifact and ONNX inference check

## C++ deployment build and linkage
```text
	linux-vdso.so.1 (0x00007f8473f66000)
	libonnxruntime.so.1 => /usr/lib/libonnxruntime.so.1 (0x00007f8472600000)
	libstdc++.so.6 => /usr/lib/libstdc++.so.6 (0x00007f8472200000)
	libm.so.6 => /usr/lib/libm.so.6 (0x00007f84720c9000)
	libgcc_s.so.1 => /usr/lib/libgcc_s.so.1 (0x00007f8473ed4000)
	libc.so.6 => /usr/lib/libc.so.6 (0x00007f8471e00000)
	libprotobuf-lite.so.36.1.0 => /usr/lib/libprotobuf-lite.so.36.1.0 (0x00007f8472501000)
	libcpuinfo.so => /usr/lib/libcpuinfo.so (0x00007f8473ec4000)
	/lib64/ld-linux-x86-64.so.2 => /usr/lib64/ld-linux-x86-64.so.2 (0x00007f8473f68000)
	libutf8_validity.so.36.1.0 => /usr/lib/libutf8_validity.so.36.1.0 (0x00007f8473ebf000)
	libabsl_log_internal_check_op.so.2608.0.0 => /usr/lib/libabsl_log_internal_check_op.so.2608.0.0 (0x00007f8473eb6000)
	libabsl_log_internal_message.so.2608.0.0 => /usr/lib/libabsl_log_internal_message.so.2608.0.0 (0x00007f84724f2000)
	libabsl_log_internal_nullguard.so.2608.0.0 => /usr/lib/libabsl_log_internal_nullguard.so.2608.0.0 (0x00007f8473eaf000)
	libabsl_raw_hash_set.so.2608.0.0 => /usr/lib/libabsl_raw_hash_set.so.2608.0.0 (0x00007f84724e7000)
	libabsl_status.so.2608.0.0 => /usr/lib/libabsl_status.so.2608.0.0 (0x00007f84724db000)
	libabsl_cord.so.2608.0.0 => /usr/lib/libabsl_cord.so.2608.0.0 (0x00007f84720b0000)
	libabsl_cordz_info.so.2608.0.0 => /usr/lib/libabsl_cordz_info.so.2608.0.0 (0x00007f84724d4000)
	libabsl_cord_internal.so.2608.0.0 => /usr/lib/libabsl_cord_internal.so.2608.0.0 (0x00007f84720a1000)
	libabsl_hash.so.2608.0.0 => /usr/lib/libabsl_hash.so.2608.0.0 (0x00007f847209c000)
	libabsl_synchronization.so.2608.0.0 => /usr/lib/libabsl_synchronization.so.2608.0.0 (0x00007f847208a000)
	libabsl_str_format_internal.so.2608.0.0 => /usr/lib/libabsl_str_format_internal.so.2608.0.0 (0x00007f847206b000)
	libabsl_strings.so.2608.0.0 => /usr/lib/libabsl_strings.so.2608.0.0 (0x00007f8472045000)
	libabsl_int128.so.2608.0.0 => /usr/lib/libabsl_int128.so.2608.0.0 (0x00007f847203e000)
	libabsl_throw_delegate.so.2608.0.0 => /usr/lib/libabsl_throw_delegate.so.2608.0.0 (0x00007f8472038000)
	libabsl_raw_logging_internal.so.2608.0.0 => /usr/lib/libabsl_raw_logging_internal.so.2608.0.0 (0x00007f8472033000)
	libabsl_leak_check.so.2608.0.0 => /usr/lib/libabsl_leak_check.so.2608.0.0 (0x00007f847202e000)
	libabsl_examine_stack.so.2608.0.0 => /usr/lib/libabsl_examine_stack.so.2608.0.0 (0x00007f8472029000)
	libabsl_log_internal_format.so.2608.0.0 => /usr/lib/libabsl_log_internal_format.so.2608.0.0 (0x00007f8472024000)
	libabsl_log_internal_structured_proto.so.2608.0.0 => /usr/lib/libabsl_log_internal_structured_proto.so.2608.0.0 (0x00007f8471dfb000)
	libabsl_strerror.so.2608.0.0 => /usr/lib/libabsl_strerror.so.2608.0.0 (0x00007f8471df6000)
	libabsl_log_internal_log_sink_set.so.2608.0.0 => /usr/lib/libabsl_log_internal_log_sink_set.so.2608.0.0 (0x00007f8471df0000)
	libabsl_log_internal_globals.so.2608.0.0 => /usr/lib/libabsl_log_internal_globals.so.2608.0.0 (0x00007f8471deb000)
	libabsl_log_globals.so.2608.0.0 => /usr/lib/libabsl_log_globals.so.2608.0.0 (0x00007f8471de3000)
	libabsl_log_internal_proto.so.2608.0.0 => /usr/lib/libabsl_log_internal_proto.so.2608.0.0 (0x00007f8471dde000)
	libabsl_time.so.2608.0.0 => /usr/lib/libabsl_time.so.2608.0.0 (0x00007f8471dca000)
	libabsl_strings_internal.so.2608.0.0 => /usr/lib/libabsl_strings_internal.so.2608.0.0 (0x00007f8471dc4000)
	libabsl_base.so.2608.0.0 => /usr/lib/libabsl_base.so.2608.0.0 (0x00007f8471dbe000)
	libabsl_hashtablez_sampler.so.2608.0.0 => /usr/lib/libabsl_hashtablez_sampler.so.2608.0.0 (0x00007f8471db6000)
	libabsl_crc_cord_state.so.2608.0.0 => /usr/lib/libabsl_crc_cord_state.so.2608.0.0 (0x00007f8471daf000)
	libabsl_cordz_functions.so.2608.0.0 => /usr/lib/libabsl_cordz_functions.so.2608.0.0 (0x00007f8471daa000)
	libabsl_cordz_handle.so.2608.0.0 => /usr/lib/libabsl_cordz_handle.so.2608.0.0 (0x00007f8471da5000)
	libabsl_stacktrace.so.2608.0.0 => /usr/lib/libabsl_stacktrace.so.2608.0.0 (0x00007f8471da0000)
	libabsl_city.so.2608.0.0 => /usr/lib/libabsl_city.so.2608.0.0 (0x00007f8471d99000)
	libabsl_kernel_timeout_internal.so.2608.0.0 => /usr/lib/libabsl_kernel_timeout_internal.so.2608.0.0 (0x00007f8471d94000)
	libabsl_tracing_internal.so.2608.0.0 => /usr/lib/libabsl_tracing_internal.so.2608.0.0 (0x00007f8471d8f000)
	libabsl_malloc_internal.so.2608.0.0 => /usr/lib/libabsl_malloc_internal.so.2608.0.0 (0x00007f8471d88000)
	libabsl_spinlock_wait.so.2608.0.0 => /usr/lib/libabsl_spinlock_wait.so.2608.0.0 (0x00007f8471d83000)
	libabsl_symbolize.so.2608.0.0 => /usr/lib/libabsl_symbolize.so.2608.0.0 (0x00007f8471d79000)
	libabsl_log_sink.so.2608.0.0 => /usr/lib/libabsl_log_sink.so.2608.0.0 (0x00007f8471d74000)
	libabsl_time_zone.so.2608.0.0 => /usr/lib/libabsl_time_zone.so.2608.0.0 (0x00007f8471d59000)
	libabsl_crc32c.so.2608.0.0 => /usr/lib/libabsl_crc32c.so.2608.0.0 (0x00007f8471d53000)
	libabsl_exponential_biased.so.2608.0.0 => /usr/lib/libabsl_exponential_biased.so.2608.0.0 (0x00007f8471d4c000)
	libabsl_debugging_internal.so.2608.0.0 => /usr/lib/libabsl_debugging_internal.so.2608.0.0 (0x00007f8471d45000)
	libabsl_demangle_internal.so.2608.0.0 => /usr/lib/libabsl_demangle_internal.so.2608.0.0 (0x00007f8471d38000)
	libabsl_crc_internal.so.2608.0.0 => /usr/lib/libabsl_crc_internal.so.2608.0.0 (0x00007f8471d32000)
	libabsl_demangle_rust.so.2608.0.0 => /usr/lib/libabsl_demangle_rust.so.2608.0.0 (0x00007f8471d2b000)
	libabsl_decode_rust_punycode.so.2608.0.0 => /usr/lib/libabsl_decode_rust_punycode.so.2608.0.0 (0x00007f8471d24000)
	libabsl_utf8_for_code_point.so.2608.0.0 => /usr/lib/libabsl_utf8_for_code_point.so.2608.0.0 (0x00007f8471d1f000)

```
```text
CMake Error: The current CMakeCache.txt directory /home/keerthi_kumar/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/build_phase8/CMakeCache.txt is different than the directory <LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/build_phase8 where CMakeCache.txt was created. This may result in binaries being created in the wrong place. If you are not sure, reedit the CMakeCache.txt
[0/1] Re-running CMake...
CMake Error: The source directory "/home/keerthi_kumar/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/build_phase8/<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/phase8" does not exist.
Specify --help for usage, or press the help button on the CMake GUI.
FAILED: [code=1] build.ninja <LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/build_phase8/cmake_install.cmake 
/usr/bin/cmake --regenerate-during-build -S"<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/phase8" -B"<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/build_phase8"
ninja: error: rebuilding 'build.ninja': subcommand failed

```

## Raw NWB target-unit provenance audit

## Training and preprocessing configuration evidence

## Existing Phase 8 evidence inventory

## Verification result summary
| Status | Count |
|---|---:|
| PASS | 29 |
| WARN | 7 |
| FAIL | 2 |
| MANUAL | 0 |

| Check | Status | Detail |
|---|---|---|
| Git root matches current repository | PASS | /home/keerthi_kumar/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder |
| Git status available | PASS | ## No commits yet on main AM .gitignore AD PAPER_ARTIFACTS_README.md AD PHASE8_DEBUG_SUMMARY.md AM README.md AD codebase_snapshot.txt AD configs/project_defaults.json A  cpp/CMakeLists.txt A  cpp/include/neural_decoder.hpp A  cpp/phase8/CMakeLists.txt A  cpp/phase8/stream_server.cpp A  cpp/src/main.cpp A  create_paper_artifacts.py AD data/README.md A  deployment/deployment_manifest.json AD docs/command_registry.md AD docs/legacy_file_inventory.csv AD docs/migration_plan.md AD docs/reproduction.md A  experiments/README.md A  export/export_deploy.py A  notebooks/README.md A  notebooks/kaggle/01_phase2_dandi_000404_data_pipeline.ipynb A  notebooks/kaggle/02_phase3_4_continuous_decoder_benchmark.ipynb A  notebooks/kaggle/03_phase5_ablation_and_robustness_experiments.ipynb AD paper/figures/figure_00_architecture.pdf AD paper/figures/figure_02_model_performance.pdf AD paper/figures/figure_02_m |
| Python package numpy | PASS | numpy: 2.4.6 |
| Python package pandas | PASS | pandas: 3.0.6 |
| Python package scipy | WARN | scipy: NOT AVAILABLE (ModuleNotFoundError: No module named 'scipy') |
| Python package sklearn | WARN | sklearn: NOT AVAILABLE (ModuleNotFoundError: No module named 'sklearn') |
| Python package torch | PASS | torch: 2.14.1+cpu |
| Python package onnx | PASS | onnx: 1.23.1 |
| Python package onnxruntime | PASS | onnxruntime: 1.30.0 |
| Python package pynwb | WARN | pynwb: NOT AVAILABLE (ModuleNotFoundError: No module named 'pynwb') |
| Python package h5py | WARN | h5py: NOT AVAILABLE (ModuleNotFoundError: No module named 'h5py') |
| pip dependency consistency | PASS | No broken requirements found. |
| Python AST syntax | PASS | 11 files checked; no syntax errors |
| Notebook JSON validity | PASS | 3 notebooks checked; valid |
| JSON validity | PASS | 145 JSON files checked; valid |
| CSV inventory generated | PASS | 160 CSV files; see csv_inventory.txt |
| LaTeX referenced assets | FAIL | 16 references; missing=['paper_artifacts/tables/table_01_dataset_sessions.tex', 'figure_00_architecture.pdf', 'figure_02_model_performance.pdf', 'figure_03_session_model_heatmap.pdf', 'paper_artifacts/tables/table_02_decoder_performance.tex', 'figure_05_axis_specific_performance.pdf', 'paper_artifacts/tables/table_03_axis_metrics.tex', 'figure_04_accuracy_complexity_tradeoff.pdf', 'paper_artifacts/tables/table_04_complexity_tradeoff.tex', 'figure_06_temporal_context_ablation.pdf', 'paper_artifacts/tables/table_05_temporal_context.tex', 'figure_07_channel_reduction.pdf', 'paper_artifacts/tables/table_06_channel_reduction.tex', 'figure_08_deployment_latency.pdf', 'paper_artifacts/tables/table_07_cpu_runtime.tex', 'paper_artifacts/tables/table_08_streaming_validation.tex'] |
| Paper figures present | PASS | 23 files |
| Paper tables present | PASS | 10 files |
| Common manuscript placeholders | WARN | 1 hits; inspect manuscript_placeholder_hits.txt |
| Deployment manifest JSON | PASS | parsed |
| Artifact deployment/model/tcn_v1.onnx | PASS | 365596 bytes |
| Artifact deployment/model/tcn_v1.pt | PASS | 311593 bytes |
| Artifact deployment/golden/stream_windows_counts.npy | PASS | 12730496 bytes |
| Artifact deployment/golden/stream_reference_prediction.npy | PASS | 19072 bytes |
| Artifact deployment/stats/neural_mu.bin | PASS | 84 bytes |
| Artifact deployment/stats/neural_sigma.bin | PASS | 84 bytes |
| Artifact deployment/stats/velocity_mu.bin | PASS | 8 bytes |
| Artifact deployment/stats/velocity_sigma.bin | PASS | 8 bytes |
| ONNX Runtime session creation | PASS | providers=['CPUExecutionProvider']; inputs=[('input', [1, 64, 21], 'tensor(float)')]; outputs=[('velocity', [1, 2], 'tensor(float)')] |
| ONNX vs stored golden prediction | WARN | Inference was attempted, but stored reference equivalence was not established. Inspect onnx_golden_test.txt; do not claim equivalence. |
| C++ stream server executable | PASS | 147456 bytes |
| C++ dynamic library resolution | PASS | linux-vdso.so.1 (0x00007f8473f66000) 	libonnxruntime.so.1 => /usr/lib/libonnxruntime.so.1 (0x00007f8472600000) 	libstdc++.so.6 => /usr/lib/libstdc++.so.6 (0x00007f8472200000) 	libm.so.6 => /usr/lib/libm.so.6 (0x00007f84720c9000) 	libgcc_s.so.1 => /usr/lib/libgcc_s.so.1 (0x00007f8473ed4000) 	libc.so.6 => /usr/lib/libc.so.6 (0x00007f8471e00000) 	libprotobuf-lite.so.36.1.0 => /usr/lib/libprotobuf-lite.so.36.1.0 (0x00007f8472501000) 	libcpuinfo.so => /usr/lib/libcpuinfo.so (0x00007f8473ec4000) 	/lib64/ld-linux-x86-64.so.2 => /usr/lib64/ld-linux-x86-64.so.2 (0x00007f8473f68000) 	libutf8_validity.so.36.1.0 => /usr/lib/libutf8_validity.so.36.1.0 (0x00007f8473ebf000) 	libabsl_log_internal_check_op.so.2608.0.0 => /usr/lib/libabsl_log_internal_check_op.so.2608.0.0 (0x00007f8473eb6000) 	libabsl_log_i |
| C++ CMake rebuild | FAIL | source directory "/home/keerthi_kumar/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/build_phase8/<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/phase8" does not exist. Specify --help for usage, or press the help button on the CMake GUI. FAILED: [code=1] build.ninja <LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/build_phase8/cmake_install.cmake  /usr/bin/cmake --regenerate-during-build -S"<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/phase8" -B"<LOCAL_HOME>/Research/Real-time Causal Intracortical Neural Decoder/realtime-neural-decoder/cpp/build_phase8" ninja: error: rebuilding 'build.ninja': subcommand failed |
| Raw NWB dataset location | PASS | /home/keerthi_kumar/Research/Real-time Causal Intracortical Neural Decoder/phase-2-datapipeline-outputs/neural_decoder/raw/000404; files=13 |
| NWB metadata extraction | WARN | pynwb not installed. Install with: python -m pip install pynwb |
| Training/config evidence index | PASS | 774 matching lines indexed; inspect training_preprocessing_config_hits.txt |
| Phase 8 artifacts present | PASS | 11 files inventoried with SHA-256 |

## Mandatory interpretation before manuscript use

1. Do not treat this script's `PASS` as proof of data split integrity, absence of leakage, or correct scientific interpretation.
2. The NWB audit extracts metadata and bounded samples. A human must identify the exact target series used by the Phase 2 pipeline and verify the transformation into the model's target labels for every session.
3. The ONNX check only passes equivalence when the inferred preprocessing and output scaling match the stored reference within tolerance. A `WARN` is not equivalence evidence.
4. Session is the repeated-measures unit for the 13-session benchmark, not each model run/window. There are only two animals; do not make broad population-level claims from 13 nested sessions.
5. Do not claim cross-session or cross-subject generalization: the described experiment trains session-specific models.
6. Do not report a fresh latency figure from this audit. Use a separately logged benchmark with hardware, timing boundary, warm-up, sample count, and percentile calculation specified.
