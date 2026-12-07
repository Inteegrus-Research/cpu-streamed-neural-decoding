# Accuracy–Latency Trade-offs in Continuous Intracortical Kinematic Decoding

**A causal temporal convolutional network benchmark with real-time CPU deployment**

This repository contains the experimental artifacts, model deployment files,
C++ streaming implementation, benchmark results and manuscript materials for
a study of continuous intracortical kinematic decoding.

## Research objective

The project investigates the accuracy, computational cost and inference
latency trade-offs of causal temporal convolutional networks (TCNs) against
alternative neural decoders for continuous cursor-velocity prediction.

The benchmark uses public intracortical neural recordings from DANDI 000404.
The experiments are organized around individual recording sessions; they
should not be interpreted as cross-session or cross-subject generalization.

## Experimental overview

- Neural input: binned spike-count sequences.
- Binning interval: 20 ms (50 Hz).
- Temporal context: 64 bins (1.28 s) for the primary configuration.
- Prediction target: two-dimensional cursor velocity.
- Evaluation: trial-level train/validation/test partitioning.
- Benchmark: 13 recording sessions and 9 decoder configurations per session.
- Ablations: temporal context and input-channel reduction.
- Deployment: exported ONNX/PyTorch model and C++ streaming runtime.

The Phase 5 experiment bundle includes 117 benchmark/ablation runs and
additional context/channel-reduction experiments.

## Repository map

| Path | Contents |
|---|---|
| `notebooks/kaggle/` | Ordered data pipeline, model benchmark and ablation notebooks |
| `scripts/` | Benchmark, reporting, runtime and experiment scripts |
| `cpp/` | C++ streaming server and build configuration |
| `deployment/` | Exported model, normalization statistics, golden inputs and manifest |
| `results/` | Benchmark, ablation, audit and streaming-validation outputs |
| `paper_artifacts/` | Manuscript source, figures, tables and references |
| `configs/` | Project configuration |
| `docs/reproduction.md` | Environment setup and reproduction instructions |
| `requirements/` | Python dependency specifications |
| `archive/` | Retained legacy scripts, not part of the primary workflow |

## Quick start

```bash
git clone <YOUR_PUBLIC_REPOSITORY_URL>
cd realtime-neural-decoder

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements/base.txt
```

For development and tests:

```bash
python -m pip install -r requirements/dev.txt
```

See [docs/reproduction.md](docs/reproduction.md) before running experiments.

## Notebook execution order

Run these notebooks in order on Kaggle:

1. `01_phase2_dandi_000404_data_pipeline.ipynb`
2. `02_phase3_4_continuous_decoder_benchmark.ipynb`
3. `03_phase5_ablation_and_robustness_experiments.ipynb`

Configure the dataset input paths in the Kaggle environment. Large raw datasets
and intermediate data are intentionally not committed to this repository.

## Existing deployment artifacts

The repository includes the trained model exports and the C++ streaming
implementation. The deployment manifest and golden test inputs are provided
under `deployment/`.

The C++ build is generated locally; compiled binaries and build directories
are not source artifacts and are not committed.

## Important interpretation limits

- The data are public non-human neural recordings.
- Models are evaluated per recording session; cross-session generalization
  is not established.
- Physical error comparisons across subjects require careful interpretation
  of the original target units and preprocessing.
- Streaming tests validate a software/runtime pipeline on the tested machine.
  They do not establish implant, clinical, or human real-time performance.
- The UDP streaming demonstration is not an independent clinical evaluation.

## Citation

See [CITATION.cff](CITATION.cff) and the manuscript references in
`paper_artifacts/references.md`.

## License

Code is released under the MIT License. Dataset terms remain those of the
original dataset provider. See `LICENSE`.
