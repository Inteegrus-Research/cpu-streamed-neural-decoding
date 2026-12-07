#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_HOME="$(cd "$ROOT/.." && pwd)"
PYTHON="${NRD_PYTHON:-$ROOT/../venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3 || true)"
[[ -n "$PYTHON" && -x "$PYTHON" ]] || { echo "Could not locate Python. Set NRD_PYTHON=/path/to/python" >&2; exit 2; }

# Tunables (defaults match the planned controlled benchmark).
WARMUP="${NRD_BENCH_WARMUP:-500}"
REPEATS="${NRD_BENCH_REPEATS:-10000}"
CYCLES="${NRD_BENCH_CYCLES:-30000}"   # 10 minutes nominal at 50 Hz
RATE="${NRD_BENCH_RATE:-50}"
DEADLINE_MS="${NRD_BENCH_DEADLINE_MS:-20}"

# Put BLAS/OMP on a known single-thread setting for repeatability.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

"$PYTHON" - <<'PY'
import numpy, torch, onnxruntime
print("Python dependencies:", "numpy", numpy.__version__, "torch", torch.__version__, "onnxruntime", onnxruntime.__version__)
PY

"$ROOT/scripts/prepare_research_artifacts.sh"

RUN_ID="$(date +%Y%m%d_%H%M%S)"
BASE="$ROOT/results/system_benchmarks"
OUT="$BASE/$RUN_ID"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

printf '\n============================================================\n'
printf 'NEURAL DECODER FINAL LOCAL SYSTEMS BENCHMARK\n'
printf '============================================================\n'
printf 'Repository : %s\nRun ID     : %s\nPython     : %s\nCycles     : %s @ %s Hz (nominal %.1f minutes)\n' \
  "$ROOT" "$RUN_ID" "$PYTHON" "$CYCLES" "$RATE" "$(awk -v n="$CYCLES" -v r="$RATE" 'BEGIN{print n/r/60}')"

git -C "$ROOT" status --short > "$OUT/git_status_before.txt" 2>&1 || true
git -C "$ROOT" rev-parse HEAD > "$OUT/git_commit.txt" 2>&1 || true
uname -a > "$OUT/uname.txt"
(lscpu || true) > "$OUT/lscpu.txt" 2>&1
(cat /proc/meminfo || true) > "$OUT/meminfo_start.txt"

# Compile the existing deployed ONNX Runtime server; no ML retraining is done.
echo "[1/4] Build/check C++ ONNX Runtime server"
bash "$ROOT/scripts/build_phase8.sh"

# Runtime latency / equivalence.
echo "[2/4] PyTorch-versus-ONNX equivalence and controlled local CPU latency"
"$PYTHON" "$ROOT/scripts/benchmark_runtime.py" \
  --root "$ROOT" --out "$OUT/runtime" --warmup "$WARMUP" --repeats "$REPEATS" \
  --deadline-ms "$DEADLINE_MS" --ort-threads 1

# Sustained UDP streaming. Runs in an isolated working directory and will NOT
# delete or overwrite the existing results/phase8 demo outputs.
echo "[3/4] Paced C++/ONNX streaming and resource benchmark"
"$PYTHON" "$ROOT/scripts/benchmark_streaming.py" \
  --root "$ROOT" --out "$OUT/streaming" \
  --cycles "$CYCLES" --rate "$RATE" --deadline-ms "$DEADLINE_MS"

# Run the existing Phase-8 analysis on the isolated benchmark log as a second
# independent summary, when the project already contains that analyzer.
if [[ -f "$ROOT/scripts/analyze_phase8.py" ]]; then
  echo "[4/4] Existing Phase-8 analyzer and consolidated paper report"
  "$PYTHON" "$ROOT/scripts/analyze_phase8.py" \
    --log "$OUT/streaming/server_workdir/results/phase8/stream_log.csv" \
    --order "$OUT/streaming/stream_source_order.npy" \
    --truth "$ROOT/deployment/golden/stream_true_velocity.npy" \
    --reference "$ROOT/deployment/golden/stream_reference_prediction.npy" \
    --deadline-us "$(awk -v ms="$DEADLINE_MS" 'BEGIN{print ms*1000}')" || true
else
  echo "WARNING: scripts/analyze_phase8.py not found; custom streaming summary is still available."
fi
"$PYTHON" "$ROOT/scripts/make_final_report.py" --root "$ROOT" --run-dir "$OUT"

# Stable convenience pointer, changed only when all top-level commands complete.
ln -sfn "$RUN_ID" "$BASE/latest"

echo
echo "============================================================"
echo "BENCHMARK RUN FINISHED"
echo "============================================================"
echo "Run directory : $OUT"
echo "Main report   : $OUT/SYSTEMS_BENCHMARK_REPORT.md"
echo "Runtime table : $OUT/paper_ready_runtime_table.csv"
echo "Streaming table: $OUT/paper_ready_streaming_table.csv"
echo "Raw timing    : $OUT/runtime/latency_samples.csv"
echo "Stream records: $OUT/streaming/stream_log.csv"
echo "Sender jitter : $OUT/streaming/sender_timing.csv"
echo "Resources     : $OUT/streaming/resource_usage_samples.csv"
echo "Metrics JSON  : $OUT/final_benchmark_manifest.json"
