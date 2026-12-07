#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_HOME="$(cd "$ROOT/.." && pwd)"
PHASE2_SRC="$PROJECT_HOME/phase-2-datapipeline-outputs/neural_decoder/artifacts"
PHASE34_SRC="$PROJECT_HOME/phase-3-4-models-outpus/phase3_4_benchmark_final"
PHASE5_SRC="$PROJECT_HOME/phase5_research_experiments_bundle"

mkdir -p "$ROOT/research_data" "$ROOT/results/phase5" "$ROOT/results/system_benchmarks"

link_readonly_ref() {
  local source="$1" link="$2"
  if [[ ! -e "$source" ]]; then
    echo "WARNING: not found, skipping reference: $source" >&2
    return 0
  fi
  if [[ -e "$link" && ! -L "$link" ]]; then
    echo "WARNING: keeping existing non-symlink path untouched: $link" >&2
    echo "         source reference not installed; inspect manually." >&2
    return 0
  fi
  ln -sfn "$source" "$link"
  echo "Reference: $link -> $source"
}

# Keep the original Phase-2/Phase-3/4 directories untouched. These symlinks make
# provenance discoverable without duplicating large arrays or checkpoints.
link_readonly_ref "$PHASE2_SRC" "$ROOT/research_data/phase2_artifacts"
link_readonly_ref "$PHASE34_SRC" "$ROOT/research_data/phase3_4_benchmark"

# Copy (do not remove) Phase-5 output into the repository's results tree.
if [[ -d "$PHASE5_SRC" ]]; then
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --exclude='.git/' --exclude='__pycache__/' \
      "$PHASE5_SRC/" "$ROOT/results/phase5/"
  else
    # Exclude nested Git metadata without relying on rsync.
    tar --exclude='./.git' --exclude='./__pycache__' -cf - -C "$PHASE5_SRC" . \
      | tar -xf - -C "$ROOT/results/phase5/"
  fi
  printf 'Original Phase-5 source: %s\nCopied into repo: %s\n' \
    "$PHASE5_SRC" "$ROOT/results/phase5" \
    > "$ROOT/results/phase5/LOCAL_COPY_PROVENANCE.txt"
  echo "Copied Phase-5 bundle to: $ROOT/results/phase5"
else
  echo "WARNING: Phase-5 source bundle not found at: $PHASE5_SRC" >&2
  echo "If its name/path differs, set PHASE5_SRC and rerun this script." >&2
fi

# Required deployment inputs for the runtime benchmarks.
for f in \
  "$ROOT/deployment/model/tcn_v1.onnx" \
  "$ROOT/deployment/model/tcn_v1.pt" \
  "$ROOT/deployment/golden/stream_windows_counts.npy" \
  "$ROOT/deployment/golden/stream_true_velocity.npy" \
  "$ROOT/deployment/golden/stream_reference_prediction.npy" \
  "$ROOT/deployment/stats/neural_mu.bin" \
  "$ROOT/deployment/stats/neural_sigma.bin" \
  "$ROOT/deployment/stats/velocity_mu.bin" \
  "$ROOT/deployment/stats/velocity_sigma.bin"; do
  [[ -f "$f" ]] || { echo "MISSING REQUIRED DEPLOYMENT FILE: $f" >&2; exit 2; }
done

# Verify expected research outputs; do not modify them.
if [[ -d "$ROOT/results/phase5/tables" ]]; then
  echo "Phase-5 table count: $(find "$ROOT/results/phase5/tables" -maxdepth 1 -type f | wc -l)"
  [[ -f "$ROOT/results/phase5/tables/ablation_metrics.csv" ]] || \
    echo "WARNING: ablation_metrics.csv not found under results/phase5/tables" >&2
fi

echo
echo "Artifact preparation complete. No original dataset/model artifact was deleted."
echo "Repository: $ROOT"
echo "Phase 2 reference: $ROOT/research_data/phase2_artifacts"
echo "Phase 3-4 reference: $ROOT/research_data/phase3_4_benchmark"
echo "Phase 5 results: $ROOT/results/phase5"
