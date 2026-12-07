#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${ROOT}/../venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="python"
MODEL="$ROOT/deployment/model/tcn_v1.onnx"
GOLDEN="$ROOT/deployment/golden"
STATS="$ROOT/deployment/stats"
SERVER="$ROOT/cpp/build_phase8/nrd_stream_server"
NEURAL_PORT="${PHASE8_NEURAL_PORT:-5005}"
PRED_PORT="${PHASE8_PRED_PORT:-5006}"
TRUTH_PORT="${PHASE8_TRUTH_PORT:-5007}"
VIZ_PORT="${PHASE8_VIZ_PORT:-5008}"
LENGTH="${PHASE8_LENGTH:-1500}"
SPEED="${PHASE8_SPEED:-1.0}"
RECORD="${PHASE8_RECORD:-1}"
FULLSCREEN="${PHASE8_FULLSCREEN:-1}"
mkdir -p results/phase8
rm -f results/phase8/stream_log.csv results/phase8/phase8_server_summary.json results/phase8/phase8_summary.json results/phase8/stream_source_order.npy results/phase8/stream_segment_starts.npy results/phase8/stream_chain_summary.json results/phase8/phase8_neural_stream_demo.mp4
for f in "$MODEL" "$GOLDEN/stream_windows_counts.npy" "$GOLDEN/stream_true_velocity.npy" "$GOLDEN/stream_reference_prediction.npy" "$STATS/neural_mu.bin" "$STATS/neural_sigma.bin" "$STATS/velocity_mu.bin" "$STATS/velocity_sigma.bin"; do [[ -f "$f" ]] || { echo "Missing deployment file: $f"; exit 1; }; done
[[ -x "$SERVER" ]] || bash scripts/build_phase8.sh
cleanup(){ for pid in "${VIZ_PID:-}" "${SERVER_PID:-}"; do [[ -n "${pid:-}" ]] && kill "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM
"$SERVER" "$MODEL" 21 "$NEURAL_PORT" "$PRED_PORT" "$STATS/neural_mu.bin" "$STATS/neural_sigma.bin" "$STATS/velocity_mu.bin" "$STATS/velocity_sigma.bin" > results/phase8/server.log 2>&1 & SERVER_PID=$!
sleep 1
VARGS=("$PYTHON" scripts/phase8_visualizer_v2.py --truth-port "$TRUTH_PORT" --pred-port "$PRED_PORT" --neural-port "$VIZ_PORT" --video results/phase8/phase8_neural_stream_demo.mp4)
[[ "$RECORD" == "1" ]] && VARGS+=(--record)
[[ "$FULLSCREEN" == "1" ]] && VARGS+=(--fullscreen)
"${VARGS[@]}" > results/phase8/visualizer.log 2>&1 & VIZ_PID=$!
sleep 1
"$PYTHON" scripts/stream_sender.py --golden-dir "$GOLDEN" --results-dir results/phase8 --neural-port "$NEURAL_PORT" --truth-port "$TRUTH_PORT" --viz-neural-port "$VIZ_PORT" --rate 50 --speed "$SPEED" --length "$LENGTH"
wait "$SERVER_PID" || true
wait "$VIZ_PID" || true
"$PYTHON" scripts/analyze_phase8.py --log results/phase8/stream_log.csv --order results/phase8/stream_source_order.npy --truth "$GOLDEN/stream_true_velocity.npy" --reference "$GOLDEN/stream_reference_prediction.npy"
echo; echo '========================================'; echo 'PHASE 8 FINAL ARTIFACTS'; echo '========================================'; ls -lh results/phase8/
