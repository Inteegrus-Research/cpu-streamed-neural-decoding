#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
cmake -S cpp/phase8 -B cpp/build_phase8 -G Ninja
cmake --build cpp/build_phase8 -j2
echo
echo "✓ Phase 8 server built: cpp/build_phase8/nrd_stream_server"
