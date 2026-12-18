#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export NO_ALBUMENTATIONS_UPDATE=1 TF_CPP_MIN_LOG_LEVEL=2
export TETCI_DATA="${TETCI_DATA:-$ROOT/DATA}"
# Table VIII: latency and size at 1024x1024, batch 1 (20 warm-up + 200 images).
# Run the GPU part on the GPU machine and the CPU parts on a CPU node with all physical cores available.
cd "$ROOT/experiments/pipeline_v2"
MODE="${1:-all}"
if [ "$MODE" = all ] || [ "$MODE" = gpu ]; then python -u final_cost.py --device cuda; fi
if [ "$MODE" = all ] || [ "$MODE" = cpu ]; then python -u final_cost_kind.py; python -u final_cost.py --device cpu; fi
