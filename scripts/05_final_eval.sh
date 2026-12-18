#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export NO_ALBUMENTATIONS_UPDATE=1 TF_CPP_MIN_LOG_LEVEL=2
export TETCI_DATA="${TETCI_DATA:-$ROOT/DATA}"
# Tables IV-VI and IX: end-to-end evaluation (luminance gate + enhancer), per-image confusion matrices of every
# operator (none / KinD / Zero-DCE / Ours) on every test image, ecological-gate counts.
cd "$ROOT/experiments/pipeline_v2"
python -u evaluate_v2.py
python -u tables_v2.py
python -u final_eval.py
