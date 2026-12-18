#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export NO_ALBUMENTATIONS_UPDATE=1 TF_CPP_MIN_LOG_LEVEL=2
export TETCI_DATA="${TETCI_DATA:-$ROOT/DATA}"
# Table VII: off-the-shelf MobileNetV2, luminance rule (tau selected on validation), fine-tuned aerial MobileNetV2.
cd "$ROOT/experiments/enhancer"
python -u classifier.py train
python -u classifier.py eval
python -u report.py                  # enhancer-run tables (needs the classifier outputs)
