#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export NO_ALBUMENTATIONS_UPDATE=1 TF_CPP_MIN_LOG_LEVEL=2
export TETCI_DATA="${TETCI_DATA:-$ROOT/DATA}"
# Task-trained enhancer: darkening generator, resize control, 4-run grid, validation selection, sanity checks,
# single test evaluation. Each train.py run took 22-38 min on one NVIDIA H200 (batch 32, peak ~96 GiB).
cd "$ROOT/experiments/enhancer"
python -u prep_cache.py              # RescueNet train + 150 val ids resized to 1024 (evaluate.py resize)
python -u darken.py val              # fixed generic-dark validation set (seed 0)
python -u darken.py examples
python -u step0_resize.py            # resize-only control (713^2 round trip)
python -u enhancer.py latency
for kd in 0 1; do for tv in 0 10; do
  python -u train.py --name kd${kd}_tv${tv} --lkd $kd --ltv $tv --bs 32
done; done
python -u select_sanity.py           # selection on validation only + sanity checks
python -u eval_test.py               # single test evaluation of the selected enhancer
