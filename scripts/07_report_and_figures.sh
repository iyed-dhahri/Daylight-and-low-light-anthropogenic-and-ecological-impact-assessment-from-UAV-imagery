#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export NO_ALBUMENTATIONS_UPDATE=1 TF_CPP_MIN_LOG_LEVEL=2
export TETCI_DATA="${TETCI_DATA:-$ROOT/DATA}"
# Single-source paired-bootstrap CIs, all LaTeX tables, deltas.csv, and the qualitative figures.
# Figures need the FloodNet / FAS images under $TETCI_EXTERNAL (see README) and the expert weights.
cd "$ROOT/experiments/pipeline_v2"
python -u final_report.py            # -> results/final/table_*.tex, deltas.csv, final_numbers.json, report_tables.md
python -u final_figs.py              # -> results/final/figs/
if [ "${1:-}" = "--candidates" ]; then python -u final_candidates.py; fi
