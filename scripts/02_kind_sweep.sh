#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export NO_ALBUMENTATIONS_UPDATE=1 TF_CPP_MIN_LOG_LEVEL=2
export TETCI_DATA="${TETCI_DATA:-$ROOT/DATA}"
# Table III: KinD conditioning sweep (validation selection, single test evaluation) + reproduction check.
cd "$ROOT/experiments/sweep"
python -u lists.py test
for s in night_synt night_kind day; do      # KinD ratio 3 on every test image (day: for the old-pipeline row)
  python -u kind_stage.py --list cache/lists/test_$s.txt --out cache/test/$s --ratios 3
done
python -u sweep_eval.py --split test --sets day night_synt night_kind --variants none kind_r3
python -u reproduce.py
python -u lists.py val
python -u make_night_synt.py --split val
python -u kind_stage.py --list cache/lists/val_day_for_night_kind.txt --out data/val/night_kind_gen --size 1024 --ratios 0.2
for s in night_synt night_kind; do
  python -u kind_stage.py --list cache/lists/val_$s.txt --out cache/val/$s --ratios 1 1.25 1.5 1.75 2 2.5 3
done
python -u sweep_eval.py --split val --sets day
python -u sweep_eval.py --split val --sets night_synt night_kind --variants all
python -u select_variant.py          # -> results/sweep_validation.csv, selection.json, sweep.pdf
python -u test_report.py             # -> results/table_rows.tex, test_results.json (paired bootstrap)
python -u report.py                  # -> results/report_tables.md
