#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export NO_ALBUMENTATIONS_UPDATE=1 TF_CPP_MIN_LOG_LEVEL=2
export TETCI_DATA="${TETCI_DATA:-$ROOT/DATA}"
# Render the two night versions of the 450 RescueNet test images, only if they are not already present.
#   KinD-dark night : KinD (ratio 0.2) on the day image resized to 1024x1024 -> DATA/testorg/test/test-org-img-kind/kind_<id>.jpg
#                     (reproduces the paper's files to within 0.012/255 mean absolute difference)
#   twilight night  : data_tools/tradutional_day_to_night.py on the day image resized to 512x512 (INTER_AREA)
#                     -> DATA/testorg/test-night-imgtrad/trad_night_<id>.jpg
#                     (NOT bit-identical to the paper's files; see README, "Known differences")
cd "$ROOT/experiments/sweep"
python -u lists.py test
K="$TETCI_DATA/testorg/test/test-org-img-kind"; T="$TETCI_DATA/testorg/test-night-imgtrad"
if [ -z "$(ls -A "$K" 2>/dev/null)" ]; then
  python -u kind_stage.py --list cache/lists/test_day_for_night_kind.txt --out data/test/night_kind_gen --size 1024 --ratios 0.2
  mkdir -p "$K"; cp data/test/night_kind_gen/ratio0.2/kind_*.jpg "$K/"
fi
if [ -z "$(ls -A "$T" 2>/dev/null)" ]; then
  python -u make_night_synt.py --split test --name night_synt_regen
  mkdir -p "$T"; cp data/test/night_synt_regen/trad_night_*.jpg "$T/"
fi
python -u lists.py test
