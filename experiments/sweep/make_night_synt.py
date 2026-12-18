#!/usr/bin/env python
"""night_synt (twilight) renderings with the author's generator,
data_tools/tradutional_day_to_night.py::process_day_to_night_trad (imported, unchanged).

The 512x512 test files (DATA/testorg/test-night-imgtrad) record no input size. The closest recipe
found (RESULTS.md, step 1): cv2.imread(day) -> cv2.resize 512x512 INTER_AREA -> process_day_to_night_trad
-> cv2.imwrite (JPEG q95, as batch_process does).

    python make_night_synt.py --split val                      # -> data/val/night_synt
    python make_night_synt.py --split test --name night_synt_regen   # diagnostic vs the original test files
"""
import argparse
import sys
from pathlib import Path

import cv2

import sweep_lib as sl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data_tools"))
from tradutional_day_to_night import process_day_to_night_trad  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--name", default="night_synt")
    a = ap.parse_args()
    out = sl.HERE / "data" / a.split / a.name
    out.mkdir(parents=True, exist_ok=True)
    ids = sl.split_ids(a.split)
    for sid in ids:
        day = cv2.imread(str(sl.image_path(a.split, "day", sid)))
        night = process_day_to_night_trad(cv2.resize(day, (512, 512), interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(out / f"trad_night_{sid}.jpg"), night)
    print(f"[night_synt] {len(ids)} images -> {out}")


if __name__ == "__main__":
    main()
