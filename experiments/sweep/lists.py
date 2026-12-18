#!/usr/bin/env python
"""Write cache/lists/<split>_<set>.txt (one image path per line) for kind_stage.py.
'day_for_night_kind' lists the day images that kind_stage.py darkens into night_kind."""
import sys

import sweep_lib as sl


def main():
    split = sys.argv[1]
    d = sl.CACHE / "lists"
    d.mkdir(parents=True, exist_ok=True)
    ids = sl.split_ids(split)
    for subset in sl.SETS[split]:
        (d / f"{split}_{subset}.txt").write_text("\n".join(str(sl.image_path(split, subset, i)) for i in ids) + "\n")
    (d / f"{split}_day_for_night_kind.txt").write_text(
        "\n".join(str(sl.image_path(split, "day", i)) for i in ids) + "\n")
    print(f"[lists] {split}: {len(ids)} ids -> {d}")


if __name__ == "__main__":
    main()
