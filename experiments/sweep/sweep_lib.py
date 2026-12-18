"""Shared definitions for the low-light conditioning sweep (inference only).

Segmentation protocol = journal/evaluate.py, reused unchanged:
  Block B = pipeline_lib.BlockB (AnthropEco-Net SegFormer mit_b2, best_segformer.pth,
  strict load), input resized to 1024 + ImageNet norm, no TTA; GT resized to 1024
  (nearest), RAW_TO_DAMAGE / RAW_TO_MACRO LUTs, IoUMeter confusion matrices,
  mIoU = metrics_from_cm(confusion matrix summed over the image set).
  A KinD output (713x713) is resized back to the input size exactly as
  pipeline_lib.block_b_input does.
"""
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JOURNAL = HERE.parents[1]
sys.path.insert(0, str(JOURNAL))
import pipeline_lib as pl  # noqa: E402  (puts AnthopecoNet/ on sys.path)

DATA = Path(os.environ.get("TETCI_DATA", JOURNAL / "DATA"))   # data root (README: expected layout)
CACHE = HERE / "cache"
RESULTS = HERE / "results"
LOGS = HERE / "logs"

# Sets of the earlier evaluation (journal/evaluate.py SUBSETS) + validation counterparts.
# Val night sets are generated with the recipes that reproduce the test files (RESULTS.md, step 1):
# night_synt by make_night_synt.py, night_kind by kind_stage.py (--size 1024 --ratios 0.2).
SETS = {
    "test": {
        "day": (DATA / "test" / "images", "{}.jpg"),
        "night_synt": (DATA / "testorg" / "test-night-imgtrad", "trad_night_{}.jpg"),
        "night_kind": (DATA / "testorg" / "test" / "test-org-img-kind", "kind_{}.jpg"),
        # diagnostic only (make_synt_proxy.py): does the DATA_ALL twilight set, at 512, match night_synt?
        "night_synt_proxy512": (HERE / "data" / "test" / "night_synt_proxy512", "trad_night_{}.jpg"),
        # diagnostic only (make_night_synt.py): author's generator re-run on the test day images
        "night_synt_regen": (HERE / "data" / "test" / "night_synt_regen", "trad_night_{}.jpg"),
    },
    "val": {
        "day": (DATA / "val" / "images", "{}.jpg"),
        "night_synt": (HERE / "data" / "val" / "night_synt", "trad_night_{}.jpg"),
        "night_kind": (HERE / "data" / "val" / "night_kind_gen" / "ratio0.2", "kind_{}.jpg"),
    },
}
GT_DIRS = {"test": DATA / "test" / "labels", "val": DATA / "val" / "labels"}
NIGHT_SETS = ("night_synt", "night_kind")

VAL_N, VAL_SEED = 150, 0
RATIOS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
ALPHAS = (0.25, 0.5, 0.75)
BLEND_RATIO = 3.0


def all_ids(split):
    return sorted(p.stem[:-len("_lab")] for p in GT_DIRS[split].glob("*_lab.png"))


def split_ids(split):
    """Test: all 450 ids. Val: fixed subset of 150 ids (random.Random(0).sample, then sorted)."""
    ids = all_ids(split)
    if split == "val":
        ids = sorted(random.Random(VAL_SEED).sample(ids, VAL_N))
    return ids


def image_path(split, subset, sid):
    folder, pat = SETS[split][subset]
    return folder / pat.format(sid)


def kind_dir(split, subset, ratio):
    return CACHE / split / subset / f"ratio{ratio:g}"


def variants():
    """(name, dict(kind, ratio, alpha, renorm)) for every conditioning variant of the sweep."""
    v = [("none", dict(kind="none", ratio=None, alpha=None, renorm=False))]
    v += [(f"kind_r{r:g}", dict(kind="kind", ratio=r, alpha=None, renorm=False)) for r in RATIOS]
    v += [(f"kindrn_r{r:g}", dict(kind="kind", ratio=r, alpha=None, renorm=True)) for r in RATIOS]
    v += [(f"blend_a{a:g}", dict(kind="blend", ratio=BLEND_RATIO, alpha=a, renorm=False)) for a in ALPHAS]
    return v


VARIANTS = dict(variants())


def luma(rgb):
    """Mean BT.601 luma of a uint8/float RGB image, 0..255."""
    rgb = rgb.astype(np.float64)
    return float((0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).mean())


def condition(rgb, spec, kind_imgs, target_luma=None):
    """Block B input for one conditioning variant.

    rgb        : night image as loaded (uint8, native size)
    kind_imgs  : {ratio: KinD output already resized to rgb's size (uint8)}
    """
    if spec["kind"] == "none":
        return rgb
    k = kind_imgs[spec["ratio"]]
    if spec["kind"] == "kind":
        if not spec["renorm"]:
            return k
        f = target_luma / max(luma(k), 1e-6)            # one factor for R, G and B
        return np.clip(np.rint(k.astype(np.float64) * f), 0, 255).astype(np.uint8)
    a = spec["alpha"]                                    # blend
    return np.clip(np.rint((1 - a) * rgb.astype(np.float64) + a * k.astype(np.float64)), 0, 255).astype(np.uint8)


def miou(cm):
    """mIoU per journal/evaluate.py (anthropeco_eval.metrics_from_cm, mean over classes)."""
    cm = np.asarray(cm, np.float64)
    inter = np.diag(cm)
    union = cm.sum(1) + cm.sum(0) - inter
    return float((inter / np.maximum(union, 1e-9)).mean())


def load_cms(split, subset):
    """Per-image results written by sweep_eval.py: {variant: {'A': (N,6,6), 'B': (N,2,2), 'luma': (N,)}}, ids."""
    z = np.load(RESULTS / f"cms_{split}_{subset}.npz", allow_pickle=False)
    ids = list(z["ids"])
    out = {}
    for key in z.files:
        if key == "ids":
            continue
        var, field = key.rsplit("__", 1)
        out.setdefault(var, {})[field] = z[key]
    return out, ids
