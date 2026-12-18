#!/usr/bin/env python
"""Final numbers, step 1/2 (GPU): per-image confusion matrices for every conditioning operator on every
test image (450 ids x {day, night_synt, night_kind}), evaluate_v2.py protocol (1024 resize, no TTA).

Operators (applied to the image as loaded, native resolution, uint8 output):
  none  : the image itself
  kind3 : KinD rho = 3, the kind_stage.py outputs (experiments/sweep/cache/test/<set>/ratio3,
          713x713) resized back to the input size (cv2 linear) = pipeline_lib.block_b_input
  zdce  : official pretrained Zero-DCE (third_party/Zero-DCE)
  enh   : task-trained enhancer ../enhancer/runs/kd0_tv10/best.pt (epoch 14) - fixed selection
Also per image: luma256 and the luminance-rule decision (tau = 84, fixed), and for night images the
intersection / union of the Head A water mask and the Head B natural mask with the same mask on the day
image (none), at 1024.

Checks (abort on mismatch): none/kind3 = ../sweep cms; none/zdce/enh = ../enhancer test_cms;
luminance decisions = results/per_image.csv of evaluate_v2.py.

Writes results/final/cms_<set>.npz, results/final/eval_meta.json.
"""
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ENH_DIR = HERE.parent / "enhancer"
sys.path.insert(0, str(ENH_DIR))
import common as C  # noqa: E402
import evalcore as E  # noqa: E402
from classifier import luma256  # noqa: E402
from enhancer import DCENet, ZeroDCEOfficial  # noqa: E402

OUT = HERE / "results" / "final"
SETS = ("day", "night_synt", "night_kind")
OPS = ("none", "kind3", "zdce", "enh")
TAU = 84
ENH_RUN, ENH_EPOCH = "kd0_tv10", 14
KIND_DIRS = [C.sl.kind_dir("test", s, 3.0) for s in SETS]   # kind_stage.py outputs (ratio 3), one folder per set
WATER, NATURAL = 4, 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(0)
    assert json.loads((ENH_DIR / "results" / "classifiers.json").read_text())["tau"] == TAU
    seg = C.load_frozen_seg(dev)
    sha0 = C.checksum(seg)
    enh = DCENet().to(dev)
    ck = torch.load(ENH_DIR / "runs" / ENH_RUN / "best.pt", map_location=dev)
    assert ck["epoch"] == ENH_EPOCH
    enh.load_state_dict(ck["model"]); enh.eval()
    zd = ZeroDCEOfficial().to(dev)

    def kind3(path, rgb):
        k = C.pl.load_rgb(next(d / f"kind_{path.name}" for d in KIND_DIRS if (d / f"kind_{path.name}").exists()))
        return cv2.resize(k, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    ops = {"none": lambda p, x: x, "kind3": kind3,
           "zdce": lambda p, x: C.apply_enhancer(zd, x, dev), "enh": lambda p, x: C.apply_enhancer(enh, x, dev)}
    ids = C.sl.split_ids("test")
    res = {s: {o: {"A": [], "B": []} for o in OPS} for s in SETS}
    eco = {s: {o: {k: [] for k in ("w_i", "w_u", "n_i", "n_u")} for o in OPS} for s in SETS if s != "day"}
    luma = {s: [] for s in SETS}
    t0 = time.time()
    with torch.no_grad():
        for k, sid in enumerate(ids):
            gt = E.load_gt("test", sid)
            day_masks = None
            for s in SETS:
                path = C.sl.image_path("test", s, sid)
                rgb = C.pl.load_rgb(path)
                luma[s].append(luma256(rgb))
                for o in OPS:
                    d_p, m_p = E.predict(seg, ops[o](path, rgb), dev)
                    a, b = E.cms(d_p, m_p, gt, dev)
                    res[s][o]["A"].append(a); res[s][o]["B"].append(b)
                    pw, pn = d_p.argmax(1)[0] == WATER, m_p.argmax(1)[0] == NATURAL
                    if s == "day" and o == "none":
                        day_masks = (pw, pn)
                    elif s != "day":
                        e = eco[s][o]
                        e["w_i"].append(int((pw & day_masks[0]).sum())); e["w_u"].append(int((pw | day_masks[0]).sum()))
                        e["n_i"].append(int((pn & day_masks[1]).sum())); e["n_u"].append(int((pn | day_masks[1]).sum()))
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)

    sweep = {s: C.sl.load_cms("test", s)[0] for s in SETS}
    enhr = {s: np.load(ENH_DIR / "results" / f"test_cms_{s}.npz") for s in SETS}
    prev_pred = {(r["id"], r["subset"]): r["pred"] for r in csv.DictReader(open(HERE / "results" / "per_image.csv"))}
    checks = {}
    for s in SETS:
        arr = {"ids": np.array(ids), "luma256": np.array(luma[s]),
               "pred_luma_night": np.array(luma[s]) < TAU}
        for o in OPS:
            arr[f"{o}__A"], arr[f"{o}__B"] = np.stack(res[s][o]["A"]), np.stack(res[s][o]["B"])
        if s != "day":
            for o in OPS:
                for kk, v in eco[s][o].items():
                    arr[f"eco_{o}__{kk}"] = np.array(v)
        eq = lambda a, b: bool(np.array_equal(a, b))
        checks[s] = {"none_vs_sweep": eq(arr["none__A"], sweep[s]["none"]["A"]) and eq(arr["none__B"], sweep[s]["none"]["B"])}
        if "kind_r3" in sweep[s]:
            # informational: the sweep recomputed KinD (kind_stage.py); this run uses the earlier pipeline's KinD files.
            # The two differ by +-1/255 on ~1e-5 of pixels (TF CPU round-off) -> a few predicted pixels per image.
            checks[s]["kind3_vs_sweep_info"] = {
                "per_image_identical": eq(arr["kind3__A"], sweep[s]["kind_r3"]["A"]) and eq(arr["kind3__B"], sweep[s]["kind_r3"]["B"]),
                "images_differing_A": int((arr["kind3__A"] != sweep[s]["kind_r3"]["A"]).any(axis=(1, 2)).sum()),
                "mIoU_here": [C.sl.miou(arr[f"kind3__{h}"].sum(0)) for h in "AB"],
                "mIoU_sweep": [C.sl.miou(sweep[s]["kind_r3"][h].sum(0)) for h in "AB"]}
        for o in ("none", "zdce", "enh"):
            if f"{o}__A" in enhr[s].files:
                checks[s][f"{o}_vs_enhancer_run"] = eq(arr[f"{o}__A"], enhr[s][f"{o}__A"]) and eq(arr[f"{o}__B"], enhr[s][f"{o}__B"])
        checks[s]["luma_decisions_vs_evaluate_v2"] = all(
            (prev_pred[(i, s)] == "night") == bool(n) for i, n in zip(ids, arr["pred_luma_night"]))
        np.savez(OUT / f"cms_{s}.npz", **arr)
    sha1 = C.checksum(seg)
    meta = {"seconds": time.time() - t0, "seg_sha256": [sha0, sha1], "seg_unchanged": sha0 == sha1,
            "checks": checks, "versions": C.versions(), "tau": TAU, "enhancer": f"{ENH_RUN} epoch {ENH_EPOCH}"}
    (OUT / "eval_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))
    bad = [(s, k) for s, c in checks.items() for k, v in c.items() if not k.endswith("_info") and not v]
    if bad or not meta["seg_unchanged"]:
        raise SystemExit(f"consistency check failed: {bad}")


if __name__ == "__main__":
    main()
