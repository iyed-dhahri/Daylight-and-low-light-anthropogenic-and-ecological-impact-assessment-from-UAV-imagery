#!/usr/bin/env python
"""End-to-end evaluation of the revised pipeline on the RescueNet test split (450 ids x 3 sets).

Same protocol, sets, routings and outputs as journal/evaluate.py; only two components change:
  classifier : luminance rule (mean BT.601 luma of a 256-px-long-side downsample < tau, tau = 84 selected on
               validation in ../enhancer/classifier.py)  [was: off-the-shelf MobileNetV2]
  Block A    : task-trained DCE-Net enhancer (../enhancer/runs/kd0_tv10/best.pt, selected on validation),
               native resolution, uint8 output  [was: KinD ratio 3]
  Block B    : AnthropEco-Net, unchanged (frozen; SHA-256 checked before/after).

Routings: never | gated (classifier) | oracle (true label) | always.
Groups: day, night_synt, night_kind, night_all, all. Metrics from summed per-image confusion matrices
(anthropeco_eval.metrics_from_cm): mIoU, mDice, pixel accuracy, per-class IoU.

Outputs in --out: results.json, per_image.csv, metrics_table.csv + plots (plot_results_v2.py),
overlays/<set>_<id>.png (gated route, first --n-overlays ids), consistency.json.

    python evaluate_v2.py --out results
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ENH_DIR = HERE.parent / "enhancer"
sys.path.insert(0, str(ENH_DIR))
import common as C  # noqa: E402  (journal/, AnthopecoNet/, sweep/ on sys.path)
import evalcore as E  # noqa: E402
from classifier import luma256  # noqa: E402
from enhancer import DCENet  # noqa: E402
from anthropeco_eval import metrics_from_cm  # noqa: E402
from anthropeco_train import DAMAGE_NAMES, MACRO_NAMES  # noqa: E402
from plot_results_v2 import plot_all  # noqa: E402

SETS = ("day", "night_synt", "night_kind")
TRUE = {"day": "day", "night_synt": "night", "night_kind": "night"}
SETTINGS = ("never", "gated", "oracle", "always")
GROUPS = {"day": ["day"], "night_synt": ["night_synt"], "night_kind": ["night_kind"],
          "night_all": ["night_synt", "night_kind"], "all": list(SETS)}
ENH_RUN = "kd0_tv10"


def classifier_metrics(items):          # = journal/evaluate.py
    n_day = sum(it["true"] == "day" for it in items)
    n_night = len(items) - n_day
    tp_day = sum(it["true"] == it["pred"] == "day" for it in items)
    tp_night = sum(it["true"] == it["pred"] == "night" for it in items)
    return {"n_day": n_day, "n_night": n_night,
            "accuracy": (tp_day + tp_night) / max(len(items), 1),
            "day_recall": tp_day / max(n_day, 1), "night_recall": tp_night / max(n_night, 1),
            "false_day": n_night - tp_night,
            "false_day_rate": (n_night - tp_night) / max(n_night, 1)}


def route(setting, it):                 # = journal/evaluate.py route_night
    return {"never": False, "always": True, "oracle": it["true"] == "night", "gated": it["pred"] == "night"}[setting]


def seg_metrics(items, setting):
    cm_d = sum(it["cm"]["cond" if route(setting, it) else "orig"][0] for it in items)
    cm_m = sum(it["cm"]["cond" if route(setting, it) else "orig"][1] for it in items)
    out = {}
    for head, cm, names in (("A", cm_d, DAMAGE_NAMES), ("B", cm_m, MACRO_NAMES)):
        iou, dice, acc = metrics_from_cm(torch.from_numpy(cm))
        out[f"head{head}_mIoU"] = iou.mean().item()
        out[f"head{head}_mDice"] = dice.mean().item()
        out[f"head{head}_pixel_acc"] = acc
        out[f"head{head}_per_class_IoU"] = dict(zip(names, iou.tolist()))
    out["n_block_a"] = sum(route(setting, it) for it in items)
    return out


def save_overlay(path, it, rgb_in, enhanced, d_p, m_p, gt_d):
    import cv2
    size = gt_d.shape[-1]
    fit = lambda im: cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR)
    disp = fit(rgb_in)
    panels = [(f"input ({it['subset']}, classifier: {it['pred']})", fit(C.pl.load_rgb(it["path"])), None)]
    if enhanced:
        panels.append(("Block A: task-trained enhancer", disp, None))
    panels += C.pl.overlay_panels(disp, gt_damage=gt_d, damage=d_p.argmax(1)[0].cpu().numpy(),
                                  macro=m_p.argmax(1)[0].cpu().numpy())
    r = "night -> Block A -> Block B" if enhanced else "day -> Block B"
    C.pl.save_panels(path, panels, f"{it['id']} [{it['subset']}, true {it['true']}]: gated route = {r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--n-overlays", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); (out / "overlays").mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(0)

    tau = json.loads((ENH_DIR / "results" / "classifiers.json").read_text())["tau"]
    seg = C.load_frozen_seg(dev)
    sha0 = C.checksum(seg)
    enh = DCENet().to(dev)
    ck = torch.load(ENH_DIR / "runs" / ENH_RUN / "best.pt", map_location=dev)
    enh.load_state_dict(ck["model"]); enh.eval()

    ids = C.sl.split_ids("test")
    if args.limit:
        ids = ids[:args.limit]
    items = []
    t0 = time.time()
    with torch.no_grad():
        for k, sid in enumerate(ids):
            gt = E.load_gt("test", sid)
            for s in SETS:
                path = C.sl.image_path("test", s, sid)
                rgb = C.pl.load_rgb(path)
                it = {"id": sid, "subset": s, "path": path, "true": TRUE[s], "luma256": luma256(rgb)}
                it["pred"] = "night" if it["luma256"] < tau else "day"
                it["cm"] = {}
                for v in ("orig", "cond"):
                    x = rgb if v == "orig" else C.apply_enhancer(enh, rgb, dev)
                    d_p, m_p = E.predict(seg, x, dev)
                    it["cm"][v] = E.cms(d_p, m_p, gt, dev)
                    if k < args.n_overlays and route("gated", it) == (v == "cond"):
                        save_overlay(out / "overlays" / f"{s}_{sid}.png", it, x, v == "cond", d_p, m_p, gt[0])
                items.append(it)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(ids)} ids ({time.time() - t0:.0f}s)", flush=True)

    clf_res = {g: classifier_metrics([it for it in items if it["subset"] in subs]) for g, subs in GROUPS.items()}
    seg_res = {g: {s: seg_metrics([it for it in items if it["subset"] in subs], s) for s in SETTINGS}
               for g, subs in GROUPS.items()}

    # consistency with the enhancer experiment's one-shot test evaluation (same operator, same protocol)
    cons = {}
    if not args.limit:
        for s in SETS:
            ref = np.load(ENH_DIR / "results" / f"test_cms_{s}.npz")
            mine = [it for it in items if it["subset"] == s]
            cons[s] = {f"{v}_{head}": bool(np.array_equal(np.stack([it["cm"][v][h] for it in mine]),
                                                          ref[f"{r}__{head}"]))
                       for v, r in (("orig", "none"), ("cond", "enh")) for h, head in ((0, "A"), (1, "B"))}
    sha1 = C.checksum(seg)

    print("\n================ DAY/NIGHT CLASSIFIER (luminance rule, tau = %d) ================" % tau)
    for g, r in clf_res.items():
        print(f"{g:11s} acc {r['accuracy']:.4f} | day-recall {r['day_recall']:.4f} (n={r['n_day']}) | "
              f"night-recall {r['night_recall']:.4f} (n={r['n_night']}) | FALSE-DAY {r['false_day']}/{r['n_night']} "
              f"= {r['false_day_rate']:.4f}")
    print("\n================ SEGMENTATION mIoU (Head A damage / Head B macro) ================")
    print(f"{'set':11s} " + " ".join(f"{s:>17s}" for s in SETTINGS))
    for g in GROUPS:
        print(f"{g:11s} " + " ".join(f"{seg_res[g][s]['headA_mIoU']:.4f} / {seg_res[g][s]['headB_mIoU']:.4f}"
                                     for s in SETTINGS))

    result = {"block_a": f"task-trained enhancer ({ENH_RUN}, epoch {ck['epoch']})",
              "classifier_name": f"luminance rule (tau = {tau})", "tau": tau, "eval_size": C.EVAL_SIZE,
              "n_ids": len(ids), "seg_ckpt": str(C.pl.SEG_CKPT), "seg_sha256": [sha0, sha1],
              "seg_unchanged": sha0 == sha1, "classifier": clf_res, "segmentation": seg_res,
              "seconds": time.time() - t0, "versions": C.versions()}
    (out / "results.json").write_text(json.dumps(result, indent=2))
    (out / "consistency.json").write_text(json.dumps(cons, indent=2))
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "subset", "true", "pred", "luma256"])
        for it in items:
            w.writerow([it["id"], it["subset"], it["true"], it["pred"], f"{it['luma256']:.3f}"])
    plot_all(result, out / "plots")
    print(f"[consistency with ../enhancer test evaluation] {cons}")
    print(f"[AnthropEco-Net unchanged] {sha0 == sha1}")
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
