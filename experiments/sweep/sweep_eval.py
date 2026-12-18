#!/usr/bin/env python
"""Block B (AnthropEco-Net) on every (image, conditioning variant): per-image
confusion matrices for Head A and Head B + mean luma of the image Block B saw.

Writes results/cms_<split>_<set>.npz (keys '<variant>__A', '__B', '__luma', 'ids');
variants already in the file are kept, so variants can be added later.
KinD outputs must already be in cache/<split>/<set>/ratio<r>/ (kind_stage.py).

    python sweep_eval.py --split val --sets day                         # first: target luma
    python sweep_eval.py --split val --sets night_synt night_kind --variants all
    python sweep_eval.py --split test --sets night_synt night_kind --variants none kind_r3 kindrn_r1.5
"""
import argparse
import json
import time

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image

import sweep_lib as sl
from sweep_lib import pl
from anthropeco_train import build_lut, _resize, IoUMeter, RAW_TO_DAMAGE, RAW_TO_MACRO, N_DAMAGE, N_MACRO
from anthropeco_eval import predict_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["none"], help="variant names, or 'all'")
    args = ap.parse_args()
    names = list(sl.VARIANTS) if args.variants == ["all"] else args.variants
    for n in names:
        if n not in sl.VARIANTS:
            raise SystemExit(f"unknown variant {n}; known: {list(sl.VARIANTS)}")
    sl.RESULTS.mkdir(parents=True, exist_ok=True)
    device = pl.get_device()
    ids = sl.split_ids(args.split)
    if args.split == "val":
        (sl.RESULTS / "val_ids.txt").write_text("\n".join(ids) + "\n")

    target = None
    if any(sl.VARIANTS[n]["renorm"] for n in names):
        target = json.loads((sl.RESULTS / "day_val_luma.json").read_text())["mean_luma"]
        print(f"[renorm] target mean luma (day, val) = {target:.3f}")

    bb = pl.BlockB(device, experts=False)
    gt_resize = A.Compose([_resize(pl.EVAL_SIZE)])
    dmg_lut, mac_lut = build_lut(RAW_TO_DAMAGE).to(device), build_lut(RAW_TO_MACRO).to(device)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    timing = {}

    for subset in args.sets:
        vnames = ["none"] if subset == "day" else names
        ratios = sorted({sl.VARIANTS[n]["ratio"] for n in vnames if sl.VARIANTS[n]["ratio"] is not None})
        res = {n: {"A": [], "B": [], "luma": []} for n in vnames}
        t0 = time.time()
        with torch.no_grad():
            for k, sid in enumerate(ids):
                raw = np.array(Image.open(sl.GT_DIRS[args.split] / f"{sid}_lab.png"))
                if raw.ndim == 3:
                    raw = raw[..., 0]
                raw = gt_resize(image=np.zeros(raw.shape, np.uint8), mask=raw)["mask"]
                raw_t = torch.from_numpy(raw).long().clamp_(0, 255).to(device)
                gt_d, gt_m = dmg_lut[raw_t][None], mac_lut[raw_t][None]

                path = sl.image_path(args.split, subset, sid)
                rgb = pl.load_rgb(path)
                h, w = rgb.shape[:2]
                kind_imgs = {r: cv2.resize(pl.load_rgb(sl.kind_dir(args.split, subset, r) / f"kind_{path.name}"),
                                           (w, h), interpolation=cv2.INTER_LINEAR)   # = pl.block_b_input
                             for r in ratios}
                for n in vnames:
                    x = sl.condition(rgb, sl.VARIANTS[n], kind_imgs, target)
                    d_p, m_p = predict_probs(bb.seg, bb.seg_input(x))
                    md, mm = IoUMeter(N_DAMAGE), IoUMeter(N_MACRO)
                    md.update(d_p, gt_d); mm.update(m_p, gt_m)
                    res[n]["A"].append(md.cm.numpy()); res[n]["B"].append(mm.cm.numpy())
                    res[n]["luma"].append(sl.luma(x))
                if (k + 1) % 25 == 0:
                    print(f"  {args.split}/{subset}: {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
        timing[subset] = {"seconds": time.time() - t0, "n_images": len(ids), "n_variants": len(vnames)}

        out = sl.RESULTS / f"cms_{args.split}_{subset}.npz"
        arrays = {}
        if out.exists():
            old = np.load(out)
            if list(old["ids"]) != ids:
                raise SystemExit(f"{out} has different ids; delete it to recompute")
            arrays = {k: old[k] for k in old.files}
        arrays["ids"] = np.array(ids)
        for n, r in res.items():
            for f, v in r.items():
                arrays[f"{n}__{f}"] = np.stack(v) if f != "luma" else np.array(v)
        np.savez(out, **arrays)
        for n in vnames:
            a = sl.miou(np.sum(res[n]["A"], 0)); b = sl.miou(np.sum(res[n]["B"], 0))
            print(f"[{args.split}/{subset}] {n:14s} Head A {a:.4f}  Head B {b:.4f}  luma {np.mean(res[n]['luma']):6.2f}")
        if args.split == "val" and subset == "day":
            (sl.RESULTS / "day_val_luma.json").write_text(json.dumps(
                {"mean_luma": float(np.mean(res["none"]["luma"])), "n_images": len(ids),
                 "definition": "mean over the val subset of each image's mean BT.601 luma (0..255), native size"},
                indent=2))

    log = sl.LOGS / "timing.jsonl"
    sl.LOGS.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps({"split": args.split, "sets": args.sets, "variants": names, "gpu": gpu,
                            "timing": timing, "date": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


if __name__ == "__main__":
    main()
