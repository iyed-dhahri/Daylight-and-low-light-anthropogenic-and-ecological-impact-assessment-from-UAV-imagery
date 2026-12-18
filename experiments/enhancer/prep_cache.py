#!/usr/bin/env python
"""Resize RescueNet train (all 3595) and the 150 val ids to 1024x1024 once, exactly as
evaluate.py / build_eval_tf does (albumentations Resize: cv2 linear for the image,
nearest for the raw label ids). cache/img1024/<split>/<id>.png, cache/lbl1024/<split>/<id>.png."""
from multiprocessing import Pool

import albumentations as A
import numpy as np
from PIL import Image

import common as C

TF = A.Compose([C._resize(C.EVAL_SIZE)])


def work(job):
    split, sid = job
    oi, ol = C.CACHE / "img1024" / split / f"{sid}.png", C.CACHE / "lbl1024" / split / f"{sid}.png"
    if oi.exists() and ol.exists():
        return
    rgb = C.pl.load_rgb(C.sl.DATA / split / "images" / f"{sid}.jpg")
    raw = np.array(Image.open(C.sl.DATA / split / "labels" / f"{sid}_lab.png"))
    if raw.ndim == 3:
        raw = raw[..., 0]
    s = TF(image=rgb, mask=raw)
    Image.fromarray(s["image"]).save(oi)
    Image.fromarray(s["mask"].astype(np.uint8)).save(ol)


def main():
    train = sorted(p.stem[:-4] for p in (C.sl.DATA / "train" / "labels").glob("*_lab.png"))
    jobs = [("train", s) for s in train] + [("val", s) for s in C.VAL_IDS]
    for split in ("train", "val"):
        for d in ("img1024", "lbl1024"):
            (C.CACHE / d / split).mkdir(parents=True, exist_ok=True)
    with Pool(32) as p:
        for k, _ in enumerate(p.imap_unordered(work, jobs, chunksize=8)):
            if (k + 1) % 500 == 0:
                print(f"  {k + 1}/{len(jobs)}", flush=True)
    print(f"[cache] train {len(train)} + val {len(C.VAL_IDS)} -> {C.CACHE}")


if __name__ == "__main__":
    main()
