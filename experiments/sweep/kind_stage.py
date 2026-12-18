#!/usr/bin/env python
"""KinD stage of the conditioning sweep (TensorFlow, run in its own process).

Same computation as IIDAMNet/Kind/evaluate.py::process_images (load_images ->
cv2.resize to --size -> DecomNet -> Restoration_net -> Illumination_adjust_net
at EXPOSURE_RATIO -> fusion -> utils.save_images), split in two so a ratio
sweep does not redo the expensive, ratio-independent part:

  <out>/decomp/<name>.npz       decom_r_low, decom_i_low, restoration_r (float32)
  <out>/ratio<r>/kind_<name>    fusion for exposure ratio r, written by the repo's
                                own utils.save_images (PNG bytes, input file name)

    python kind_stage.py --list files.txt --out cache/test/night_synt --ratios 3
    python kind_stage.py --list day_val.txt --out data/val/night_kind_gen --size 1024 --ratios 0.2
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

KIND_DIR = Path(__file__).resolve().parents[2] / "third_party" / "KinD"   # fetched by scripts/00_fetch_third_party.sh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="text file, one input image path per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=713, help="square resize before KinD (Kind/evaluate.py: 713)")
    ap.add_argument("--ratios", type=float, nargs="+", required=True)
    args = ap.parse_args()

    paths = [Path(l.strip()).resolve() for l in open(args.list) if l.strip()]
    if len({p.name for p in paths}) != len(paths):
        raise SystemExit("input file names must be unique (outputs are keyed by name)")
    out = Path(args.out).resolve()
    (out / "decomp").mkdir(parents=True, exist_ok=True)
    for r in args.ratios:
        (out / f"ratio{r:g}").mkdir(exist_ok=True)

    os.chdir(KIND_DIR)                       # checkpoints are restored from './checkpoint/...'
    sys.path.insert(0, str(KIND_DIR))
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    import cv2
    from skimage import color, filters
    from utils import load_images, save_images
    from model import DecomNet_simple, Restoration_net, Illumination_adjust_net

    sess = tf.Session()
    input_decom = tf.placeholder(tf.float32, [None, None, None, 3], name='input_decom')
    input_low_r = tf.placeholder(tf.float32, [None, None, None, 3], name='input_low_r')
    input_low_i = tf.placeholder(tf.float32, [None, None, None, 1], name='input_low_i')
    input_low_i_ratio = tf.placeholder(tf.float32, [None, None, None, 1], name='input_low_i_ratio')
    R_decom, I_decom = DecomNet_simple(input_decom)
    output_r = Restoration_net(input_low_r, input_low_i)
    output_i = Illumination_adjust_net(input_low_i, input_low_i_ratio)
    for key, d in (("DecomNet", "decom_net_train"), ("Illumination_adjust_net", "illumination_adjust_net_train"),
                   ("Restoration_net", "Restoration_net_train")):
        ck = tf.train.get_checkpoint_state(f"./checkpoint/{d}/")
        if not ck:
            raise SystemExit(f"KinD checkpoint missing: {KIND_DIR / 'checkpoint' / d}")
        tf.train.Saver(var_list=[v for v in tf.trainable_variables() if key in v.name]).restore(
            sess, ck.model_checkpoint_path)

    t0 = time.time()
    n_dec = 0
    for k, p in enumerate(paths):
        todo = [r for r in args.ratios if not (out / f"ratio{r:g}" / f"kind_{p.name}").exists()]
        if not todo:
            continue
        dpath = out / "decomp" / f"{p.name}.npz"
        if dpath.exists():
            z = np.load(dpath)
            decom_r_low, decom_i_low, restoration_r = z["decom_r_low"], z["decom_i_low"], z["restoration_r"]
        else:
            img_data = load_images(str(p))
            img_resized = cv2.resize(img_data, (args.size, args.size))
            input_low_eval = np.expand_dims(img_resized, axis=0)
            decom_r_low, decom_i_low = sess.run([R_decom, I_decom], feed_dict={input_decom: input_low_eval})
            restoration_r = sess.run(output_r, feed_dict={input_low_r: decom_r_low, input_low_i: decom_i_low})
            np.savez(dpath, decom_r_low=decom_r_low, decom_i_low=decom_i_low, restoration_r=restoration_r)
            n_dec += 1
        h, w = decom_r_low.shape[1], decom_r_low.shape[2]
        decom_r_sq = np.squeeze(decom_r_low)
        r_gray_gaussion = filters.gaussian(color.rgb2gray(decom_r_sq), 3)
        low_i = np.minimum((r_gray_gaussion * 2) ** 0.5, 1)
        low_i_expand_3 = low_i[None, :, :, None]
        for r in todo:
            ratio_map = (np.ones([h, w]) * r)[None, :, :, None]
            adjust_i = sess.run(output_i, feed_dict={input_low_i: decom_i_low, input_low_i_ratio: ratio_map})
            fusion = restoration_r * adjust_i * low_i_expand_3 + decom_r_low * adjust_i * (1 - low_i_expand_3)
            save_images(str(out / f"ratio{r:g}" / f"kind_{p.name}"), fusion)
        if (k + 1) % 25 == 0:
            print(f"  kind {k + 1}/{len(paths)} ({n_dec} decompositions, {time.time() - t0:.0f}s)", flush=True)
    print(f"[kind] {len(paths)} images, {n_dec} new decompositions, ratios {args.ratios}, "
          f"{time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
