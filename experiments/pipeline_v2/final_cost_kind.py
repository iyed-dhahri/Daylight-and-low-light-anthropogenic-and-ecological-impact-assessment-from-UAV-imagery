#!/usr/bin/env python
"""KinD rho = 3 latency (TensorFlow, CPU only: the iyed TF build has no GPU support) on the same 220
night_kind test images as final_cost.py (1024^2, decoded in RAM): 20 warm-up + 200 measured.
Per image = Kind/evaluate.py process_images steps: load_images normalization (min-max), resize to 713,
DecomNet, Restoration_net, Illumination_adjust_net (ratio 3), fusion, clip/uint8, resize back to 1024
(= pipeline_lib.block_b_input). TF intra/inter-op threads = physical cores available to the job.
Writes results/final/cost_kind_cpu.json."""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIND_DIR = HERE.parents[1] / "third_party" / "KinD"   # fetched by scripts/00_fetch_third_party.sh
N_WARM, N_MEAS = 20, 200


def main():
    sys.path.insert(0, str(HERE.parent / "sweep"))
    import sweep_lib as sl
    from PIL import Image
    ids = sl.split_ids("test")[:N_WARM + N_MEAS]
    imgs = [np.array(Image.open(sl.image_path("test", "night_kind", s)).convert("RGB")) for s in ids]

    out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    tpc = int(next(l.split(":")[1] for l in out.splitlines() if l.startswith("Thread(s) per core")))
    model = next(l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Model name"))
    n_phys = max(1, len(os.sched_getaffinity(0)) // tpc)

    os.chdir(KIND_DIR); sys.path.insert(0, str(KIND_DIR))
    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    import cv2
    from skimage import color, filters
    from model import DecomNet_simple, Restoration_net, Illumination_adjust_net
    cfg = tf.ConfigProto(intra_op_parallelism_threads=n_phys, inter_op_parallelism_threads=n_phys)
    sess = tf.Session(config=cfg)
    x_in = tf.placeholder(tf.float32, [None, None, None, 3]); r_in = tf.placeholder(tf.float32, [None, None, None, 3])
    i_in = tf.placeholder(tf.float32, [None, None, None, 1]); ratio_in = tf.placeholder(tf.float32, [None, None, None, 1])
    R, I = DecomNet_simple(x_in); out_r = Restoration_net(r_in, i_in); out_i = Illumination_adjust_net(i_in, ratio_in)
    for key, d in (("DecomNet", "decom_net_train"), ("Illumination_adjust_net", "illumination_adjust_net_train"),
                   ("Restoration_net", "Restoration_net_train")):
        tf.train.Saver(var_list=[v for v in tf.trainable_variables() if key in v.name]).restore(
            sess, tf.train.get_checkpoint_state(f"./checkpoint/{d}/").model_checkpoint_path)
    n_params = int(sum(np.prod(v.shape.as_list()) for v in tf.trainable_variables()))

    def kind(rgb):
        img = rgb.astype("float32") / 255.0
        img = np.float32((img - img.min()) / np.maximum(img.max() - img.min(), 0.001))     # utils.load_images
        x = cv2.resize(img, (713, 713))[None]
        r, i = sess.run([R, I], {x_in: x})
        rr = sess.run(out_r, {r_in: r, i_in: i})
        ai = sess.run(out_i, {i_in: i, ratio_in: np.full((1, 713, 713, 1), 3.0)})
        li = np.minimum((filters.gaussian(color.rgb2gray(np.squeeze(r)), 3) * 2) ** 0.5, 1)[None, ..., None]
        f = rr * ai * li + r * ai * (1 - li)
        y = np.clip(np.squeeze(f) * 255.0, 0, 255.0).astype("uint8")
        return cv2.resize(y, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    ts = []
    for k, img in enumerate(imgs):
        t0 = time.perf_counter(); kind(img)
        if k >= N_WARM:
            ts.append((time.perf_counter() - t0) * 1000)
    res = {"device": "cpu", "cpu_model": model, "tf_threads": n_phys, "host": platform.node(),
           "params": n_params, "latency": {"KinD rho=3": {"mean_ms": float(np.mean(ts)), "std_ms": float(np.std(ts)),
                                                          "n": len(ts)}},
           "gpu": "N/A (TensorFlow build without GPU support)"}
    (HERE / "results" / "final" / "cost_kind_cpu.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
