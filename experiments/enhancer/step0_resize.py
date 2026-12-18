#!/usr/bin/env python
"""Step 0: resize round trip without KinD on the test night sets: input -> cv2.resize 713x713 (linear, as
Kind/evaluate.py) -> cv2.resize back to the input size (linear, as pipeline_lib.block_b_input).
Also recomputes 'none' and checks it equals the sweep's per-image confusion matrices.
Writes results/cms_test_<set>_resize.npz and results/step0_resize.json."""
import json

import cv2
import numpy as np
import torch

import common as C
import evalcore as E


def main():
    dev = "cuda"
    seg = C.load_frozen_seg(dev)
    ids = C.sl.split_ids("test")
    gts = {s: E.load_gt("test", s) for s in ids}
    res = {}
    for subset in C.sl.NIGHT_SETS:
        sweep, sweep_ids = C.sl.load_cms("test", subset)
        assert sweep_ids == ids
        items = [((lambda p=C.sl.image_path("test", subset, s): C.pl.load_rgb(p)), gts[s]) for s in ids]
        a0, b0 = E.eval_images(seg, items, dev)
        same = bool(np.array_equal(a0, sweep["none"]["A"]) and np.array_equal(b0, sweep["none"]["B"]))
        rt = lambda rgb: cv2.resize(cv2.resize(rgb, (713, 713)), (rgb.shape[1], rgb.shape[0]),
                                    interpolation=cv2.INTER_LINEAR)
        a, b = E.eval_images(seg, items, dev, rt)
        np.savez(C.RESULTS / f"cms_test_{subset}_resize.npz", ids=np.array(ids), A=a, B=b)
        res[subset] = {"none": [E.miou(a0.sum(0)), E.miou(b0.sum(0))],
                       "none_identical_to_sweep": same,
                       "resize_only": [E.miou(a.sum(0)), E.miou(b.sum(0))],
                       "kind_r3": [E.miou(sweep["kind_r3"]["A"].sum(0)), E.miou(sweep["kind_r3"]["B"].sum(0))]}
        r = res[subset]
        print(f"[{subset}] none {r['none'][0]:.4f}/{r['none'][1]:.4f} (identical to sweep: {same}) | "
              f"resize-only {r['resize_only'][0]:.4f}/{r['resize_only'][1]:.4f} | "
              f"KinD3 {r['kind_r3'][0]:.4f}/{r['kind_r3'][1]:.4f}", flush=True)
    (C.RESULTS / "step0_resize.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
