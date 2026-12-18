#!/usr/bin/env python
"""Final numbers: per-image latency and size of every pipeline stage at 1024 x 1024, batch 1.

Inputs: the first 220 night_kind test images (native 1024 x 1024, decoded once into RAM; disk I/O excluded).
20 warm-up iterations, then mean +- std over the next 200 images. GPU timings use torch.cuda.synchronize.
CPU: single process, torch.set_num_threads(physical cores available to the job).

Stages (input = decoded uint8 RGB 1024^2 unless stated):
  luminance classifier      luma256 < tau (cv2 resize + mean), runs on CPU in the pipeline
  task-trained enhancer     DCE-Net forward on the [0,1] tensor
  Zero-DCE                  official model forward on the [0,1] tensor
  AnthropEco-Net            forward of the normalized 1024^2 tensor (encoder + Head A + Head B)
  experts + fusion          pipeline_lib.BlockB.masks (gridder defaults; includes its own AnthropEco-Net pass)
  full new pipeline         uint8 -> classifier -> enhancer (night) -> uint8 -> build_eval_tf -> AnthropEco-Net
                            -> argmax of both heads (everything a scored prediction needs)
  MobileNetV2 off-the-shelf evaluate_folders preprocessing (500^2) + forward   [classifier table]
  MobileNetV2 fine-tuned    classifier.to_input (224^2) + forward                [classifier table]

    python final_cost.py --device cuda|cpu
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ENH_DIR = HERE.parent / "enhancer"
sys.path.insert(0, str(ENH_DIR))
import common as C  # noqa: E402
import evalcore as E  # noqa: E402
from classifier import luma256, to_input, CLF_W, OUT as CLF_RUN  # noqa: E402
from enhancer import DCENet, ZeroDCEOfficial  # noqa: E402
from evaluate_folders import load_model as load_mbv2  # noqa: E402

OUT = HERE / "results" / "final"
TAU, N_WARM, N_MEAS = 84, 20, 200
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def physical_cores():
    avail = len(os.sched_getaffinity(0))
    out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    tpc = int(next(l.split(":")[1] for l in out.splitlines() if l.startswith("Thread(s) per core")))
    model = next(l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Model name"))
    return max(1, avail // tpc), avail, tpc, model


def timeit(fn, imgs, dev):
    ts = []
    for k, img in enumerate(imgs):
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(img)
        if dev == "cuda":
            torch.cuda.synchronize()
        if k >= N_WARM:
            ts.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(ts)), "std_ms": float(np.std(ts)), "n": len(ts)}


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True)
    ap.add_argument("--skip-experts", action="store_true")
    a = ap.parse_args()
    dev = a.device
    info = {"device": dev}
    if dev == "cpu":
        n_phys, n_avail, tpc, model = physical_cores()
        torch.set_num_threads(n_phys)
        info.update({"cpu_model": model, "torch_threads": torch.get_num_threads(), "cpus_available": n_avail,
                     "threads_per_core": tpc})
    else:
        info["gpu"] = torch.cuda.get_device_name(0)
    info["host"] = platform.node()
    torch.manual_seed(0)

    ids = C.sl.split_ids("test")[:N_WARM + N_MEAS]
    imgs = [C.pl.load_rgb(C.sl.image_path("test", "night_kind", s)) for s in ids]
    assert all(i.shape == (1024, 1024, 3) for i in imgs)

    seg = C.load_frozen_seg(dev)
    enh = DCENet().to(dev)
    enh.load_state_dict(torch.load(ENH_DIR / "runs" / "kd0_tv10" / "best.pt", map_location=dev)["model"]); enh.eval()
    zd = ZeroDCEOfficial().to(dev)
    off = load_mbv2(str(CLF_W), dev)
    ft = load_mbv2(str(CLF_W), dev)
    ft.load_state_dict(torch.load(CLF_RUN / "best.pt", map_location=dev)); ft.eval()

    to01 = lambda img: torch.from_numpy(img).to(dev).permute(2, 0, 1)[None].float() / 255
    seg_x = lambda img: E.seg_input(img, dev)

    def full(img):
        x = C.apply_enhancer(enh, img, dev) if luma256(img) < TAU else img
        d, m = E.predict(seg, x, dev)
        return d.argmax(1), m.argmax(1)

    def off_cls(img):            # evaluate_folders.predict preprocessing on an in-memory RGB image
        import cv2
        x = (torch.tensor(cv2.resize(img, (500, 500))).permute(2, 0, 1).float() / 255 - MEAN) / STD
        return off(x[None].to(dev)).argmax(1)

    res = {}
    with torch.no_grad():
        res["luminance classifier"] = timeit(lambda img: luma256(img) < TAU, imgs, "cpu")
        res["task-trained enhancer"] = timeit(lambda img: enh(to01(img)), imgs, dev)
        res["Zero-DCE (pretrained)"] = timeit(lambda img: zd(to01(img)), imgs, dev)
        xs = [seg_x(i) for i in imgs[:1]]
        res["AnthropEco-Net"] = timeit(lambda img: seg(seg_x(img)), imgs, dev)   # resize 1024 + normalize + forward
        res["AnthropEco-Net (forward only)"] = timeit(lambda x: seg(x), [xs[0]] * len(imgs), dev)
        res["full new pipeline"] = timeit(full, imgs, dev)
        res["MobileNetV2 off-the-shelf (500^2)"] = timeit(off_cls, imgs, dev)
        res["MobileNetV2 fine-tuned (224^2)"] = timeit(lambda img: ft(to_input(img)[None].to(dev)).argmax(1), imgs, dev)
        if not a.skip_experts:
            bb = C.pl.BlockB(dev)
            res["experts + fusion (BlockB.masks)"] = timeit(lambda img: bb.masks(img, **C.pl.GRID_DEFAULTS), imgs, dev)
            info["params_experts"] = {"eco_classifier": nparams(bb.cls), "turbidity": nparams(bb.turb)}
    info["params"] = {"luminance classifier": 0, "task-trained enhancer": nparams(enh), "Zero-DCE (pretrained)": nparams(zd),
                      "AnthropEco-Net": nparams(seg), "MobileNetV2": nparams(off)}
    info["latency"] = res
    (OUT / f"cost_{dev}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
