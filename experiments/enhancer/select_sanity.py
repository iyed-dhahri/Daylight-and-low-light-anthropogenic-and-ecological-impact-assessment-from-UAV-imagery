#!/usr/bin/env python
"""Steps 3-4: pick the grid run on the generic-dark validation criterion, plot the training curves,
and run the sanity checks (validation only).

  results/selection.json, results/fig_training.pdf
  results/sanity.json: AnthropEco-Net checksums (per run), day-val drop with the enhancer always applied
  results/val_examples/<id>.png: generic-dark val input | enhanced | day (first 6 val ids, fixed rule)
"""
import csv
import json

import numpy as np
import torch
from PIL import Image

import common as C
import evalcore as E
from enhancer import DCENet

RUNS = ["kd0_tv0", "kd0_tv10", "kd1_tv0", "kd1_tv10"]
LABEL = {"kd0_tv0": r"$\lambda_{kd}=0, \lambda_{tv}=0$", "kd0_tv10": r"$\lambda_{kd}=0, \lambda_{tv}=10$",
         "kd1_tv0": r"$\lambda_{kd}=1, \lambda_{tv}=0$", "kd1_tv10": r"$\lambda_{kd}=1, \lambda_{tv}=10$"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]          # categorical slots 1, 2, 3, 7


def load_enh(name, device):
    enh = DCENet().to(device)
    ck = torch.load(C.HERE / "runs" / name / "best.pt", map_location=device)
    enh.load_state_dict(ck["model"]); enh.eval()
    return enh, ck["epoch"]


def main():
    summ = {r: json.loads((C.HERE / "runs" / r / "summary.json").read_text()) for r in RUNS}
    logs = {r: list(csv.DictReader(open(C.HERE / "runs" / r / "log.csv"))) for r in RUNS}
    best = max(RUNS, key=lambda r: summ[r]["best_dark_crit"])
    ident = float(logs[best][0]["dark_crit"])
    sel = {"selected": best, "criterion": "1/2 (Head A + Head B) on the generic-dark val set (150 ids, seed 0)",
           "identity_epoch0_dark_crit": ident,
           "runs": {r: {"best_epoch": summ[r]["best_epoch"], "last_epoch": summ[r]["last_epoch"],
                        "best_dark_crit": summ[r]["best_dark_crit"], "best_val": summ[r]["best_val"],
                        "seg_unchanged": summ[r]["seg_unchanged"]} for r in RUNS}}
    (C.RESULTS / "selection.json").write_text(json.dumps(sel, indent=2))
    for r in RUNS:
        s = sel["runs"][r]
        print(f"{r:9s} best epoch {s['best_epoch']:2d}/{s['last_epoch']:2d}  dark_crit {s['best_dark_crit']:.4f}  "
              f"synt {s['best_val']['synt_crit']:.4f}  kind {s['best_val']['kind_crit']:.4f}  seg unchanged {s['seg_unchanged']}")
    print(f"[select] {best} (identity at epoch 0: {ident:.4f})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for r, c, mk in zip(RUNS, COLORS, "osD^"):
        ep = [int(x["epoch"]) for x in logs[r]]
        ax.plot(ep, [float(x["dark_crit"]) for x in logs[r]], color=c, lw=1.2, marker=mk, ms=2.5, label=LABEL[r])
    ax.axhline(ident, color="0.35", ls=(0, (4, 2.5)), lw=1.0, label="identity (no conditioning)")
    ax.set_xlabel("epoch"); ax.set_ylabel(r"val criterion $\frac{1}{2}$(A+B)")
    ax.grid(axis="y", lw=0.4, color="0.88")
    ax.legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3); fig.savefig(C.RESULTS / "fig_training.pdf"); plt.close(fig)

    # ---- sanity: day validation images, enhancer always applied ----
    dev = "cuda"
    seg = C.load_frozen_seg(dev)
    sha0 = C.checksum(seg)
    enh, ep = load_enh(best, dev)
    items = [((lambda s=s: C.pl.load_rgb(C.sl.image_path("val", "day", s))), E.load_gt("val", s)) for s in C.VAL_IDS]
    a0, b0 = E.eval_images(seg, items, dev)
    a1, b1 = E.eval_images(seg, items, dev, lambda rgb: C.apply_enhancer(enh, rgb, dev))
    none = [E.miou(a0.sum(0)), E.miou(b0.sum(0))]
    alw = [E.miou(a1.sum(0)), E.miou(b1.sum(0))]
    san = {"selected": best, "epoch": ep,
           "seg_sha256_runs": {r: [summ[r]["seg_sha256_before"], summ[r]["seg_sha256_after"]] for r in RUNS},
           "seg_sha256_here": [sha0, C.checksum(seg)],
           "day_val_none": none, "day_val_always": alw, "drop": [none[0] - alw[0], none[1] - alw[1]],
           "drop_within_0.01": bool(none[0] - alw[0] <= 0.01 and none[1] - alw[1] <= 0.01)}
    (C.RESULTS / "sanity.json").write_text(json.dumps(san, indent=2))
    print(json.dumps(san, indent=1))

    out = C.RESULTS / "val_examples"
    out.mkdir(exist_ok=True)
    for sid in C.VAL_IDS[:6]:
        dark = C.pl.load_rgb(C.HERE / "data" / "val_dark" / f"{sid}.png")
        day = np.array(Image.open(C.CACHE / "img1024" / "val" / f"{sid}.png"))
        sep = np.full((1024, 12, 3), 255, np.uint8)
        Image.fromarray(np.concatenate([dark, sep, C.apply_enhancer(enh, dark, dev), sep, day], 1)).resize(
            (1548, 512), Image.BILINEAR).save(out / f"{sid}_dark_enhanced_day.png")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
