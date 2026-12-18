#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
anthropeco_eval.py
==================
Evaluate a trained Anthropeco-Net checkpoint on the RescueNet TEST split.

Produces, in --out:
  * metrics_test.json / metrics_test.csv  — per-class IoU + Dice, mIoU/mDice,
    pixel accuracy, for BOTH heads (damage + macro)
  * iou_perclass_test.png                 — per-class IoU bar chart (both heads)
  * overlays/<stem>.png                   — RGB | GT damage | pred damage | pred macro

Reuses the exact model / dataset / label-mapping from anthropeco_train.py so
evaluation is guaranteed consistent with training.

Examples
    # basic
    python anthropeco_eval.py --data /path/to/root --arch deeplabv3 \
        --ckpt checkpoints/anthropeco/deeplabv3/best_deeplabv3.pth --out eval/deeplabv3

    # with test-time augmentation (multi-scale + flip) and overlays for all test imgs
    python anthropeco_eval.py --data ... --arch pspnet \
        --ckpt .../best_pspnet.pth --out eval/pspnet --tta --save-all-overlays
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from anthropeco_train import (
    AnthropecoNet, RescueNetMTL, build_lut, resolve_image, build_eval_tf,
    DAMAGE_NAMES, MACRO_NAMES, N_DAMAGE, N_MACRO, IoUMeter,
    DAMAGE_COLORS, MACRO_COLORS, colorize,
    IGNORE, RAW_TO_DAMAGE, RAW_TO_MACRO, IMAGENET_MEAN, IMAGENET_STD,
)

Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------------------
# metrics from a confusion matrix
# ---------------------------------------------------------------------------
def metrics_from_cm(cm):
    cm = cm.double()
    inter = cm.diag()
    gt = cm.sum(1)
    pred = cm.sum(0)
    union = gt + pred - inter
    iou = inter / union.clamp(min=1e-9)
    dice = 2 * inter / (gt + pred).clamp(min=1e-9)
    acc = (inter.sum() / cm.sum().clamp(min=1e-9)).item()
    return iou, dice, acc


# ---------------------------------------------------------------------------
# inference — always returns normalized probabilities (softmax averaged)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_probs(model, x, tta=False, scales=(0.75, 1.0, 1.25)):
    """Return (damage_probs, macro_probs), both softmax-normalized at input res."""
    H, W = x.shape[-2:]
    if not tta:
        o = model(x)
        return F.softmax(o["pred_damage"], 1), F.softmax(o["pred_macro"], 1)
    dmg = mac = None
    k = 0
    for s in scales:
        xs = x if s == 1.0 else F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
        for flip in (False, True):
            xi = torch.flip(xs, dims=[3]) if flip else xs
            o = model(xi)
            d, m = o["pred_damage"], o["pred_macro"]
            if flip:
                d = torch.flip(d, dims=[3]); m = torch.flip(m, dims=[3])
            d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
            m = F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)
            pd, pm = F.softmax(d, 1), F.softmax(m, 1)
            dmg = pd if dmg is None else dmg + pd
            mac = pm if mac is None else mac + pm
            k += 1
    return dmg / k, mac / k


@torch.no_grad()
def predict_probs_sliding(model, x, tile=736, overlap=0.25, tta=False):
    """Sliding-window inference over a high-res image: run the model in
    overlapping `tile`-sized windows and average the softmax probabilities.
    Lets the model see objects at training scale (buildings/roads survive),
    which a single downsampled forward pass loses."""
    _, _, H, W = x.shape
    tile = min(tile, H, W)
    stride = max(1, int(round(tile * (1 - overlap))))
    dev = x.device
    dmg = torch.zeros(1, N_DAMAGE, H, W, device=dev)
    mac = torch.zeros(1, N_MACRO, H, W, device=dev)
    cnt = torch.zeros(1, 1, H, W, device=dev)

    def coords(L):
        cs = list(range(0, max(1, L - tile + 1), stride))
        if cs[-1] != L - tile:
            cs.append(L - tile)
        return cs

    for y in coords(H):
        for xx in coords(W):
            pd, pm = predict_probs(model, x[..., y:y + tile, xx:xx + tile], tta=tta)
            dmg[..., y:y + tile, xx:xx + tile] += pd
            mac[..., y:y + tile, xx:xx + tile] += pm
            cnt[..., y:y + tile, xx:xx + tile] += 1
    cnt = cnt.clamp(min=1)
    return dmg / cnt, mac / cnt


# ---------------------------------------------------------------------------
# overlays
# ---------------------------------------------------------------------------
def overlay(rgb, mask, palette, alpha=0.5):
    color = colorize(mask, palette)
    out = rgb.astype(np.float32).copy()
    m = mask < len(palette)                      # ignore (255) left untouched
    out[m] = (1 - alpha) * out[m] + alpha * color[m]
    return out.clip(0, 255).astype(np.uint8)


@torch.no_grad()
def save_overlays(model, dataset, device, out_dir, eval_size, tta, n, alpha=0.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tf = build_eval_tf(eval_size)
    dmg_lut = build_lut(RAW_TO_DAMAGE).numpy()
    mac_lut = build_lut(RAW_TO_MACRO).numpy()

    ids = dataset.ids if n is None else dataset.ids[:n]
    for stem in ids:
        rgb = np.array(Image.open(resolve_image(dataset.img_dir, stem)).convert("RGB"))
        raw = np.array(Image.open(dataset.lbl_dir / f"{stem}.png"))
        if raw.ndim == 3:
            raw = raw[..., 0]
        sample = tf(image=rgb, mask=raw)
        x = sample["image"].unsqueeze(0).to(device)
        raw_rs = sample["mask"].numpy().astype(np.int64)          # eval-size raw ids
        gt_dmg = dmg_lut[np.clip(raw_rs, 0, 255)]

        dmg_prob, mac_prob = predict_probs(model, x, tta=tta)
        pred_dmg = dmg_prob.argmax(1)[0].cpu().numpy()
        pred_mac = mac_prob.argmax(1)[0].cpu().numpy()

        # display base = the eval-size RGB, matching the mask resolution
        disp = sample["image"].cpu().numpy().transpose(1, 2, 0)
        disp = (disp * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)).clip(0, 1)
        disp = (disp * 255).astype(np.uint8)

        fig, ax = plt.subplots(1, 4, figsize=(18, 5))
        ax[0].imshow(disp); ax[0].set_title("image"); ax[0].axis("off")
        ax[1].imshow(overlay(disp, gt_dmg, DAMAGE_COLORS, alpha)); ax[1].set_title("GT damage"); ax[1].axis("off")
        ax[2].imshow(overlay(disp, pred_dmg, DAMAGE_COLORS, alpha)); ax[2].set_title("pred damage"); ax[2].axis("off")
        ax[3].imshow(overlay(disp, pred_mac, MACRO_COLORS, alpha)); ax[3].set_title("pred macro (nat/anthro)"); ax[3].axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / f"{stem}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    print(f"[overlays] saved {len(ids)} to {out_dir}")


def plot_iou_bars(d_iou, m_iou, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5),
                           gridspec_kw={"width_ratios": [3, 1]})
    c0 = [c / 255 for c in DAMAGE_COLORS[1]]  # arbitrary consistent colour
    b0 = ax[0].bar(DAMAGE_NAMES, d_iou.tolist(), color="#4C72B0")
    ax[0].set_title(f"Head A — per-class IoU (mIoU={d_iou.mean():.3f})")
    ax[0].set_ylim(0, 1); ax[0].tick_params(axis="x", rotation=30); ax[0].grid(axis="y", alpha=.3)
    for r, v in zip(b0, d_iou.tolist()):
        ax[0].text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    b1 = ax[1].bar(MACRO_NAMES, m_iou.tolist(), color="#C44E52")
    ax[1].set_title(f"Head B — IoU (mIoU={m_iou.mean():.3f})")
    ax[1].set_ylim(0, 1); ax[1].tick_params(axis="x", rotation=20); ax[1].grid(axis="y", alpha=.3)
    for r, v in zip(b1, m_iou.tolist()):
        ax[1].text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    plt.tight_layout(); plt.savefig(out_path, dpi=130, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="root containing DATA/test/{org-img,labels}")
    ap.add_argument("--arch", required=True,
                    choices=["pspnet", "deeplabv3", "attunet", "segformer"])
    ap.add_argument("--ckpt", required=True, help="path to best_<arch>.pth")
    ap.add_argument("--encoder", default="resnet50")
    ap.add_argument("--eval-size", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tta", action="store_true", help="multi-scale + hflip test-time augmentation")
    ap.add_argument("--tile", action="store_true",
                    help="sliding-window inference at higher res (recovers small buildings/roads)")
    ap.add_argument("--tile-size", type=int, default=736, help="window size for --tile (match train crop)")
    ap.add_argument("--infer-res", type=int, default=2048,
                    help="longest side to resize to before tiling (0 = native full res)")
    ap.add_argument("--tile-overlap", type=float, default=0.25)
    ap.add_argument("--split", default="test")
    ap.add_argument("--img-dirname", default="images")
    ap.add_argument("--lbl-dirname", default="labels")
    ap.add_argument("--n-overlays", type=int, default=12, help="how many test overlays to save")
    ap.add_argument("--save-all-overlays", action="store_true")
    ap.add_argument("--out", default="./eval")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    # model + weights (encoder_weights=None: we load trained weights, no download)
    model = AnthropecoNet(args.arch, encoder=args.encoder, weights=None).to(device)
    ck = torch.load(args.ckpt, map_location="cpu")
    sd = ck.get("model", ck)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[load] {args.ckpt} (epoch {ck.get('epoch','?')}, "
          f"best {ck.get('best','?')}) missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    ds = RescueNetMTL(args.data, args.split, crop=args.eval_size, eval_size=args.eval_size,
                      train=False, img_dirname=args.img_dirname, lbl_dirname=args.lbl_dirname)
    print(f"[data] test images: {len(ds)}")

    md, mm = IoUMeter(N_DAMAGE), IoUMeter(N_MACRO)

    if args.tile:
        # High-res sliding-window path (per image, batch 1). Resize image+GT to
        # infer-res (long side), tile the image, compare pred to GT at that res.
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        import cv2
        dmg_lut = build_lut(RAW_TO_DAMAGE).numpy()
        mac_lut = build_lut(RAW_TO_MACRO).numpy()
        norm = A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])
        print(f"[eval] tiled inference: infer_res={args.infer_res or 'native'} "
              f"tile={args.tile_size} overlap={args.tile_overlap} tta={args.tta}")
        with torch.no_grad():
            for k, stem in enumerate(ds.ids):
                rgb = np.array(Image.open(resolve_image(ds.img_dir, stem)).convert("RGB"))
                raw = np.array(Image.open(ds.lbl_dir / f"{stem}.png"))
                if raw.ndim == 3:
                    raw = raw[..., 0]
                if args.infer_res:                     # resize long side -> infer_res
                    h, w = rgb.shape[:2]
                    sc = args.infer_res / max(h, w)
                    if sc < 1.0:
                        nh, nw = int(round(h * sc)), int(round(w * sc))
                        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
                        raw = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_NEAREST)
                x = norm(image=rgb)["image"].unsqueeze(0).to(device)
                dmg_p, mac_p = predict_probs_sliding(model, x, tile=args.tile_size,
                                                     overlap=args.tile_overlap, tta=args.tta)
                gt_d = torch.from_numpy(dmg_lut[np.clip(raw, 0, 255)]).to(device)
                gt_m = torch.from_numpy(mac_lut[np.clip(raw, 0, 255)]).to(device)
                md.update(dmg_p, gt_d)
                mm.update(mac_p, gt_m)
                if (k + 1) % 50 == 0:
                    print(f"   tiled {k+1}/{len(ds.ids)}", flush=True)
    else:
        loader = DataLoader(ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True)
        with torch.no_grad():
            for images, dmg, mac in loader:
                images = images.to(device, non_blocking=True)
                dmg = dmg.to(device, non_blocking=True)
                mac = mac.to(device, non_blocking=True)
                d_p, m_p = predict_probs(model, images, tta=args.tta)
                md.update(d_p, dmg)
                mm.update(m_p, mac)

    d_iou, d_dice, d_acc = metrics_from_cm(md.cm)
    m_iou, m_dice, m_acc = metrics_from_cm(mm.cm)

    # ---- report ----
    print("\n================ TEST RESULTS "
          f"({args.arch}{' +TTA' if args.tta else ''}) ================")
    print(f"Head A  mIoU {d_iou.mean():.4f} | mDice {d_dice.mean():.4f} | pixel-acc {d_acc:.4f}")
    for nm, i, dc in zip(DAMAGE_NAMES, d_iou.tolist(), d_dice.tolist()):
        print(f"   {nm:18s} IoU {i:.4f}  Dice {dc:.4f}")
    print(f"Head B  mIoU {m_iou.mean():.4f} | mDice {m_dice.mean():.4f} | pixel-acc {m_acc:.4f}")
    for nm, i, dc in zip(MACRO_NAMES, m_iou.tolist(), m_dice.tolist()):
        print(f"   {nm:18s} IoU {i:.4f}  Dice {dc:.4f}")

    # ---- persist metrics (json + csv) ----
    result = {
        "arch": args.arch, "ckpt": str(args.ckpt), "tta": args.tta,
        "eval_size": args.eval_size, "n_test": len(ds),
        "headA_mIoU": d_iou.mean().item(), "headA_mDice": d_dice.mean().item(), "headA_pixel_acc": d_acc,
        "headB_mIoU": m_iou.mean().item(), "headB_mDice": m_dice.mean().item(), "headB_pixel_acc": m_acc,
        "headA_per_class_IoU": dict(zip(DAMAGE_NAMES, d_iou.tolist())),
        "headA_per_class_Dice": dict(zip(DAMAGE_NAMES, d_dice.tolist())),
        "headB_per_class_IoU": dict(zip(MACRO_NAMES, m_iou.tolist())),
    }
    (out_dir / "metrics_test.json").write_text(json.dumps(result, indent=2))
    with open(out_dir / "metrics_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["head", "class", "IoU", "Dice"])
        for nm, i, dc in zip(DAMAGE_NAMES, d_iou.tolist(), d_dice.tolist()):
            w.writerow(["A_damage", nm, f"{i:.4f}", f"{dc:.4f}"])
        for nm, i, dc in zip(MACRO_NAMES, m_iou.tolist(), m_dice.tolist()):
            w.writerow(["B_macro", nm, f"{i:.4f}", f"{dc:.4f}"])
        w.writerow(["A_damage", "MEAN", f"{d_iou.mean():.4f}", f"{d_dice.mean():.4f}"])
        w.writerow(["B_macro", "MEAN", f"{m_iou.mean():.4f}", f"{m_dice.mean():.4f}"])
    print(f"[metrics] wrote {out_dir/'metrics_test.json'} and .csv")

    # ---- plots + overlays ----
    plot_iou_bars(d_iou, m_iou, out_dir / "iou_perclass_test.png")
    print(f"[plot] wrote {out_dir/'iou_perclass_test.png'}")
    n = None if args.save_all_overlays else args.n_overlays
    save_overlays(model, ds, device, out_dir / "overlays", args.eval_size, args.tta, n)


if __name__ == "__main__":
    main()
