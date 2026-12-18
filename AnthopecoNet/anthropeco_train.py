#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
anthropeco_train.py
===================
Multi-task training for **Anthropeco-Net** on RescueNet.

Two heads on a shared encoder:
  * Head A (damage / semantic) — 6 classes:
        0 background | 1 building-intact | 2 building-damaged | 3 road | 4 water | 5 tree
  * Head B (macro, FRUGAL = single 1x1 conv) — 2 classes:
        0 natural | 1 anthropogenic

Backbones (--arch), all via segmentation_models_pytorch so Head B can tap the
deepest encoder feature uniformly. For PSPNet that deepest feature is exactly
the map feeding the Pyramid Pooling Module, honouring the original design.
    pspnet | deeplabv3 | attunet | segformer

Label ids are remapped ON THE FLY from the raw RescueNet ids (1..11), confirmed
by visual audit:
    1,11 = Background   2 = Water   3 = Building-No-Damage
    4,5,6 = Building damage levels   7 = Vehicle   8 = Road(clear+blocked)
    9 = Tree   10 = Pool
Raw id 0 (sparse no-data/border) and crop padding are treated as ignore (255).

I could NOT run this here (no GPU / data / deps in this environment), so please
do a 1-epoch smoke test first:  see the --limit / small --epochs flags below.

Deps: torch, segmentation_models_pytorch, albumentations (1.3–1.4 API), opencv,
      numpy, pillow. If you are on albumentations 2.x, see the NOTE in the
      transform section (a couple of kwargs were renamed).
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # 12 MP UAV frames would otherwise trip the bomb check

# ---------------------------------------------------------------------------
# Class mapping  (raw RescueNet id -> task label).  Default = 255 (ignore),
# which automatically covers raw id 0 (no-data) and crop padding.
# ---------------------------------------------------------------------------
IGNORE = 255

RAW_TO_DAMAGE = {1: 0, 11: 0, 7: 0, 10: 0,   # background (+ vehicle, pool per spec)
                 3: 1,                        # building intact
                 4: 2, 5: 2, 6: 2,            # building damaged (all levels merged)
                 8: 3,                        # road (clear + blocked merged)
                 2: 4,                        # water
                 9: 5}                        # tree
RAW_TO_MACRO = {1: 0, 2: 0, 9: 0, 11: 0,      # natural: background, water, tree
                3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 10: 1}  # anthropogenic

DAMAGE_NAMES = ["background", "building-intact", "building-damaged", "road", "water", "tree"]
MACRO_NAMES = ["natural", "anthropogenic"]
N_DAMAGE = len(DAMAGE_NAMES)   # 6
N_MACRO = len(MACRO_NAMES)     # 2

# Colours for the visual QA overlays (index = class id)
DAMAGE_COLORS = np.array([[0, 0, 0], [0, 255, 0], [255, 0, 0],
                          [128, 128, 128], [0, 0, 255], [0, 128, 0]], dtype=np.uint8)
MACRO_COLORS = np.array([[34, 139, 34], [178, 34, 34]], dtype=np.uint8)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_lut(mapping, size=256, default=IGNORE):
    lut = torch.full((size,), default, dtype=torch.long)
    for k, v in mapping.items():
        lut[k] = v
    return lut


# ---------------------------------------------------------------------------
# Transforms  (albumentations 2.x API: fill/fill_mask, size=(h,w))
#   If you are on albumentations 1.3–1.4 instead, use value=/mask_value= on
#   PadIfNeeded and height=/width= on RandomCrop/Resize.
# ---------------------------------------------------------------------------
# --- version-robust constructors (work on albumentations 1.x AND 2.x) --------
# 2.x renamed PadIfNeeded value/mask_value -> fill/fill_mask and moved some
# crop/resize transforms to a size=(h,w) tuple. Rather than guess the exact
# signature for a given installed version, we try one form and fall back to
# the other. (2.x validates via pydantic, so a wrong kwarg raises — hence the
# broad except; if BOTH forms fail the second raises visibly.)
def _pad_if_needed(crop):
    common = dict(min_height=crop, min_width=crop, border_mode=cv2.BORDER_CONSTANT)
    try:
        return A.PadIfNeeded(**common, fill=0, fill_mask=0)        # albumentations >= 2.x
    except Exception:
        return A.PadIfNeeded(**common, value=0, mask_value=0)      # albumentations 1.x


def _random_crop(crop):
    try:
        return A.RandomCrop(height=crop, width=crop)              # 1.x (and many 2.x builds)
    except Exception:
        return A.RandomCrop(size=(crop, crop))                    # 2.x size-tuple form


def _resize(size):
    try:
        return A.Resize(height=size, width=size)
    except Exception:
        return A.Resize(size=(size, size))


def build_train_tf(crop):
    return A.Compose([
        A.LongestMaxSize(max_size=1600),                          # tame the 4000px giant, keep detail
        A.RandomScale(scale_limit=(-0.5, 1.0), p=1.0),            # 0.5x .. 2.0x multi-scale
        _pad_if_needed(crop),
        _random_crop(crop),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),                                    # aerial => full D4 symmetry is valid
        A.RandomRotate90(p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10),
            A.RGBShift(r_shift_limit=10, g_shift_limit=10, b_shift_limit=10),
        ], p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def build_eval_tf(size):
    return A.Compose([
        _resize(size),                                            # deterministic, comparable metrics
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def resolve_image(img_dir: Path, stem: str) -> Path:
    """Label stem may be '<id>_lab'; the image is '<id>.<ext>'."""
    base = stem[:-4] if stem.endswith("_lab") else stem
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        p = img_dir / f"{base}{ext}"
        if p.exists():
            return p
    hits = list(img_dir.glob(f"{base}.*"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"No image found for label stem '{stem}' in {img_dir}")


class RescueNetMTL(Dataset):
    def __init__(self, root, split, crop, eval_size, train,
                 img_dirname="images", lbl_dirname="labels", limit=None):
        base = Path(root) / "DATA" / split
        self.img_dir = base / img_dirname
        self.lbl_dir = base / lbl_dirname
        if not self.lbl_dir.is_dir():
            raise FileNotFoundError(f"Label dir not found: {self.lbl_dir}")
        self.ids = sorted(p.stem for p in self.lbl_dir.glob("*.png"))
        if limit:
            self.ids = self.ids[:limit]
        if not self.ids:
            raise RuntimeError(f"No .png labels under {self.lbl_dir}")
        self.tf = build_train_tf(crop) if train else build_eval_tf(eval_size)
        self.dmg_lut = build_lut(RAW_TO_DAMAGE)
        self.mac_lut = build_lut(RAW_TO_MACRO)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        stem = self.ids[i]
        img = np.array(Image.open(resolve_image(self.img_dir, stem)).convert("RGB"))
        raw = np.array(Image.open(self.lbl_dir / f"{stem}.png"))
        if raw.ndim == 3:                      # some labels are saved as RGB; take one channel
            raw = raw[..., 0]
        out = self.tf(image=img, mask=raw)
        image = out["image"]                   # float CHW
        raw_t = out["mask"].long().clamp_(0, 255)   # HxW long (raw ids, padding=0)
        damage = self.dmg_lut[raw_t]           # HxW long in {0..5, 255}
        macro = self.mac_lut[raw_t]            # HxW long in {0,1, 255}
        return image, damage, macro


# ---------------------------------------------------------------------------
# Model:  shared encoder + Head A (arch decoder) + Head B (frugal 1x1 conv)
# ---------------------------------------------------------------------------
class FrugalMacroHead(nn.Module):
    """Head B — extremely minimalist: a single 1x1 convolution. Nothing else."""
    def __init__(self, in_channels, n_macro=N_MACRO):
        super().__init__()
        self.classifier = nn.Conv2d(in_channels, n_macro, kernel_size=1)

    def forward(self, x):
        return self.classifier(x)


def build_base(arch, classes, encoder, weights):
    arch = arch.lower()

    def _try(fn):
        """Build with pretrained weights; if offline download fails, warn and
        fall back to random init so the job still runs (compute nodes have no
        internet — cache the weights on the login node to avoid this; see README)."""
        try:
            return fn(weights)
        except Exception as e:
            msg = str(e).lower()
            if any(s in msg for s in ("url", "route", "download", "connection", "http")):
                print(f"[warn] could not fetch pretrained weights offline ({e}); "
                      f"falling back to encoder_weights=None (RANDOM INIT). "
                      f"Pre-cache weights on the login node for a proper run.")
                return fn(None)
            raise

    if arch == "pspnet":
        return _try(lambda w: smp.PSPNet(encoder_name=encoder, encoder_weights=w,
                                         classes=classes, activation=None))
    if arch in ("deeplabv3", "deeplab", "deeplabv3plus"):
        return _try(lambda w: smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights=w,
                                                classes=classes, activation=None))
    if arch in ("attunet", "attention_unet", "aunet", "unet"):
        # smp has no classic attention-gate U-Net; SCSE attention in the decoder
        # is the standard drop-in that keeps the smp API (so Head B taps the
        # encoder identically). Swap here for the RescueNet attention-gate variant.
        return _try(lambda w: smp.Unet(encoder_name=encoder, encoder_weights=w, classes=classes,
                                       activation=None, decoder_attention_type="scse"))
    if arch == "segformer":
        enc = encoder if encoder.startswith("mit_") else "mit_b2"
        return _try(lambda w: smp.Segformer(encoder_name=enc, encoder_weights=w,
                                            classes=classes, activation=None))
    raise ValueError(f"unknown --arch '{arch}'")


class AnthropecoNet(nn.Module):
    def __init__(self, arch, n_damage=N_DAMAGE, n_macro=N_MACRO,
                 encoder="resnet50", weights="imagenet"):
        super().__init__()
        self.base = build_base(arch, n_damage, encoder, weights)
        deep_ch = self.base.encoder.out_channels[-1]   # deepest encoder feature channels
        self.macro_head = FrugalMacroHead(deep_ch, n_macro)

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = self.base.encoder(x)                   # list of feature maps (stable API)
        try:
            dec = self.base.decoder(feats)             # smp >= 0.4 (your 0.5.0): single list arg
        except TypeError:
            dec = self.base.decoder(*feats)            # smp <= 0.3 fallback: unpacked
        pred_damage = self.base.segmentation_head(dec)
        macro = self.macro_head(feats[-1])             # Head B on deepest feature (PSPNet: pre-PPM tap)
        pred_macro = F.interpolate(macro, size=(H, W), mode="bilinear", align_corners=False)
        # returning a dict of tensors is DataParallel-safe (gathered along batch dim)
        return {"pred_damage": pred_damage, "pred_macro": pred_macro}

    # ---- freezing helpers -------------------------------------------------
    def freeze_backbone_and_head_a(self):
        """Freeze the shared encoder AND Head A (decoder + seg head); train ONLY Head B.
        Usage: load a fully-trained checkpoint, call this, then build the optimizer
        from the params that still require grad (see filter in main())."""
        for p in self.base.parameters():
            p.requires_grad = False
        for p in self.macro_head.parameters():
            p.requires_grad = True

    def freeze_encoder_only(self):
        """Freeze just the shared encoder; keep BOTH heads trainable."""
        for p in self.base.encoder.parameters():
            p.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True


# ---------------------------------------------------------------------------
# Loss  (Head A: CE + Dice, Head B: CE)  and  combined objective
# ---------------------------------------------------------------------------
class MTLLoss(nn.Module):
    def __init__(self, damage_weight=None, macro_weight=0.5, use_dice=True, use_focal=False):
        super().__init__()
        self.ce_d = nn.CrossEntropyLoss(weight=damage_weight, ignore_index=IGNORE)
        self.ce_m = nn.CrossEntropyLoss(ignore_index=IGNORE)
        self.dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE) if use_dice else None
        # Focal down-weights easy pixels and focuses gradient on hard ones
        # (building boundaries, intact-vs-damaged) — helps the weak classes.
        self.focal = smp.losses.FocalLoss(mode="multiclass", ignore_index=IGNORE) if use_focal else None
        self.mw = macro_weight

    def forward(self, out, dmg, mac):
        ld = self.ce_d(out["pred_damage"], dmg)
        if self.dice is not None:
            ld = ld + self.dice(out["pred_damage"], dmg)
        if self.focal is not None:
            ld = ld + self.focal(out["pred_damage"], dmg)
        lm = self.ce_m(out["pred_macro"], mac)
        total = ld + self.mw * lm
        return total, ld.detach(), lm.detach()


# ---------------------------------------------------------------------------
# Metrics — confusion-matrix mIoU
# ---------------------------------------------------------------------------
class IoUMeter:
    def __init__(self, n):
        self.n = n
        self.cm = torch.zeros(n, n, dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits, target):
        pred = logits.argmax(1).view(-1)
        tgt = target.view(-1)
        k = (tgt >= 0) & (tgt < self.n)        # drops ignore=255
        idx = self.n * tgt[k] + pred[k]
        binc = torch.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)
        self.cm += binc.double().cpu()

    def iou(self):
        inter = self.cm.diag()
        union = self.cm.sum(0) + self.cm.sum(1) - inter
        iou = inter / union.clamp(min=1e-9)
        return iou, iou.mean().item()


# ---------------------------------------------------------------------------
# Optional automatic class weights (effective number of samples)
# ---------------------------------------------------------------------------
def compute_damage_weights(dataset, sample=400, scheme="median", clip=(0.5, 6.0), cache=None):
    """Class weights for Head A from a pixel-frequency pass over a subsample.

    IMPORTANT: the old effective-number scheme (beta=0.9999) silently collapses
    to ~1.0 for every class in the segmentation regime, because pixel counts are
    in the billions and 1 - beta^n saturates to 1. We instead use frequency-based
    balancing, which behaves correctly for pixel counts:
        median   : w_c = median(freq) / freq_c   (median-frequency balancing, standard for seg)
        inv_sqrt : w_c = 1 / sqrt(freq_c)
        inv_log  : w_c = 1 / log(1.02 + freq_c)   (gentle)
    Weights are clipped and normalised to mean 1 so the overall loss scale is stable.
    """
    if cache and Path(cache).exists():
        w = json.loads(Path(cache).read_text())
        return torch.tensor(w, dtype=torch.float32)
    counts = np.zeros(N_DAMAGE, dtype=np.float64)
    lut = build_lut(RAW_TO_DAMAGE).numpy()
    idxs = np.random.default_rng(0).choice(len(dataset.ids),
                                           size=min(sample, len(dataset.ids)), replace=False)
    for i in idxs:
        stem = dataset.ids[i]
        raw = np.array(Image.open(dataset.lbl_dir / f"{stem}.png"))
        if raw.ndim == 3:
            raw = raw[..., 0]
        d = lut[np.clip(raw, 0, 255)]
        binc = np.bincount(d[d != IGNORE].astype(np.int64), minlength=N_DAMAGE)[:N_DAMAGE]
        counts += binc
    counts = np.maximum(counts, 1.0)
    freq = counts / counts.sum()
    if scheme == "median":
        w = np.median(freq) / freq
    elif scheme == "inv_sqrt":
        w = 1.0 / np.sqrt(freq)
    else:  # inv_log
        w = 1.0 / np.log(1.02 + freq)
    w = np.clip(w, clip[0], clip[1])
    w = w / w.mean()
    if cache:
        Path(cache).write_text(json.dumps(w.tolist()))
    return torch.tensor(w, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Visual QA overlays
# ---------------------------------------------------------------------------
def colorize(mask_np, palette):
    out = np.zeros((*mask_np.shape, 3), dtype=np.uint8)
    valid = mask_np < len(palette)
    out[valid] = palette[mask_np[valid]]
    return out


@torch.no_grad()
def save_vis(model, loader, device, path, k=4):
    model.eval()
    images, dmg, _ = next(iter(loader))
    images = images.to(device)
    out = model(images)
    dmg_pred = out["pred_damage"].argmax(1).cpu().numpy()
    mac_pred = out["pred_macro"].argmax(1).cpu().numpy()

    mean = np.array(IMAGENET_MEAN); std = np.array(IMAGENET_STD)
    k = min(k, images.shape[0])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(k, 3, figsize=(11, 3.4 * k))
    if k == 1:
        ax = ax[None, :]
    for r in range(k):
        img = images[r].cpu().numpy().transpose(1, 2, 0) * std + mean
        ax[r, 0].imshow(np.clip(img, 0, 1)); ax[r, 0].set_title("input"); ax[r, 0].axis("off")
        ax[r, 1].imshow(colorize(dmg_pred[r], DAMAGE_COLORS)); ax[r, 1].set_title("Head A: damage"); ax[r, 1].axis("off")
        ax[r, 2].imshow(colorize(mac_pred[r], MACRO_COLORS)); ax[r, 2].set_title("Head B: macro"); ax[r, 2].axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------
# Train / validate
# ---------------------------------------------------------------------------
def load_history(path):
    """Reload metrics.csv on resume so curves continue seamlessly."""
    import csv
    if not Path(path).exists():
        return []
    hist = []
    with open(path) as f:
        for row in csv.DictReader(f):
            hist.append({k: (int(float(v)) if k == "epoch" else float(v))
                         for k, v in row.items()})
    return hist


def write_history_csv(history, path):
    import csv
    if not history:
        return
    keys = list(history[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in history:
            w.writerow(row)


def save_curves(history, out_dir, damage_names):
    """Regenerate loss / mIoU / per-class-IoU curves from the full history."""
    if len(history) < 1:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    ep = [h["epoch"] for h in history]
    col = lambda k: [h.get(k, float("nan")) for h in history]

    # 1) loss (total + A/B components, train vs val)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ep, col("train_loss"), "-o", ms=3, label="train total")
    ax.plot(ep, col("val_loss"), "-o", ms=3, label="val total")
    ax.plot(ep, col("train_loss_a"), "--", alpha=.6, label="train A (damage)")
    ax.plot(ep, col("val_loss_a"), "--", alpha=.6, label="val A (damage)")
    ax.plot(ep, col("train_loss_b"), ":", alpha=.6, label="train B (macro)")
    ax.plot(ep, col("val_loss_b"), ":", alpha=.6, label="val B (macro)")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title("Loss")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(Path(out_dir) / "curves_loss.png", dpi=120); plt.close(fig)

    # 2) mIoU (both heads, train vs val)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ep, col("train_miou_A"), "-o", ms=3, label="train Head-A mIoU")
    ax.plot(ep, col("val_miou_A"), "-o", ms=3, label="val Head-A mIoU")
    ax.plot(ep, col("train_miou_B"), "--s", ms=3, label="train Head-B mIoU")
    ax.plot(ep, col("val_miou_B"), "--s", ms=3, label="val Head-B mIoU")
    ax.set_xlabel("epoch"); ax.set_ylabel("mIoU"); ax.set_ylim(0, 1)
    ax.set_title("mean IoU"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(Path(out_dir) / "curves_miou.png", dpi=120); plt.close(fig)

    # 3) Head-A per-class IoU, one figure per split
    for split in ("val", "train"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for nm in damage_names:
            ax.plot(ep, col(f"{split}_iou_A_{nm}"), "-o", ms=2, label=nm)
        ax.set_xlabel("epoch"); ax.set_ylabel("IoU"); ax.set_ylim(0, 1)
        ax.set_title(f"Head-A per-class IoU ({split})")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / f"curves_iou_perclass_{split}.png", dpi=120); plt.close(fig)


def poly_lr(optimizer, base_lr, it, max_it, power=0.9):
    lr = base_lr * (1 - it / max(max_it, 1)) ** power
    for g in optimizer.param_groups:
        g["lr"] = lr
    return lr


def validate(model, loader, device, criterion):
    model.eval()
    md, mm = IoUMeter(N_DAMAGE), IoUMeter(N_MACRO)
    tot = tot_a = tot_b = 0.0
    nb = 0
    with torch.no_grad():
        for images, dmg, mac in loader:
            images = images.to(device, non_blocking=True)
            dmg = dmg.to(device, non_blocking=True)
            mac = mac.to(device, non_blocking=True)
            out = model(images)
            loss, la, lb = criterion(out, dmg, mac)
            tot += loss.item(); tot_a += la.item(); tot_b += lb.item(); nb += 1
            md.update(out["pred_damage"], dmg)     # meter keeps heavy ops on-device
            mm.update(out["pred_macro"], mac)
    d_iou, d_m = md.iou()
    m_iou, m_m = mm.iou()
    nb = max(1, nb)
    return d_iou, d_m, m_iou, m_m, tot / nb, tot_a / nb, tot_b / nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="root containing DATA/{train,val,test}")
    ap.add_argument("--arch", default="pspnet",
                    choices=["pspnet", "deeplabv3", "attunet", "segformer"])
    ap.add_argument("--encoder", default="resnet50",
                    help="smp encoder (segformer forces mit_b2 unless you pass mit_*)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--crop", type=int, default=736,
                    help="train crop (MUST be divisible by 32; 736 is the closest to 713)")
    ap.add_argument("--eval-size", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--macro-weight", type=float, default=0.5, help="lambda on Head B loss")
    ap.add_argument("--single-task", action="store_true",
                    help="MTL ablation: train Head A alone (Head B loss weight = 0)")
    ap.add_argument("--no-dice", action="store_true")
    ap.add_argument("--focal", action="store_true",
                    help="add focal loss to Head A (focuses on hard building/road pixels)")
    ap.add_argument("--auto-weights", action="store_true",
                    help="frequency-based class weights for Head A (fixes the weak classes)")
    ap.add_argument("--weight-scheme", default="median",
                    choices=["median", "inv_sqrt", "inv_log"],
                    help="class-weight scheme when --auto-weights is set")
    ap.add_argument("--val-every", type=int, default=1,
                    help="validate + log metrics every N epochs (use 2 for heavy archs to fit 24h)")
    ap.add_argument("--no-cudnn-benchmark", action="store_true",
                    help="disable cudnn.benchmark (try this if you hit 'unable to find an engine')")
    ap.add_argument("--single-gpu", action="store_true",
                    help="disable DataParallel and train on one GPU (avoids NCCL/replication errors)")
    ap.add_argument("--img-dirname", default="images")
    ap.add_argument("--lbl-dirname", default="labels")
    ap.add_argument("--out", default="./checkpoints/anthropeco_ablation")
    ap.add_argument("--vis-every", type=int, default=2)
    ap.add_argument("--resume", default="auto", help="'auto' | path | 'none'")
    ap.add_argument("--init-from", default=None, help="load weights from a full checkpoint (for Head-B-only)")
    ap.add_argument("--train-head-b-only", action="store_true",
                    help="freeze encoder + Head A, train only the frugal Head B")
    ap.add_argument("--limit", type=int, default=None, help="subset N images/split (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.crop % 32 != 0:
        raise SystemExit(f"--crop {args.crop} must be divisible by 32 (smp stride-32 encoders).")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = not args.no_cudnn_benchmark
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out) / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cfg] arch={args.arch} encoder={args.encoder} crop={args.crop} batch={args.batch} "
          f"epochs={args.epochs} out={out_dir}")

    # data
    tr = RescueNetMTL(args.data, "train", args.crop, args.eval_size, True,
                      args.img_dirname, args.lbl_dirname, args.limit)
    va = RescueNetMTL(args.data, "val", args.crop, args.eval_size, False,
                      args.img_dirname, args.lbl_dirname, args.limit)
    tr_loader = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                           pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    va_loader = DataLoader(va, batch_size=max(1, args.batch // 2), shuffle=False,
                           num_workers=args.workers, pin_memory=True,
                           persistent_workers=args.workers > 0)
    print(f"[data] train={len(tr)}  val={len(va)}")

    # class weights (optional) — median-frequency by default (fixes weak classes)
    dmg_w = None
    if args.auto_weights:
        dmg_w = compute_damage_weights(tr, scheme=args.weight_scheme,
                                       cache=str(out_dir / f"damage_weights_{args.weight_scheme}.json")).to(device)
        print(f"[data] Head-A class weights ({args.weight_scheme}): "
              + ", ".join(f"{n}:{w:.2f}" for n, w in zip(DAMAGE_NAMES, dmg_w.tolist())))

    # model
    weights = "imagenet"
    model = AnthropecoNet(args.arch, encoder=args.encoder, weights=weights)

    if args.init_from:
        sd = torch.load(args.init_from, map_location="cpu")
        sd = sd.get("model", sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[init] loaded {args.init_from} (missing={len(missing)} unexpected={len(unexpected)})")
    if args.train_head_b_only:
        model.freeze_backbone_and_head_a()
        print("[freeze] encoder + Head A frozen; training ONLY the frugal Head B")

    model = model.to(device)
    if device == "cuda" and torch.cuda.device_count() > 1 and not args.single_gpu:
        model = nn.DataParallel(model)
        print(f"[gpu] DataParallel over {torch.cuda.device_count()} GPUs")
    elif args.single_gpu:
        print("[gpu] single-GPU mode (DataParallel disabled) — avoids NCCL replication issues")

    mw = 0.0 if args.single_task else args.macro_weight
    if args.single_task:
        print("[ablation] SINGLE-TASK: Head B loss disabled (macro_weight=0) — Head A trained alone")
    criterion = MTLLoss(damage_weight=dmg_w, macro_weight=mw,
                        use_dice=not args.no_dice, use_focal=args.focal).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    # resume
    start_epoch, best = 0, -1.0
    last_ckpt = out_dir / f"last_{args.arch}.pth"
    resume_path = None
    if args.resume == "auto" and last_ckpt.exists():
        resume_path = last_ckpt
    elif args.resume not in ("auto", "none"):
        resume_path = Path(args.resume)
    if resume_path and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu")
        (model.module if hasattr(model, "module") else model).load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"] + 1
        best = ck.get("best", -1.0)
        print(f"[resume] from {resume_path} @ epoch {start_epoch} (best mIoU {best:.4f})")

    metrics_csv = out_dir / "metrics.csv"
    history = load_history(metrics_csv) if start_epoch > 0 else []
    if history:
        history = [h for h in history if h["epoch"] < start_epoch]   # drop any partial tail
        print(f"[metrics] resumed {len(history)} epochs of history from {metrics_csv}")

    max_it = args.epochs * max(1, len(tr_loader))
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        run = run_d = run_m = 0.0
        md_tr, mm_tr = IoUMeter(N_DAMAGE), IoUMeter(N_MACRO)   # train metrics (on random crops)
        for it, (images, dmg, mac) in enumerate(tr_loader):
            images = images.to(device, non_blocking=True)
            dmg = dmg.to(device, non_blocking=True)
            mac = mac.to(device, non_blocking=True)
            lr = poly_lr(optimizer, args.lr, epoch * len(tr_loader) + it, max_it)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                out = model(images)
                loss, ld, lm = criterion(out, dmg, mac)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            run += loss.item(); run_d += ld.item(); run_m += lm.item()
            md_tr.update(out["pred_damage"].detach(), dmg)      # accumulate train IoU
            mm_tr.update(out["pred_macro"].detach(), mac)
            if it % 50 == 0:
                print(f"  e{epoch} it{it}/{len(tr_loader)} lr{lr:.2e} "
                      f"loss{loss.item():.3f} (A{ld.item():.3f} B{lm.item():.3f})")

        n = max(1, len(tr_loader))
        tr_d_iou, tr_d_m = md_tr.iou()
        tr_m_iou, tr_m_m = mm_tr.iou()

        core = model.module if hasattr(model, "module") else model
        do_val = (epoch % args.val_every == 0) or (epoch == args.epochs - 1)

        if do_val:
            d_iou, d_m, m_iou, m_m, v_loss, v_la, v_lb = validate(model, va_loader, device, criterion)
            print(f"[epoch {epoch}] {time.time()-t0:.0f}s  "
                  f"train loss {run/n:.3f} / val loss {v_loss:.3f}  "
                  f"|  Head-A mIoU  train {tr_d_m:.4f}  val {d_m:.4f}  "
                  f"|  Head-B mIoU  train {tr_m_m:.4f}  val {m_m:.4f}", flush=True)
            print("   val Head-A per-class IoU: " +
                  ", ".join(f"{nm}:{v:.3f}" for nm, v in zip(DAMAGE_NAMES, d_iou.tolist())), flush=True)

            # ---- record + persist metrics, regenerate curves ----------------
            row = {"epoch": epoch, "lr": lr,
                   "train_loss": run / n, "train_loss_a": run_d / n, "train_loss_b": run_m / n,
                   "val_loss": v_loss, "val_loss_a": v_la, "val_loss_b": v_lb,
                   "train_miou_A": tr_d_m, "val_miou_A": d_m,
                   "train_miou_B": tr_m_m, "val_miou_B": m_m}
            for nm, tv, vv in zip(DAMAGE_NAMES, tr_d_iou.tolist(), d_iou.tolist()):
                row[f"train_iou_A_{nm}"] = tv
                row[f"val_iou_A_{nm}"] = vv
            history.append(row)
            write_history_csv(history, metrics_csv)
            save_curves(history, out_dir, DAMAGE_NAMES)

            if d_m > best:
                best = d_m
                torch.save({"model": core.state_dict(), "opt": optimizer.state_dict(),
                            "scaler": scaler.state_dict(), "epoch": epoch, "best": best,
                            "arch": args.arch}, out_dir / f"best_{args.arch}.pth")
                print(f"   * new best Head-A mIoU {best:.4f} -> best_{args.arch}.pth", flush=True)
        else:
            print(f"[epoch {epoch}] {time.time()-t0:.0f}s  train loss {run/n:.3f} "
                  f"(val skipped; --val-every {args.val_every})", flush=True)

        # always save 'last' so resume works even on non-validated epochs
        torch.save({"model": core.state_dict(), "opt": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best,
                    "arch": args.arch}, last_ckpt)

        if args.vis_every and do_val and epoch % args.vis_every == 0:
            save_vis(model, va_loader, device, out_dir / f"vis_e{epoch:03d}.png")

    print(f"[done] best Head-A mIoU {best:.4f}")


if __name__ == "__main__":
    main()
