#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
anthropeco_gridder.py
=====================
FINAL STAGE — fuse the segmentation model (Anthropeco-Net) with the ecological
patch classifier into a single ecological-damage readout.

Per image:
  1. Run the trained segmentation model -> pred_damage (Head A, 6 cls) +
     pred_macro (Head B, natural/anthropogenic).
  2. Gate NATURAL regions: a pixel is eligible if Head-B says natural OR Head-A
     says water (the OR catches floodwater that Head B may call anthropogenic,
     e.g. flooded streets). Context per pixel comes from Head A:
        water pixels      -> context 'water'      (valid eco: clean_river/debris_water/flood_water)
        background pixels -> context 'background'  (valid eco: debris/flood_water)
        tree pixels       -> skipped (no eco reclassification)
  3. Tile eligible regions into patches AT NATIVE RESOLUTION (matches how the
     classifier was trained), classify, apply the context mask + confidence
     floor, and paint the eco class onto a patch-resolution ECOLOGICAL MAP.
  4. Extended EEDI: floodwater + debris-water = "disturbed natural". Report
        EEDI-D  (damage on natural)      = |Natural ∩ dilate(Damage,r)| / |Natural|
        EEDI-F  (disturbed natural)      = |disturbed natural| / |Natural|
        EEDI    (combined)               = |Natural ∩ (dilate(Damage,r) ∪ disturbed)| / |Natural|

Outputs per run: eco_map overlays, eedi_grid.csv (+ GT-based EEDI-D), summary json.

python anthropeco_gridder_tur.py --data ./rescue --split test --arch segformer --encoder mit_b2 \
      --seg-ckpt checkpoints/anthropeco2/segformer/best_segformer.pth --cls-ckpt ckpt/eco_cls2/best.pth \
      --turbidity-ckpt ckpt/turbidity/best.pth --turbidity-mode with \
      --out grid_tur/segformer --gate-mode dilated --min-area 200 --n-overlays 150
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tv
from PIL import Image

from anthropeco_train import (
    AnthropecoNet, RescueNetMTL, build_lut, resolve_image, build_eval_tf,
    DAMAGE_NAMES, MACRO_NAMES, DAMAGE_COLORS, MACRO_COLORS,
    IGNORE, RAW_TO_DAMAGE, RAW_TO_MACRO, IMAGENET_MEAN, IMAGENET_STD,
)
from anthropeco_eval import predict_probs

Image.MAX_IMAGE_PIXELS = None

# Head-A class indices
WATER_IDX = DAMAGE_NAMES.index("water")
BG_IDX = DAMAGE_NAMES.index("background")
TREE_IDX = DAMAGE_NAMES.index("tree")
DAMAGED_IDX = DAMAGE_NAMES.index("building-damaged")

# Eco classifier classes + gating (loaded/confirmed from the checkpoint)
ECO_CLASSES = ["clean_river", "debris_water", "flood_water", "debris"]
VALID_BY_CONTEXT = {"water": ["clean_river", "debris_water", "flood_water"],
                    "background": ["debris", "flood_water"], "tree": []}
DISTURBED = {"debris_water", "flood_water", "debris"}   # eco classes = disturbed natural
# eco map paint ids: 0 undisturbed-natural, then +1 per eco class, 255 = not natural
ECO_MAP_IDS = {"undisturbed": 0, "clean_river": 1, "debris_water": 2,
               "flood_water": 3, "debris": 4}
ECO_MAP_COLORS = np.array([[34, 139, 34],   # 0 undisturbed natural -> green
                           [46, 120, 210],  # 1 clean_river -> blue
                           [140, 90, 40],   # 2 debris_water -> brown
                           [200, 40, 140],  # 3 flood_water -> magenta
                           [150, 150, 30]], dtype=np.uint8)  # 4 debris -> olive


# ---------------------------------------------------------------------------
class EcoClassifier(nn.Module):
    def __init__(self, n_cls=4, pretrained=False):
        super().__init__()
        self.backbone = tv.models.resnet18(weights=None)
        feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.cls_head = nn.Linear(feat, n_cls)

    def forward(self, x):
        return self.cls_head(self.backbone(x))


def load_classifier(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu")
    m = EcoClassifier(n_cls=len(ck.get("classes", ECO_CLASSES)))
    # keep only backbone + cls_head weights (drop domain head if present)
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("dom_head")}
    m.load_state_dict(sd, strict=False)
    m.eval().to(device)
    img_size = ck.get("img_size", 160)
    classes = ck.get("classes", ECO_CLASSES)
    vbc = ck.get("valid_by_context", VALID_BY_CONTEXT)
    print(f"[cls] loaded {ckpt_path} | classes={classes} img_size={img_size}")
    return m, classes, img_size, vbc


def dilate(mask, r):
    if r <= 0:
        return mask
    return F.max_pool2d(mask, kernel_size=2 * r + 1, stride=1, padding=r)


# ---------------------------------------------------------------------------
@torch.no_grad()
def process_image(seg, cls, classes, img_size, vbc, rgb_native, x_seg, device,
                  patch, stride, conf, gate_mode, water_buffer, do_eco=True):
    """Return eco_map (native-res int, ids per ECO_MAP_IDS, 255=not-natural),
    plus damage / natural / water masks at native res.

    Per-pixel SOFT VOTING: overlapping patches accumulate class probabilities per
    pixel; the decision (context mask + confidence + argmax) is made per pixel at
    the end. This removes the hard patch-block grid artifact.

    gate_mode controls where flood_water may be assigned:
      strict  -> only where Head A predicts water
      dilated -> water, or background within water_buffer px of water (recommended)
      loose   -> water or background anywhere (old behaviour)
    """
    from scipy import ndimage
    dmg_prob, mac_prob = predict_probs(seg, x_seg, tta=False)
    Hn, Wn = rgb_native.shape[:2]
    a = F.interpolate(dmg_prob, size=(Hn, Wn), mode="bilinear", align_corners=False).argmax(1)[0]
    b = F.interpolate(mac_prob, size=(Hn, Wn), mode="bilinear", align_corners=False).argmax(1)[0]
    a = a.cpu().numpy(); b = b.cpu().numpy()

    is_water = (a == WATER_IDX)
    is_bg = (a == BG_IDX)
    natural_pix = (b == 0) | is_water
    eligible = natural_pix & (a != TREE_IDX)

    if not do_eco:                                                  # segmentation only (turbidity-alone)
        eco_map = np.full((Hn, Wn), 255, dtype=np.uint8)
        eco_map[natural_pix] = ECO_MAP_IDS["undisturbed"]
        return eco_map, (a == DAMAGED_IDX), natural_pix, a, b, is_water

    cls_idx = {c: i for i, c in enumerate(classes)}
    n_eco = len(classes)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)

    # accumulate per-pixel classifier probabilities over eligible pixels
    prob_accum = np.zeros((n_eco, Hn, Wn), np.float32)
    count = np.zeros((Hn, Wn), np.float32)

    ys = list(range(0, max(1, Hn - patch + 1), stride))
    xs = list(range(0, max(1, Wn - patch + 1), stride))
    if ys and ys[-1] != Hn - patch:
        ys.append(max(0, Hn - patch))
    if xs and xs[-1] != Wn - patch:
        xs.append(max(0, Wn - patch))

    batch, coords = [], []

    def flush():
        if not batch:
            return
        xb = torch.stack(batch).to(device)
        xb = F.interpolate(xb, size=(img_size, img_size), mode="bilinear", align_corners=False)
        xb = (xb - mean) / std
        probs = F.softmax(cls(xb), 1).cpu().numpy()                 # [B, n_eco]
        for (yy, xx), pr in zip(coords, probs):
            se = eligible[yy:yy + patch, xx:xx + patch].astype(np.float32)
            prob_accum[:, yy:yy + patch, xx:xx + patch] += pr[:, None, None] * se[None]
            count[yy:yy + patch, xx:xx + patch] += se
        batch.clear(); coords.clear()

    for yy in ys:
        for xx in xs:
            if eligible[yy:yy + patch, xx:xx + patch].mean() < 0.5:
                continue
            crop = rgb_native[yy:yy + patch, xx:xx + patch]
            batch.append(torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0)
            coords.append((yy, xx))
            if len(batch) >= 64:
                flush()
    flush()

    avg = prob_accum / np.maximum(count, 1e-6)[None]                # [n_eco,H,W]
    eco_map = np.full((Hn, Wn), 255, dtype=np.uint8)
    eco_map[natural_pix] = ECO_MAP_IDS["undisturbed"]

    # extended-water region for the 'dilated' flood gate
    if gate_mode == "dilated" and water_buffer > 0:
        ext_water = ndimage.binary_dilation(is_water, iterations=water_buffer)
    else:
        ext_water = is_water

    id_of = np.array([ECO_MAP_IDS[classes[c]] for c in range(n_eco)])

    def paint(pix_mask, valid_names):
        valid_idx = [cls_idx[c] for c in valid_names if c in cls_idx]
        idxs = np.where(pix_mask.ravel())[0]
        if len(idxs) == 0 or not valid_idx:
            return
        sub = avg.reshape(n_eco, -1)[np.ix_(valid_idx, idxs)]       # [V, N]
        s = sub.sum(0)
        subn = sub / np.maximum(s, 1e-9)
        j = subn.argmax(0)
        conf_val = subn.max(0)
        chosen = id_of[np.array(valid_idx)[j]]
        accept = (s > 0) & (conf_val >= conf)
        flat = eco_map.reshape(-1)
        flat[idxs[accept]] = chosen[accept]

    water_valid = vbc.get("water", [])
    bg_valid = list(vbc.get("background", []))
    bg_no_flood = [c for c in bg_valid if c != "flood_water"]

    paint(is_water, water_valid)                                    # water pixels
    if gate_mode == "loose":
        paint(is_bg, bg_valid)                                      # flood allowed anywhere in bg
    elif gate_mode == "strict":
        paint(is_bg, bg_no_flood)                                   # no flood in bg
    else:  # dilated: flood only in bg near water
        paint(is_bg & ext_water, bg_valid)
        paint(is_bg & ~ext_water, bg_no_flood)

    damage_native = (a == DAMAGED_IDX)
    return eco_map, damage_native, natural_pix, a, b, is_water


def postprocess_eco_map(eco_map, is_water, water_buffer=30, min_area=200, do_morph=True):
    """Clean the ecological map: water-connectivity filter for flood, small-blob
    removal, and morphological open/close. Operates in place; returns eco_map."""
    from scipy import ndimage
    UND = ECO_MAP_IDS["undisturbed"]
    disturbed_ids = [ECO_MAP_IDS[c] for c in DISTURBED]
    flood_id = ECO_MAP_IDS["flood_water"]

    # 1) flood must connect to (or sit near) a real Head-A water body
    flood = eco_map == flood_id
    if flood.any():
        ext_water = ndimage.binary_dilation(is_water, iterations=water_buffer) if water_buffer > 0 else is_water
        lbl, n = ndimage.label(flood)
        for c in range(1, n + 1):
            m = lbl == c
            if not (m & ext_water).any():
                eco_map[m] = UND                                   # dry-land flood -> drop

    # 2) remove tiny disturbed blobs (isolated single-patch false positives)
    if min_area > 0:
        for did in disturbed_ids:
            m = eco_map == did
            if not m.any():
                continue
            lbl, n = ndimage.label(m)
            for c in range(1, n + 1):
                comp = lbl == c
                if comp.sum() < min_area:
                    eco_map[comp] = UND

    # 3) morphological open (despeckle) then close (fill pinholes)
    if do_morph:
        for did in disturbed_ids:
            m = eco_map == did
            if not m.any():
                continue
            opened = ndimage.binary_opening(m, iterations=1)
            closed = ndimage.binary_closing(opened, iterations=1)
            eco_map[m & ~opened] = UND                              # specks removed
            eco_map[~m & closed & (eco_map == UND)] = did          # holes filled (into natural only)
    return eco_map


def eedi_family(eco_map, damage_native, natural_pix, radius, device):
    """Compute EEDI-D, EEDI-F, combined — all on GPU."""
    nat = torch.from_numpy(natural_pix.astype(np.float32))[None, None].to(device)
    dmg = torch.from_numpy(damage_native.astype(np.float32))[None, None].to(device)
    disturbed_np = np.isin(eco_map, [ECO_MAP_IDS[c] for c in DISTURBED])
    dist = torch.from_numpy(disturbed_np.astype(np.float32))[None, None].to(device)

    denom = nat.sum().clamp(min=1e-7)
    dmg_buf = dilate(dmg, radius)
    eedi_d = ((dmg_buf * nat).sum() / denom).item()
    eedi_f = (dist.sum() / denom).item()                       # disturbed natural fraction
    combined_mask = ((dmg_buf + dist) > 0).float() * nat
    eedi_c = (combined_mask.sum() / denom).item()
    if nat.sum() < 1:
        eedi_d = eedi_f = eedi_c = 0.0
    return eedi_d, eedi_f, eedi_c


def colorize_eco(eco_map):
    out = np.zeros((*eco_map.shape, 3), dtype=np.uint8)
    for i in range(len(ECO_MAP_COLORS)):
        out[eco_map == i] = ECO_MAP_COLORS[i]
    return out                                                  # 255 stays black (not natural)


ECO_MAP_LABELS = ["undisturbed natural", "clean_river", "debris_water", "flood_water", "debris"]


def overlay_classmap(rgb, class_map, palette, alpha=0.5, only_ids=None):
    """Blend palette colours over rgb for each class id present in class_map."""
    out = rgb.astype(np.float32).copy()
    for cid in range(len(palette)):
        if only_ids is not None and cid not in only_ids:
            continue
        m = class_map == cid
        if m.any():
            out[m] = (1 - alpha) * out[m] + alpha * palette[cid].astype(np.float32)
    return out.clip(0, 255).astype(np.uint8)


def make_legend_handles(palette, labels):
    from matplotlib.patches import Patch
    return [Patch(facecolor=palette[i] / 255.0, edgecolor="k", linewidth=0.3, label=labels[i])
            for i in range(len(labels))]


def generate_legend(out_dir):
    """Standalone legend image for all three colour schemes (Head A / Head B / eco map)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sections = [("Head A — damage (6 classes)", DAMAGE_COLORS, DAMAGE_NAMES),
                ("Head B — macro (natural/anthropogenic)", MACRO_COLORS, MACRO_NAMES),
                ("Ecological map (natural zones)", ECO_MAP_COLORS, ECO_MAP_LABELS)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (title, pal, names) in zip(axes, sections):
        ax.set_title(title, fontsize=10); ax.axis("off")
        ax.set_xlim(0, 1); ax.set_ylim(0, len(names)); ax.invert_yaxis()
        for i, nm in enumerate(names):
            ax.add_patch(plt.Rectangle((0.02, i + 0.12), 0.16, 0.72, color=pal[i] / 255.0))
            ax.text(0.22, i + 0.5, nm, va="center", fontsize=9)
    plt.tight_layout()
    p = Path(out_dir) / "legend.png"
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"[legend] wrote {p}")
    return p


# ===== TURBIDITY (optional, EXPLORATORY: lab-trained model applied to aerial water) =====
# Sequential palette, low -> high turbidity (clear blue -> muddy brown).
TURBIDITY_COLORS = np.array([[150, 205, 235], [120, 175, 165], [160, 165, 110],
                             [165, 120, 70], [110, 70, 40]], dtype=np.uint8)


class TurbidityNet(nn.Module):
    def __init__(self, n_cls, backbone="resnet18"):
        super().__init__()
        if backbone == "efficientnet_b0":
            self.backbone = tv.models.efficientnet_b0(weights=None)
            feat = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        else:
            self.backbone = tv.models.resnet18(weights=None)
            feat = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        self.head = nn.Linear(feat, n_cls)

    def forward(self, x):
        return self.head(self.backbone(x))


def load_turbidity(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu")
    classes = ck.get("classes", [f"level{i}" for i in range(5)])
    m = TurbidityNet(len(classes), ck.get("backbone", "resnet18"))
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    if missing or unexpected:
        print(f"[turb][warn] {len(missing)} missing / {len(unexpected)} unexpected keys — "
              "architecture may not match the checkpoint")
    m.eval().to(device)
    print(f"[turb] loaded {ckpt_path} | levels={classes} img_size={ck.get('img_size', 224)}")
    return m, classes, ck.get("img_size", 224)


@torch.no_grad()
def compute_turbidity(a_map, rgb_native, model, turb_classes, img_size, patch, stride, conf, device):
    """Score turbidity on Head-A WATER pixels via soft-voting patch classification.
    Returns turb_map: 0..n-1 on scored water, 255 elsewhere (incl. unscored water)."""
    Hn, Wn = rgb_native.shape[:2]
    is_water = (a_map == WATER_IDX)
    n_t = len(turb_classes)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    prob = np.zeros((n_t, Hn, Wn), np.float32); count = np.zeros((Hn, Wn), np.float32)

    ys = list(range(0, max(1, Hn - patch + 1), stride))
    xs = list(range(0, max(1, Wn - patch + 1), stride))
    if ys and ys[-1] != Hn - patch:
        ys.append(max(0, Hn - patch))
    if xs and xs[-1] != Wn - patch:
        xs.append(max(0, Wn - patch))
    batch, coords = [], []

    def flush():
        if not batch:
            return
        xb = torch.stack(batch).to(device)
        xb = F.interpolate(xb, size=(img_size, img_size), mode="bilinear", align_corners=False)
        xb = (xb - mean) / std
        pr = F.softmax(model(xb), 1).cpu().numpy()
        for (yy, xx), p in zip(coords, pr):
            sw = is_water[yy:yy + patch, xx:xx + patch].astype(np.float32)
            prob[:, yy:yy + patch, xx:xx + patch] += p[:, None, None] * sw[None]
            count[yy:yy + patch, xx:xx + patch] += sw
        batch.clear(); coords.clear()

    for yy in ys:
        for xx in xs:
            if is_water[yy:yy + patch, xx:xx + patch].mean() < 0.5:
                continue
            crop = rgb_native[yy:yy + patch, xx:xx + patch]
            batch.append(torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0)
            coords.append((yy, xx))
            if len(batch) >= 64:
                flush()
    flush()

    avg = prob / np.maximum(count, 1e-6)[None]
    turb_map = np.full((Hn, Wn), 255, dtype=np.uint8)
    idxs = np.where(is_water.ravel())[0]
    if len(idxs):
        sub = avg.reshape(n_t, -1)[:, idxs]; s = sub.sum(0); subn = sub / np.maximum(s, 1e-9)
        j = subn.argmax(0); cv = subn.max(0); acc = (s > 0) & (cv >= conf)
        flat = turb_map.reshape(-1); flat[idxs[acc]] = j[acc].astype(np.uint8)
    return turb_map, is_water


def save_turbidity_overlay(rgb, turb_map, turb_classes, path, alpha=0.55):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    canvas = rgb.astype(np.float32).copy()
    for lvl in range(len(TURBIDITY_COLORS)):
        m = turb_map == lvl
        canvas[m] = (1 - alpha) * canvas[m] + alpha * TURBIDITY_COLORS[lvl].astype(np.float32)
    canvas = canvas.clip(0, 255).astype(np.uint8)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].imshow(rgb); ax[0].set_title("original"); ax[0].axis("off")
    ax[1].imshow(canvas); ax[1].set_title("water turbidity (exploratory)"); ax[1].axis("off")
    ax[1].legend(handles=make_legend_handles(TURBIDITY_COLORS, turb_classes),
                 fontsize=6, loc="lower right", framealpha=0.7)
    plt.tight_layout(); plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--arch", required=True,
                    choices=["pspnet", "deeplabv3", "attunet", "segformer"])
    ap.add_argument("--encoder", default="resnet50")
    ap.add_argument("--seg-ckpt", required=True)
    ap.add_argument("--cls-ckpt", required=True)
    ap.add_argument("--turbidity-ckpt", default=None, help="optional turbidity classifier checkpoint")
    ap.add_argument("--turbidity-mode", default="off", choices=["off", "with", "alone"],
                    help="off=eco only; with=eco + turbidity; alone=turbidity only (skip eco classifier)")
    ap.add_argument("--eval-size", type=int, default=1024)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--stride", type=int, default=64, help="patch stride (<patch enables soft voting)")
    ap.add_argument("--conf", type=float, default=0.5, help="confidence floor after context mask")
    ap.add_argument("--gate-mode", default="dilated", choices=["strict", "dilated", "loose"],
                    help="where flood_water may be assigned (strict=water only; dilated=water+buffer)")
    ap.add_argument("--water-buffer", type=int, default=30,
                    help="dilation (native px) of Head-A water for the flood gate & connectivity filter")
    ap.add_argument("--min-area", type=int, default=200, help="drop disturbed blobs smaller than this (px)")
    ap.add_argument("--no-postprocess", action="store_true", help="disable eco-map cleanup")
    ap.add_argument("--radius", type=int, default=20, help="EEDI-D dilation radius (native px)")
    ap.add_argument("--img-dirname", default="images")
    ap.add_argument("--lbl-dirname", default="labels")
    ap.add_argument("--n-overlays", type=int, default=16)
    ap.add_argument("--out", default="./grid")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); (out / "overlays").mkdir(parents=True, exist_ok=True)

    seg = AnthropecoNet(args.arch, encoder=args.encoder, weights=None).to(device)
    sck = torch.load(args.seg_ckpt, map_location="cpu")
    seg.load_state_dict(sck.get("model", sck), strict=False)
    seg.eval()
    print(f"[seg] loaded {args.seg_ckpt}")
    cls, classes, img_size, vbc = load_classifier(args.cls_ckpt, device)

    # turbidity mode: off = eco only | with = eco + turbidity | alone = turbidity only
    run_eco = args.turbidity_mode in ("off", "with")
    run_turb = args.turbidity_mode in ("with", "alone")
    turb_model = turb_classes = turb_img = None
    if run_turb:
        if not args.turbidity_ckpt:
            raise SystemExit("--turbidity-mode with/alone requires --turbidity-ckpt")
        turb_model, turb_classes, turb_img = load_turbidity(args.turbidity_ckpt, device)
        print(f"[turbidity] mode={args.turbidity_mode}, {len(turb_classes)} levels "
              f"(EXPLORATORY: lab-trained model applied to aerial water)")

    ds = RescueNetMTL(args.data, args.split, crop=args.eval_size, eval_size=args.eval_size,
                      train=False, img_dirname=args.img_dirname, lbl_dirname=args.lbl_dirname)
    tf = build_eval_tf(args.eval_size)
    gt_lut = build_lut(RAW_TO_DAMAGE)      # for GT damage (EEDI-D ground truth)
    gt_mac = build_lut(RAW_TO_MACRO)
    print(f"[data] {len(ds.ids)} images")
    generate_legend(out)                       # standalone legend for all three colour schemes

    rows = []
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    handA = make_legend_handles(DAMAGE_COLORS, DAMAGE_NAMES)
    handB = make_legend_handles(MACRO_COLORS, MACRO_NAMES)
    handE = make_legend_handles(ECO_MAP_COLORS, ECO_MAP_LABELS)

    for k, stem in enumerate(ds.ids):
        rgb = np.array(Image.open(resolve_image(ds.img_dir, stem)).convert("RGB"))
        x_seg = tf(image=rgb, mask=np.zeros(rgb.shape[:2], np.uint8))["image"].unsqueeze(0).to(device)
        eco_map, dmg_nat, nat_pix, a_map, b_map, water_map = process_image(
            seg, cls, classes, img_size, vbc, rgb, x_seg, device,
            args.patch, args.stride, args.conf, args.gate_mode, args.water_buffer, do_eco=run_eco)
        if run_eco and not args.no_postprocess:
            eco_map = postprocess_eco_map(eco_map, water_map, water_buffer=args.water_buffer,
                                          min_area=args.min_area, do_morph=True)
        eedi_d, eedi_f, eedi_c = eedi_family(eco_map, dmg_nat, nat_pix, args.radius, device)

        row = {"filename": stem, "eedi_damage": eedi_d}
        if run_eco:
            natN = max(int(nat_pix.sum()), 1)
            cov = {c: float(np.isin(eco_map, [ECO_MAP_IDS[c]]).sum()) / natN
                   for c in ["clean_river", "debris_water", "flood_water", "debris"]}
            row.update({"eedi_flood_disturbed": eedi_f, "eedi_combined": eedi_c,
                        **{f"cov_{c}": v for c, v in cov.items()}})

        turb_map = None
        if run_turb:
            turb_map, _ = compute_turbidity(a_map, rgb, turb_model, turb_classes, turb_img,
                                            args.patch, args.stride, args.conf, device)
            scored = turb_map[turb_map != 255]
            waterN = max(int((a_map == WATER_IDX).sum()), 1)
            row["turb_mean_level"] = float(scored.mean()) if scored.size else 0.0
            for lvl in range(len(turb_classes)):
                row[f"turb_lvl{lvl}_frac"] = float((turb_map == lvl).sum()) / waterN
        rows.append(row)

        if run_eco and k < args.n_overlays:
            # panel 1: original
            # panel 2: Head A (damage) overlay
            # panel 3: Head B (natural/anthropogenic) overlay
            # panel 4: Head A overlay on built areas + eco grid on natural areas
            panelA = overlay_classmap(rgb, a_map, DAMAGE_COLORS, 0.5)
            panelB = overlay_classmap(rgb, b_map, MACRO_COLORS, 0.5)
            eco_rgb = colorize_eco(eco_map)
            p4 = overlay_classmap(rgb, a_map, DAMAGE_COLORS, 0.5).astype(np.float32)
            nat = eco_map != 255
            p4[nat] = 0.45 * rgb[nat] + 0.55 * eco_rgb[nat]
            panel4 = p4.clip(0, 255).astype(np.uint8)

            fig, ax = plt.subplots(2, 2, figsize=(15, 12))
            ax[0, 0].imshow(rgb); ax[0, 0].set_title(f"{stem} — original"); ax[0, 0].axis("off")
            ax[0, 1].imshow(panelA); ax[0, 1].set_title("Head A — damage"); ax[0, 1].axis("off")
            ax[0, 1].legend(handles=handA, fontsize=6, loc="lower right", framealpha=0.7, ncol=2)
            ax[1, 0].imshow(panelB); ax[1, 0].set_title("Head B — natural / anthropogenic"); ax[1, 0].axis("off")
            ax[1, 0].legend(handles=handB, fontsize=7, loc="lower right", framealpha=0.7)
            ax[1, 1].imshow(panel4)
            ax[1, 1].set_title(f"Head A + ecological grid\nEEDI-D {eedi_d:.3f} · disturbed {eedi_f:.3f} · combined {eedi_c:.3f}")
            ax[1, 1].axis("off")
            ax[1, 1].legend(handles=handE, fontsize=6, loc="lower right", framealpha=0.7)
            plt.tight_layout(); plt.savefig(out / "overlays" / f"{stem}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)
        if run_turb and turb_map is not None and k < args.n_overlays:
            save_turbidity_overlay(rgb, turb_map, turb_classes,
                                   out / "overlays" / f"{stem}_turbidity.png")
        if (k + 1) % 25 == 0:
            print(f"  {k+1}/{len(ds.ids)}", flush=True)

    with open(out / "eedi_grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    def col(k): return np.array([r[k] for r in rows])
    summary = {"n": len(rows), "arch": args.arch, "conf": args.conf, "radius_px": args.radius,
               "turbidity_mode": args.turbidity_mode,
               "eedi_damage_mean": float(col("eedi_damage").mean())}
    print("\n===== ecological summary =====")
    print(f"EEDI-D (damage on natural)      mean {summary['eedi_damage_mean']:.4f}")
    if run_eco:
        summary["eedi_flood_disturbed_mean"] = float(col("eedi_flood_disturbed").mean())
        summary["eedi_combined_mean"] = float(col("eedi_combined").mean())
        summary["coverage_mean"] = {c: float(col(f"cov_{c}").mean())
                                    for c in ["clean_river", "debris_water", "flood_water", "debris"]}
        print(f"EEDI-F (disturbed natural)      mean {summary['eedi_flood_disturbed_mean']:.4f}")
        print(f"EEDI   (combined)               mean {summary['eedi_combined_mean']:.4f}")
        print(f"natural coverage by eco class:  {summary['coverage_mean']}")
    if run_turb:
        summary["turbidity_mean_level"] = float(col("turb_mean_level").mean())
        summary["turbidity_level_fraction"] = {
            turb_classes[l]: float(col(f"turb_lvl{l}_frac").mean()) for l in range(len(turb_classes))}
        print(f"turbidity mean level (EXPLORATORY): {summary['turbidity_mean_level']:.3f}")
        print(f"water fraction by turbidity level:  {summary['turbidity_level_fraction']}")
    (out / "eedi_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[done] {out}/eedi_grid.csv, eedi_summary.json, overlays/")


if __name__ == "__main__":
    main()