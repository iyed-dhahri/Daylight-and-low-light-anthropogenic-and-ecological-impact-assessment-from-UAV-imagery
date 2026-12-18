#!/usr/bin/env python
"""Final qualitative figures (results/final/figs/), fixed selection, no hand-picking.

Scene rule: per-image Head B gain = mIoU_B(Ours) - mIoU_B(none) over all 900 night test images (night_synt +
night_kind), per-image mIoU = mean IoU over classes with non-zero union in that image (results/final/cms_*.npz).
The images at the 25th / 50th / 75th percentile of the gain (sorted index round(q*(n-1)), stable sort) give
the three scene ids; every figure uses these ids, in the night style each figure asks for.

Display: every panel is shown in the square 1024x1024 evaluation geometry Block B works in (non-square images
are resized to it), then resized to the panel's pixel size. Overlays: 50 % blend with the repo palettes
(pipeline_lib / anthropeco_gridder_tur overlay_classmap; Head A DAMAGE_COLORS, Head B MACRO_COLORS, ecological
ECO_MAP_COLORS, turbidity TURBIDITY_COLORS); 255 (ignore / not scored) left bare. Each mask is drawn on the image
the network saw (GT on the day image). Head A / Head B: evaluation resolution (1024). Ecological map and
turbidity: pipeline_lib.BlockB.masks (gridder defaults) at the input's native resolution.
External rows of Fig. D (FloodNet 11483, FAS 1011) have no night version: one is rendered with the training
darkening generator (darken.py), seed 0, on the image resized to 1024x1024.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ENH_DIR = HERE.parent / "enhancer"
sys.path.insert(0, str(ENH_DIR))
import common as C  # noqa: E402
import evalcore as E  # noqa: E402
from classifier import luma256  # noqa: E402
from darken import darken  # noqa: E402
from enhancer import DCENet, ZeroDCEOfficial  # noqa: E402
from anthropeco_train import DAMAGE_COLORS, DAMAGE_NAMES, MACRO_COLORS, MACRO_NAMES  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = HERE / "results" / "final" / "figs"
FINAL = HERE / "results" / "final"
TAU = 84
SEGX = Path(os.environ.get("TETCI_EXTERNAL", HERE.parents[1] / "DATA_EXTERNAL"))   # FloodNet / FAS root (README)
EXTERNAL = {"FloodNet 11483": SEGX / "floodnet" / "test" / "images" / "11483.jpg",
            "FAS 1011": SEGX / "data_flood" / "Image" / "1011.jpg"}
GEOM = 1024
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "pdf.fonttype": 42})


def per_image_miou(cms):
    inter = np.diagonal(cms, axis1=-2, axis2=-1)
    union = cms.sum(-1) + cms.sum(-2) - inter
    return np.nanmean(np.where(union > 0, inter / np.maximum(union, 1), np.nan), -1)


def select_scenes():
    rows = []
    for s in ("night_synt", "night_kind"):
        R = np.load(FINAL / f"cms_{s}.npz")
        g = per_image_miou(R["enh__B"]) - per_image_miou(R["none__B"])
        rows += [(str(i), s, float(x)) for i, x in zip(R["ids"], g)]
    order = sorted(range(len(rows)), key=lambda k: rows[k][2])           # stable
    picks = []
    for q in (0.25, 0.5, 0.75):
        sid, s, gain = rows[order[round(q * (len(rows) - 1))]]
        picks.append({"q": q, "id": sid, "selected_from": s, "gain_headB": gain})
    return picks, len(rows)


def sq(img, interp=cv2.INTER_AREA):
    return img if img.shape[:2] == (GEOM, GEOM) else cv2.resize(img, (GEOM, GEOM), interpolation=interp)


def sqm(mask):
    return sq(mask.astype(np.uint8), cv2.INTER_NEAREST)


def ov(base, mask, pal):
    return C.pl.overlay_classmap(sq(base), sqm(mask), pal, 0.5)


def grid(path, rows, col_titles, width_in, row_labels=None, legends=(), corner=None, legend_cols=None,
         exts=("png", "pdf")):
    """rows: list of lists of RGB uint8 images (any size; resized to the panel pixel size)."""
    nr, nc = len(rows), len(rows[0])
    lm = 0.16 if row_labels else 0.02
    gap = 0.03
    pw = (width_in - lm - 0.02 - gap * (nc - 1)) / nc
    title_h = 0.30
    leg_rows = max([-(-len(h) // (legend_cols[k] if legend_cols else 2)) for k, (_, h) in enumerate(legends)] or [0])
    leg_h = (0.22 + 0.125 * leg_rows) if legends else 0.0
    H = title_h + nr * pw + (nr - 1) * gap + leg_h + 0.04
    fig = plt.figure(figsize=(width_in, H))
    px = int(round(pw * 300))
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            x0 = lm + c * (pw + gap)
            y0 = H - title_h - (r + 1) * pw - r * gap
            ax = fig.add_axes([x0 / width_in, y0 / H, pw / width_in, pw / H])
            ax.imshow(cv2.resize(img, (px, px), interpolation=cv2.INTER_AREA), interpolation="none")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8, pad=3)
            if corner and corner[r][c]:
                ax.text(0.03, 0.04, corner[r][c], transform=ax.transAxes, fontsize=6.5, color="white",
                        ha="left", va="bottom", bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.65))
            if c == 0 and row_labels:
                fig.text((lm - 0.04) / width_in, (y0 + pw / 2) / H, row_labels[r], rotation=90, ha="right",
                         va="center", fontsize=7)
    if legends:
        n = len(legends)
        for k, (title, handles) in enumerate(legends):
            ax = fig.add_axes([(lm + k * (width_in - lm) / n) / width_in, 0.01, (width_in - lm) / n / width_in,
                               (leg_h - 0.02) / H])
            ax.axis("off")
            ax.legend(handles=handles, title=title, loc="upper center", fontsize=6, title_fontsize=6.5,
                      ncol=(legend_cols[k] if legend_cols else 2), frameon=False, handlelength=1.0,
                      columnspacing=0.6, handletextpad=0.3, borderaxespad=0)
    for ext in exts:
        fig.savefig(OUT / f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def handles(pal, names):
    return [Patch(facecolor=np.asarray(pal[i]) / 255, edgecolor="k", lw=0.3, label=n) for i, n in enumerate(names)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(0)
    picks, n_pool = select_scenes()
    ids = [p["id"] for p in picks]
    mid = ids[1]
    print("scenes", picks, flush=True)

    seg = C.load_frozen_seg(dev)
    enh = DCENet().to(dev)
    enh.load_state_dict(torch.load(ENH_DIR / "runs" / "kd0_tv10" / "best.pt", map_location=dev)["model"]); enh.eval()
    zd = ZeroDCEOfficial().to(dev)
    bb = C.pl.BlockB(dev)
    turb_labels = list(bb.turb_classes)
    path = lambda s, i: C.sl.image_path("test", s, i)
    load = lambda s, i: C.pl.load_rgb(path(s, i))
    E_ = lambda x: C.apply_enhancer(enh, x, dev)

    def kind3(s, i):
        x = load(s, i)
        return cv2.resize(C.pl.load_rgb(C.sl.kind_dir("test", s, 3.0) / f"kind_{path(s, i).name}"), (x.shape[1], x.shape[0]),
                          interpolation=cv2.INTER_LINEAR)

    def heads(x):
        d, m = E.predict(seg, x, dev)
        return d.argmax(1)[0].cpu().numpy().astype(np.uint8), m.argmax(1)[0].cpu().numpy().astype(np.uint8)

    lum = lambda x: f"luma {C.luma(x):.0f}"
    info = {"scene_rule": __doc__.split("Scene rule: ")[1].split("\n\n")[0].replace("\n", " "), "pool_size": n_pool,
            "scenes": picks, "figures": {}}

    # ---- Fig. A: conditioning operators ----
    rows, corner = [], []
    day = load("day", mid)
    for s in ("night_synt", "night_kind"):
        x = load(s, mid)
        imgs = [day, x, kind3(s, mid), C.apply_enhancer(zd, x, dev), E_(x)]
        rows.append([sq(i) for i in imgs]); corner.append([lum(i) for i in imgs])
    grid("fig_operators", rows, ["day (reference)", "night input", r"KinD ($\rho$=3)", "Zero-DCE (pretrained)", "Ours"],
         7.16, row_labels=[f"{mid}, twilight night", f"{mid}, KinD night"], corner=corner)
    info["figures"]["fig_operators"] = {"ids": [mid], "luma": corner}

    # ---- Fig. B: heads, day vs night (twilight) ----
    rows, labels = [], []
    for p in picks:
        i = p["id"]
        day, x = load("day", i), load("night_synt", i)
        en = E_(x)
        gt = E.load_gt("test", i)[0]
        a_day, _ = heads(day)
        a_none, _ = heads(x)
        a_en, b_en = heads(en)
        rows.append([sq(day), ov(day, gt, DAMAGE_COLORS), ov(day, a_day, DAMAGE_COLORS), sq(x),
                     ov(x, a_none, DAMAGE_COLORS), ov(en, a_en, DAMAGE_COLORS), ov(en, b_en, MACRO_COLORS)])
        labels.append(f"{i} ({int(p['q'] * 100)}th pct)")
    grid("fig_heads", rows, ["day input", "Head A\nground truth", "Head A\non day", "night input\n(twilight)",
                             "Head A\nraw night", "Head A\nafter Ours", "Head B\nafter Ours"], 7.16,
         row_labels=labels, legends=[("Head A", handles(DAMAGE_COLORS, DAMAGE_NAMES)),
                                     ("Head B", handles(MACRO_COLORS, MACRO_NAMES))], legend_cols=[3, 2])
    info["figures"]["fig_heads"] = {"ids": ids, "night_style": "night_synt"}

    # ---- Fig. C: end-to-end on one night scene ----
    x = load("night_synt", mid)
    l = luma256(x)
    decision = "night" if l < TAU else "day"
    xin = E_(x) if decision == "night" else x
    a, b = heads(xin)
    _, eco, turb = bb.masks(xin, **C.pl.GRID_DEFAULTS)
    pan = [sq(x), sq(xin), ov(xin, a, DAMAGE_COLORS), ov(xin, b, MACRO_COLORS), ov(xin, eco, C.pl.ECO_MAP_COLORS),
           ov(xin, turb, C.pl.TURBIDITY_COLORS)]
    corner = [[f"luma {l:.0f} {'<' if l < TAU else '≥'} τ={TAU}\n→ {decision}", "", "", "", "", ""]]
    grid("fig_pipeline", [pan], ["night input", "Ours (enhancer)", "Head A\ndamage", "Head B\npartition",
                                 "ecological map", "turbidity\n(exploratory)"], 7.16,
         legends=[("Head A", handles(DAMAGE_COLORS, DAMAGE_NAMES)), ("Head B", handles(MACRO_COLORS, MACRO_NAMES)),
                  ("Ecological map", handles(C.pl.ECO_MAP_COLORS, C.pl.ECO_MAP_LABELS)),
                  ("Turbidity", handles(C.pl.TURBIDITY_COLORS, turb_labels))], corner=corner, legend_cols=[2, 1, 2, 2])
    info["figures"]["fig_pipeline"] = {"ids": [mid], "luma256": l, "decision": decision,
                                       "eco_px_scored": int((eco != 255).sum()), "turb_px_scored": int((turb != 255).sum())}

    # ---- Fig. D: turbidity ----
    rows, corner, labels, drows = [], [], [], []
    sources = [(f"RescueNet {mid}", load("day", mid), load("night_synt", mid), "twilight night (test file)")]
    for name, p in EXTERNAL.items():
        d = C.pl.load_rgb(p)
        night, prm = darken(sq(d), np.random.default_rng(0))
        sources.append((name, d, night, f"darken.py seed 0 on the 1024x1024 resize: {prm}"))
    for name, d, night, how in sources:
        _, _, t_day = bb.masks(d, **C.pl.GRID_DEFAULTS)
        l = luma256(night)
        nin = E_(night) if l < TAU else night
        _, _, t_night = bb.masks(nin, **C.pl.GRID_DEFAULTS)
        rows.append([sq(d), ov(d, t_day, C.pl.TURBIDITY_COLORS), ov(nin, t_night, C.pl.TURBIDITY_COLORS)])
        corner.append(["", f"{int((t_day != 255).mean() * 100)}% scored",
                       f"luma {l:.0f} → {'night' if l < TAU else 'day'}\n{int((t_night != 255).mean() * 100)}% scored"])
        labels.append(name)
        drows.append({"row": name, "day_shape": list(d.shape), "night_version": how, "luma256_night": l,
                      "routed_to_enhancer": bool(l < TAU), "turb_scored_frac_day": float((t_day != 255).mean()),
                      "turb_scored_frac_night": float((t_night != 255).mean())})
    grid("fig_turbidity", rows, ["day input", "turbidity\n(day)", "turbidity after\npipeline (night)"], 3.5,
         row_labels=labels, legends=[("Turbidity (exploratory)", handles(C.pl.TURBIDITY_COLORS, turb_labels))],
         corner=corner, legend_cols=[5])
    info["figures"]["fig_turbidity"] = {"rows": drows}

    # ---- Fig. E: per-class Head A IoU, all nights ----
    R = {s: np.load(FINAL / f"cms_{s}.npz") for s in ("day", "night_synt", "night_kind")}
    iou = lambda cm: np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1) - np.diag(cm), 1e-9)
    vals = {o: iou(R["night_synt"][f"{o}__A"].sum(0) + R["night_kind"][f"{o}__A"].sum(0)) for o in ("none", "zdce", "enh")}
    dayv = iou(R["day"]["none__A"].sum(0))
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    x = np.arange(len(DAMAGE_NAMES)); w = 0.26
    for k, (o, lab, col) in enumerate((("none", "no conditioning", "#2a78d6"), ("zdce", "Zero-DCE (pretrained)", "#eb6834"),
                                       ("enh", "Ours", "#1baf7a"))):
        ax.bar(x + (k - 1) * w, vals[o], w, color=col, edgecolor="white", linewidth=0.6, label=lab)
    for xi, v in zip(x, dayv):
        ax.plot([xi - 1.5 * w, xi + 1.5 * w], [v, v], color="#0b0b0b", ls=(0, (3, 1.5)), lw=0.9)
    ax.plot([], [], color="#0b0b0b", ls=(0, (3, 1.5)), lw=0.9, label="day (no conditioning)")
    ax.set_xticks(x, ["back-\nground", "intact", "damaged", "road", "water", "tree"])
    ax.set_ylabel("Head A IoU (all nights)"); ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, lw=0.4, color="0.88"); ax.set_axisbelow(True)
    ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.12))
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_perclass.pdf"); plt.close(fig)
    info["figures"]["fig_perclass"] = {"none": vals["none"].tolist(), "zdce": vals["zdce"].tolist(),
                                       "enh": vals["enh"].tolist(), "day": dayv.tolist()}

    src = ENH_DIR / "results" / "fig_training.pdf"
    if src.exists():
        shutil.copy(src, OUT / "fig_training.pdf")
    (OUT / "figures.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
