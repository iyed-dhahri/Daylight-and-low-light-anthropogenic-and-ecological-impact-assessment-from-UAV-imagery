#!/usr/bin/env python
"""Candidate scenes for the qualitative figures, so the authors can choose (same panels, palettes and layout
as final_figs.py; PNG only).

Candidate pool (test split; per-image metrics from results/final/cms_*.npz):
  spread : the 900 night images sorted by per-image Head B gain (Ours - none), taken at the 2.5th, 7.5th, ...,
           97.5th percentile (20 quantiles, sorted index round(q*(n-1))); duplicate ids dropped
  water  : the 10 test ids with the largest ground-truth water fraction (Head A class 'water', 1024 GT)
For every candidate id:
  figA/<id>.png  conditioning operators, twilight row + KinD-night row (like fig_operators)
  figB/<id>.png  one row of fig_heads (twilight night)
  figC/<id>.png  end-to-end pipeline on the twilight night (like fig_pipeline)
  figD/<id>.png  one RescueNet row of fig_turbidity (day | turbidity day | turbidity after pipeline, twilight)
Overview sheets: overview_figA.png ... overview_figD.png (thumbnails labelled with id and metrics), and
candidates.csv with every candidate's metrics.

    python final_candidates.py
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_figs as F  # noqa: E402
from final_figs import C, E, grid, ov, sq, handles, per_image_miou, luma256, DCENet, ZeroDCEOfficial  # noqa: E402
from final_figs import DAMAGE_COLORS, DAMAGE_NAMES, MACRO_COLORS, MACRO_NAMES, TAU, ENH_DIR, FINAL  # noqa: E402

CAND = "candidates"
OUTC = F.OUT / CAND
WATER = 4


def metrics():
    R = {s: np.load(FINAL / f"cms_{s}.npz") for s in ("day", "night_synt", "night_kind")}
    ids = [str(i) for i in R["day"]["ids"]]
    m = {i: {"id": i} for i in ids}
    for s in ("night_synt", "night_kind"):
        for h in "AB":
            g = per_image_miou(R[s][f"enh__{h}"]) - per_image_miou(R[s][f"none__{h}"])
            for i, v in zip(ids, g):
                m[i][f"gain{h}_{s}"] = float(v)
    gt = R["day"]["none__A"]
    wf = gt[:, WATER, :].sum(-1) / np.maximum(gt.sum((1, 2)), 1)
    for i, v in zip(ids, wf):
        m[i]["gt_water_frac"] = float(v)
    rows = sorted(((i, s, m[i][f"gainB_{s}"]) for i in ids for s in ("night_synt", "night_kind")), key=lambda r: r[2])
    pool = []
    for k in range(20):
        q = 0.025 + 0.05 * k
        i, s, g = rows[round(q * (len(rows) - 1))]
        if i not in [p["id"] for p in pool]:
            pool.append({**m[i], "pool": "spread", "quantile": round(q, 3), "selected_from": s})
    for i in sorted(ids, key=lambda i: -m[i]["gt_water_frac"]):
        if len([p for p in pool if p["pool"] == "water"]) == 10:
            break
        if i not in [p["id"] for p in pool]:
            pool.append({**m[i], "pool": "water", "quantile": "", "selected_from": ""})
    return pool


def label(p):
    return (f"{p['id']}  [{p['pool']}{' q=' + str(p['quantile']) if p['quantile'] != '' else ''}]  "
            f"dB twi {100 * p['gainB_night_synt']:+.1f} kin {100 * p['gainB_night_kind']:+.1f}  "
            f"dA twi {100 * p['gainA_night_synt']:+.1f}  water {100 * p['gt_water_frac']:.0f}%")


def overview(fig, pool, ncol):
    import matplotlib
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), 26)
    tiles = []
    for p in pool:
        im = Image.open(OUTC / fig / f"{p['id']}.png").convert("RGB")
        w = 1100 if fig in ("figB", "figC") else 700
        im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
        canvas = Image.new("RGB", (im.width, im.height + 40), "white")
        canvas.paste(im, (0, 40))
        txt = label(p) if fig in ("figB", "figC", "figA") else f"{p['id']} [{p['pool']}] water {100 * float(p['gt_water_frac']):.0f}%"
        ImageDraw.Draw(canvas).text((6, 6), txt, fill="black", font=font)
        tiles.append(canvas)
    W, H = max(t.width for t in tiles), max(t.height for t in tiles)
    nrow = -(-len(tiles) // ncol)
    sheet = Image.new("RGB", (ncol * W + (ncol - 1) * 10, nrow * H + (nrow - 1) * 10), "white")
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % ncol) * (W + 10), (k // ncol) * (H + 10)))
    sheet.save(OUTC / f"overview_{fig}.png")


def main():
    for d in ("figA", "figB", "figC", "figD"):
        (OUTC / d).mkdir(parents=True, exist_ok=True)
    pool = metrics()
    with open(OUTC / "candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pool[0])); w.writeheader(); w.writerows(pool)
    print(f"[pool] {len(pool)} candidates", flush=True)

    dev = "cuda"
    torch.manual_seed(0)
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
    legA = ("Head A", handles(DAMAGE_COLORS, DAMAGE_NAMES))
    legB = ("Head B", handles(MACRO_COLORS, MACRO_NAMES))
    for k, p in enumerate(pool):
        i = p["id"]
        day = load("day", i)
        # A
        rows, corner = [], []
        for s in ("night_synt", "night_kind"):
            x = load(s, i)
            imgs = [day, x, kind3(s, i), C.apply_enhancer(zd, x, dev), E_(x)]
            rows.append([sq(t) for t in imgs]); corner.append([lum(t) for t in imgs])
        grid(f"{CAND}/figA/{i}", rows, ["day (reference)", "night input", r"KinD ($\rho$=3)", "Zero-DCE (pretrained)", "Ours"],
             7.16, row_labels=[f"{i}, twilight night", f"{i}, KinD night"], corner=corner, exts=("png",))
        # B (one row)
        x = load("night_synt", i); en = E_(x); gt = E.load_gt("test", i)[0]
        a_day, _ = heads(day); a_none, _ = heads(x); a_en, b_en = heads(en)
        grid(f"{CAND}/figB/{i}", [[sq(day), ov(day, gt, DAMAGE_COLORS), ov(day, a_day, DAMAGE_COLORS), sq(x),
                                    ov(x, a_none, DAMAGE_COLORS), ov(en, a_en, DAMAGE_COLORS), ov(en, b_en, MACRO_COLORS)]],
             ["day input", "Head A\nground truth", "Head A\non day", "night input\n(twilight)", "Head A\nraw night",
              "Head A\nafter Ours", "Head B\nafter Ours"], 7.16, row_labels=[i], legends=[legA, legB],
             legend_cols=[3, 2], exts=("png",))
        # C
        l = luma256(x); dec = "night" if l < TAU else "day"
        xin = en if dec == "night" else x
        a, b = heads(xin)
        _, eco, turb = bb.masks(xin, **C.pl.GRID_DEFAULTS)
        grid(f"{CAND}/figC/{i}", [[sq(x), sq(xin), ov(xin, a, DAMAGE_COLORS), ov(xin, b, MACRO_COLORS),
                                    ov(xin, eco, C.pl.ECO_MAP_COLORS), ov(xin, turb, C.pl.TURBIDITY_COLORS)]],
             ["night input", "Ours (enhancer)", "Head A\ndamage", "Head B\npartition", "ecological map",
              "turbidity\n(exploratory)"], 7.16,
             legends=[legA, legB, ("Ecological map", handles(C.pl.ECO_MAP_COLORS, C.pl.ECO_MAP_LABELS)),
                      ("Turbidity", handles(C.pl.TURBIDITY_COLORS, turb_labels))],
             corner=[[f"luma {l:.0f} {'<' if l < TAU else '≥'} τ={TAU}\n→ {dec}", "", "", "", "", ""]],
             legend_cols=[2, 1, 2, 2], exts=("png",))
        # D (RescueNet row)
        _, _, t_day = bb.masks(day, **C.pl.GRID_DEFAULTS)
        grid(f"{CAND}/figD/{i}", [[sq(day), ov(day, t_day, C.pl.TURBIDITY_COLORS), ov(xin, turb, C.pl.TURBIDITY_COLORS)]],
             ["day input", "turbidity\n(day)", "turbidity after\npipeline (night)"], 3.5, row_labels=[f"RescueNet {i}"],
             legends=[("Turbidity (exploratory)", handles(C.pl.TURBIDITY_COLORS, turb_labels))],
             corner=[["", f"{(t_day != 255).mean() * 100:.0f}% scored",
                      f"luma {l:.0f} → {dec}\n{(turb != 255).mean() * 100:.0f}% scored"]], legend_cols=[5], exts=("png",))
        p.update({"eco_scored_frac_night": float((eco != 255).mean()), "turb_scored_frac_day": float((t_day != 255).mean()),
                  "turb_scored_frac_night": float((turb != 255).mean())})
        print(f"  {k + 1}/{len(pool)} {label(p)}", flush=True)

    with open(OUTC / "candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pool[0])); w.writeheader(); w.writerows(pool)
    for fig, ncol in (("figA", 3), ("figB", 2), ("figC", 2), ("figD", 5)):
        overview(fig, pool, ncol)
    (OUTC / "README.txt").write_text(__doc__)
    print("[done]", OUTC)


def overviews_only():
    pool = list(csv.DictReader(open(OUTC / "candidates.csv")))
    for p in pool:
        for k in ("gainA_night_synt", "gainB_night_synt", "gainA_night_kind", "gainB_night_kind", "gt_water_frac"):
            p[k] = float(p[k])
    for fig, ncol in (("figA", 3), ("figB", 2), ("figC", 2), ("figD", 5)):
        overview(fig, pool, ncol)


if __name__ == "__main__":
    overviews_only() if sys.argv[1:] == ["--overviews"] else main()
