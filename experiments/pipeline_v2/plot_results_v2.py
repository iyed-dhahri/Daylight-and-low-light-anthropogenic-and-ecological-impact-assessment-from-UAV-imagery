#!/usr/bin/env python
"""Copy of journal/plot_results.py with the Block A / classifier names taken from results.json (pipeline_v2).

  miou_summary.png    Head A / Head B mIoU per image set, one bar per routing
  iou_per_class.png   per-class IoU (Head A 6 classes, Head B 2) per set and routing
  classifier.png      day/night accuracy and FALSE-DAY rate per set
  metrics_table.csv   every number above, for the paper tables

    python plot_results.py --results results/eval/results.json --out results/eval/plots
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# categorical slots 1-4 of the dataviz reference palette, fixed order per routing
ROUTING_COLORS = {"never": "#2a78d6", "gated": "#eb6834", "oracle": "#1baf7a", "always": "#eda100"}
ROUTING_LABELS = {"never": "never (no conditioning)", "gated": "gated (classifier)",
                  "oracle": "oracle (true label)", "always": "always Block A"}  # labels unchanged from journal/plot_results.py
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 11, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
})


def _style(ax, ylabel):
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)


def _grouped_bars(ax, groups, series, values):
    """values[s][g]; thin bars with a 2px surface gap between neighbours."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        ax.bar(x - 0.4 + width * (i + 0.5), values[s], width, color=ROUTING_COLORS[s],
               edgecolor=SURFACE, linewidth=1.5, label=ROUTING_LABELS[s])
    ax.set_xticks(x, groups)


def plot_all(result, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    seg, clf = result["segmentation"], result["classifier"]
    sets = list(seg)
    routings = [r for r in ROUTING_COLORS if r in seg[sets[0]]]
    sub = f"RescueNet test, {result['n_ids']} ids per set | Block A: {result['block_a']}"

    # ---- mIoU summary ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, head, name in zip(axes, ("A", "B"), ("Head A: damage (6 classes)", "Head B: natural / anthropogenic")):
        _grouped_bars(ax, sets, routings, {r: [seg[g][r][f"head{head}_mIoU"] for g in sets] for r in routings})
        _style(ax, "mIoU"); ax.set_title(name, loc="left")
    axes[0].legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.2))
    fig.suptitle(f"Segmentation mIoU by routing  ({sub})", x=0.01, ha="left", y=1.08, fontsize=12)
    fig.savefig(out / "miou_summary.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ---- per-class IoU: one row per set, Head A | Head B ----
    a_cls = list(seg[sets[0]][routings[0]]["headA_per_class_IoU"])
    b_cls = list(seg[sets[0]][routings[0]]["headB_per_class_IoU"])
    fig, axes = plt.subplots(len(sets), 2, figsize=(13, 2.9 * len(sets)),
                             gridspec_kw={"width_ratios": [len(a_cls), len(b_cls) + 0.6]}, squeeze=False)
    for row, g in enumerate(sets):
        for col, (head, cls) in enumerate((("A", a_cls), ("B", b_cls))):
            ax = axes[row, col]
            _grouped_bars(ax, cls, routings,
                          {r: [seg[g][r][f"head{head}_per_class_IoU"][c] for c in cls] for r in routings})
            _style(ax, "IoU" if col == 0 else "")
            ax.set_title(f"{g}: Head {head}  (mIoU "
                         + ", ".join(f"{r} {seg[g][r][f'head{head}_mIoU']:.3f}" for r in routings) + ")",
                         loc="left", fontsize=8.5)
    axes[0, 0].legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.25))
    fig.suptitle(f"Per-class IoU by routing  ({sub})", x=0.01, ha="left", y=1.0, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "iou_per_class.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ---- classifier ----
    night_sets = [g for g in clf if clf[g]["n_night"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, groups, title in ((axes[0], "accuracy", list(clf), "Day/Night accuracy"),
                                   (axes[1], "false_day_rate", night_sets, "FALSE-DAY rate (night called day)")):
        vals = [clf[g][key] for g in groups]
        ax.bar(groups, vals, 0.5, color=ROUTING_COLORS["never"], edgecolor=SURFACE, linewidth=1.5)
        for i, (g, v) in enumerate(zip(groups, vals)):
            n = clf[g]["n_day"] + clf[g]["n_night"] if key == "accuracy" else clf[g]["n_night"]
            ax.text(i, v + 0.02, f"{v:.3f}\n(n={n})", ha="center", va="bottom", fontsize=8, color=INK_2)
        _style(ax, key.replace("_", " ")); ax.set_ylim(0, 1.15); ax.set_title(title, loc="left")
    fig.suptitle(f"Day/night classifier: {result['classifier_name']}", x=0.01, ha="left", y=1.03, fontsize=12)
    fig.savefig(out / "classifier.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ---- table ----
    with open(out / "metrics_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "routing", "n_block_a", "headA_mIoU", "headB_mIoU", "headA_pixel_acc"]
                   + [f"A_{c}" for c in a_cls] + [f"B_{c}" for c in b_cls])
        for g in sets:
            for r in routings:
                m = seg[g][r]
                w.writerow([g, r, m["n_block_a"], f"{m['headA_mIoU']:.4f}", f"{m['headB_mIoU']:.4f}",
                            f"{m['headA_pixel_acc']:.4f}"]
                           + [f"{m['headA_per_class_IoU'][c]:.4f}" for c in a_cls]
                           + [f"{m['headB_per_class_IoU'][c]:.4f}" for c in b_cls])
    print(f"[plots] {out}/miou_summary.png, iou_per_class.png, classifier.png, metrics_table.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/eval/results.json")
    ap.add_argument("--out", default=None, help="default: <results dir>/plots")
    a = ap.parse_args()
    plot_all(json.loads(Path(a.results).read_text()), a.out or Path(a.results).parent / "plots")
