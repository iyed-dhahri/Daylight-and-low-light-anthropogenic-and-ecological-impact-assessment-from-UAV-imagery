#!/usr/bin/env python
"""Step 4 (validation only): sweep table, selection, and the Head A vs ratio figure.

criterion = mean over the two night sets of (Head A + Head B) / 2.
Writes results/sweep_validation.csv, results/selection.json, results/sweep.pdf.
"""
import csv
import json

import numpy as np

import sweep_lib as sl

BLUE, ORANGE = "#2a78d6", "#eb6834"          # categorical slots 1-2 (night_synt, night_kind)
LABEL = {"night_synt": "Twilight night", "night_kind": "KinD night"}


def main():
    res = {s: sl.load_cms("val", s)[0] for s in sl.NIGHT_SETS}
    rows = []
    for name, spec in sl.variants():
        r = {"variant": name, "ratio": f"{spec['ratio']:g}" if spec["ratio"] is not None else "",
             "alpha": f"{spec['alpha']:g}" if spec["alpha"] is not None else "", "renorm": int(spec["renorm"])}
        for s, tag in (("night_synt", "synt"), ("night_kind", "kind")):
            r[f"{tag}_A"] = sl.miou(res[s][name]["A"].sum(0))
            r[f"{tag}_B"] = sl.miou(res[s][name]["B"].sum(0))
            r[f"mean_luma_{tag}"] = float(res[s][name]["luma"].mean())
        r["criterion"] = np.mean([(r["synt_A"] + r["synt_B"]) / 2, (r["kind_A"] + r["kind_B"]) / 2])
        rows.append(r)

    cols = ["variant", "ratio", "alpha", "renorm", "synt_A", "synt_B", "kind_A", "kind_B",
            "mean_luma_synt", "mean_luma_kind", "criterion"]
    with open(sl.RESULTS / "sweep_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    best = max(rows, key=lambda r: r["criterion"])      # ties -> earliest row ('none' is first)
    none = rows[0]
    ranked = sorted(rows, key=lambda r: -r["criterion"])
    sel = {"selected": best["variant"], "criterion": best["criterion"], "none_criterion": none["criterion"],
           "margin_over_none": best["criterion"] - none["criterion"],
           "runner_up": ranked[1]["variant"], "runner_up_criterion": ranked[1]["criterion"],
           "day_val_luma": json.loads((sl.RESULTS / "day_val_luma.json").read_text())["mean_luma"],
           "n_val": len(sl.split_ids("val"))}
    (sl.RESULTS / "selection.json").write_text(json.dumps(sel, indent=2))
    for r in ranked:
        print(f"{r['variant']:14s} synt {r['synt_A']:.4f}/{r['synt_B']:.4f}  kind {r['kind_A']:.4f}/{r['kind_B']:.4f}  "
              f"luma {r['mean_luma_synt']:6.2f}/{r['mean_luma_kind']:6.2f}  crit {r['criterion']:.4f}")
    print(f"[select] {best['variant']} (criterion {best['criterion']:.4f}; none {none['criterion']:.4f})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    by = {r["variant"]: r for r in rows}
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for s, tag, c in (("night_synt", "synt", BLUE), ("night_kind", "kind", ORANGE)):
        ax.axhline(by["none"][f"{tag}_A"], color=c, ls=(0, (4, 2.5)), lw=1.0)
        for rn, ls, mk, mfc, lab in ((False, "-", "o", c, "KinD"), (True, ":", "s", "white", "KinD + renorm.")):
            y = [by[f"{'kindrn' if rn else 'kind'}_r{r:g}"][f"{tag}_A"] for r in sl.RATIOS]
            ax.plot(sl.RATIOS, y, ls=ls, marker=mk, ms=3.5, mfc=mfc, mec=c, color=c, lw=1.2,
                    label=f"{LABEL[s]}, {lab}")
    ax.plot([], [], color="0.35", ls=(0, (4, 2.5)), lw=1.0, label="no conditioning")
    ax.set_xlabel(r"KinD exposure ratio $\rho$")
    ax.set_ylabel("Head A mIoU (val)")
    ax.set_xticks(sl.RATIOS)
    ax.set_xticklabels([f"{r:g}" for r in sl.RATIOS])
    ax.grid(axis="y", lw=0.4, color="0.88")
    ax.legend(fontsize=5.5, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.305), handlelength=2.2, ncol=2,
              columnspacing=1.0)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.01)
    fig.tight_layout(pad=0.3)
    fig.savefig(sl.RESULTS / "sweep.pdf")
    print(f"[plot] {sl.RESULTS / 'sweep.pdf'}")


if __name__ == "__main__":
    main()
