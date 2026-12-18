#!/usr/bin/env python
"""LaTeX table + paired-bootstrap CIs (gated - never) for the revised pipeline, from results/results.json
and the per-image confusion matrices of ../enhancer/results/test_cms_<set>.npz (bit-identical to this
evaluation, see results/consistency.json). Bootstrap: 2000 resamples of image indices within each group
(seed 0), mIoU from summed confusion matrices, 95% percentile CI."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENH = HERE.parent / "enhancer" / "results"
GROUPS = {"day": ["day"], "night_synt": ["night_synt"], "night_kind": ["night_kind"],
          "night_all": ["night_synt", "night_kind"], "all": ["day", "night_synt", "night_kind"]}
LABEL = {"day": "Day", "night_synt": "Twilight night", "night_kind": "KinD night", "night_all": "All nights",
         "all": "All images"}


def miou(c):
    i = np.diagonal(c, axis1=-2, axis2=-1); u = c.sum(-1) + c.sum(-2) - i
    return (i / np.maximum(u, 1e-9)).mean(-1)


def f3(v):
    return f"{v:.3f}".lstrip("0")


def main():
    res = json.loads((HERE / "results" / "results.json").read_text())
    pred = {(r["id"], r["subset"]): r["pred"] for r in csv.DictReader(open(HERE / "results" / "per_image.csv"))}
    R = {s: np.load(ENH / f"test_cms_{s}.npz") for s in GROUPS["all"]}
    rng = np.random.default_rng(0)
    boot = {}
    for g, sets in GROUPS.items():
        n_ = sum(len(R[s]["ids"]) for s in sets)
        idx = rng.integers(0, n_, size=(2000, n_))
        W = np.zeros((2000, n_)); np.add.at(W, (np.repeat(np.arange(2000), n_), idx.ravel()), 1)
        boot[g] = {}
        for h in "AB":
            never = np.concatenate([R[s][f"none__{h}"] for s in sets])
            gated = np.concatenate([np.where(np.array([pred[(i, s)] == "night" for i in R[s]["ids"]])[:, None, None],
                                             R[s][f"enh__{h}"], R[s][f"none__{h}"]) for s in sets])
            C = never.shape[-1]
            d = miou((W @ gated.reshape(n_, -1)).reshape(-1, C, C)) - miou((W @ never.reshape(n_, -1)).reshape(-1, C, C))
            pt = miou(gated.sum(0)) - miou(never.sum(0))
            assert abs(miou(gated.sum(0)) - res["segmentation"][g]["gated"][f"head{h}_mIoU"]) < 1e-9
            lo, hi = np.percentile(d, [2.5, 97.5])
            boot[g][h] = {"delta": float(pt), "ci95": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0)}
    (HERE / "results" / "bootstrap_gated_vs_never.json").write_text(json.dumps(boot, indent=2))

    seg = res["segmentation"]
    L = []
    for g in GROUPS:
        cells = [f"{f3(seg[g][r]['headA_mIoU'])} / {f3(seg[g][r]['headB_mIoU'])}" for r in ("never", "gated", "always")]
        ci = " & ".join(f"${100 * boot[g][h]['delta']:+.1f}$ \\scriptsize[${100 * boot[g][h]['ci95'][0]:+.1f}$, "
                        f"${100 * boot[g][h]['ci95'][1]:+.1f}$]" for h in "AB")
        L.append(f"{LABEL[g]} & " + " & ".join(cells) + f" & {ci} \\\\")
    (HERE / "results" / "table_pipeline.tex").write_text("\n".join(L) + "\n")
    c = res["classifier"]
    L = [f"{LABEL[g]} & {f3(c[g]['accuracy']) if c[g]['accuracy'] < 1 else '1.000'} & "
         + ("--" if c[g]["n_night"] == 0 else f3(c[g]['false_day_rate']) if c[g]['false_day_rate'] > 0 else '.000') + " \\\\" for g in GROUPS]
    (HERE / "results" / "table_classifier_v2.tex").write_text("\n".join(L) + "\n")
    print(open(HERE / "results" / "table_pipeline.tex").read())
    print(json.dumps(boot, indent=1))


if __name__ == "__main__":
    main()
