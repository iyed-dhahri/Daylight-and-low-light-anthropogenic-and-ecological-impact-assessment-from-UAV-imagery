#!/usr/bin/env python
"""Step 5: test-split results for day / none / KinD ratio 3 / selected variant,
paired bootstrap CIs for (selected - none), and results/table_rows.tex.

Bootstrap: 2000 resamples of the 450 image indices with replacement (same indices
for both conditions), mIoU recomputed from the summed confusion matrices of the
resampled images; 95% CI = 2.5 / 97.5 percentiles.
"""
import json

import numpy as np

import sweep_lib as sl

N_BOOT, SEED = 2000, 0
SET_LABEL = {"night_synt": "Twilight night", "night_kind": "KinD night"}


def variant_label(name):
    s = sl.VARIANTS[name]
    if s["kind"] == "none":
        return "no conditioning"
    if s["kind"] == "kind":
        return (r"KinD + renorm.\ " if s["renorm"] else "KinD ") + f"($\\rho={s['ratio']:g}$)"
    return f"blend ($\\alpha={s['alpha']:g}$, $\\rho={s['ratio']:g}$)"


def miou_batch(cms):
    """cms (..., C, C) -> mIoU (...)"""
    inter = np.diagonal(cms, axis1=-2, axis2=-1)
    union = cms.sum(-1) + cms.sum(-2) - inter
    return (inter / np.maximum(union, 1e-9)).mean(-1)


def fmt(v, bold):
    s = f"{v:.3f}".lstrip("0") if v >= 0 else f"{v:.3f}"
    return f"\\textbf{{{s}}}" if bold else s


def main():
    sel = json.loads((sl.RESULTS / "selection.json").read_text())["selected"]
    day, _ = sl.load_cms("test", "day")
    out = {"selected": sel, "n_boot": N_BOOT, "seed": SEED,
           "day": {"A": sl.miou(day["none"]["A"].sum(0)), "B": sl.miou(day["none"]["B"].sum(0))}}
    rng = np.random.default_rng(SEED)
    lines = [f"Day & {fmt(out['day']['A'], False)} & {fmt(out['day']['B'], False)} \\\\"]
    for s in sl.NIGHT_SETS:
        r, ids = sl.load_cms("test", s)
        n = len(ids)
        conds = list(dict.fromkeys(["none", "kind_r3", sel]))
        vals = {c: {h: sl.miou(r[c][h].sum(0)) for h in "AB"} for c in conds}
        vals.update({c: {**vals[c], "luma": float(r[c]["luma"].mean())} for c in conds})
        # paired bootstrap: W[b, i] = times image i is drawn in resample b
        idx = rng.integers(0, n, size=(N_BOOT, n))
        W = np.zeros((N_BOOT, n))
        np.add.at(W, (np.repeat(np.arange(N_BOOT), n), idx.ravel()), 1)
        def paired(cond):
            res = {}
            for h in "AB":
                C = r["none"][h].shape[-1]
                m_c = miou_batch((W @ r[cond][h].reshape(n, -1)).reshape(N_BOOT, C, C))
                m_none = miou_batch((W @ r["none"][h].reshape(n, -1)).reshape(N_BOOT, C, C))
                d = m_c - m_none
                lo, hi = np.percentile(d, [2.5, 97.5])
                res[h] = {"delta": vals[cond][h] - vals["none"][h], "ci95": [float(lo), float(hi)],
                          "excludes_zero": bool(lo > 0 or hi < 0), "boot_mean": float(d.mean())}
            return res
        boot = paired(sel)
        # supplementary (not used for selection): KinD rho=3 vs none, same resamples
        out[s] = {"n": n, "mIoU": vals, "selected_minus_none": boot, "kind_r3_minus_none": paired("kind_r3")}
        sel_lab = variant_label(sel) + (" (selected)" if sel in ("none", "kind_r3") else "")
        rows = [("none", "no conditioning"), ("kind_r3", r"KinD ($\rho=3$)"), (sel, sel_lab)]
        best = {h: max(vals[c][h] for c in conds) for h in "AB"}
        for c, lab in rows:
            lines.append(f"{SET_LABEL[s]}, {lab} & {fmt(vals[c]['A'], vals[c]['A'] == best['A'])} & "
                         f"{fmt(vals[c]['B'], vals[c]['B'] == best['B'])} \\\\")
        for h in "AB":
            b = boot[h]
            print(f"[test/{s}] Head {h}: none {vals['none'][h]:.4f}  kind_r3 {vals['kind_r3'][h]:.4f}  "
                  f"{sel} {vals[sel][h]:.4f}  delta {b['delta']:+.4f}  CI95 [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]")
            k = out[s]["kind_r3_minus_none"][h]
            print(f"[test/{s}] Head {h}: kind_r3 - none {k['delta']:+.4f}  CI95 [{k['ci95'][0]:+.4f}, {k['ci95'][1]:+.4f}]")
    (sl.RESULTS / "table_rows.tex").write_text("\n".join(lines) + "\n")
    (sl.RESULTS / "test_results.json").write_text(json.dumps(out, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
