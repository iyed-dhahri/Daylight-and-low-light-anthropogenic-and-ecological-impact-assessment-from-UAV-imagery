#!/usr/bin/env python
"""Final numbers, step 2/2 (CPU): routing, one shared paired bootstrap, every LaTeX table, deltas.csv and the
markdown tables for RESULTS_FINAL.md. Inputs: results/final/cms_*.npz (final_eval.py), cost_*.json
(final_cost*.py), ../enhancer/results/classifier_preds_test.csv, ../enhancer step-0 resize matrices,
journal/results/eval/per_image.csv (old pipeline's MobileNetV2 decisions).

Routing: every operator row uses the luminance rule (tau = 84, gated): operator on images classified night,
none otherwise. Old pipeline: MobileNetV2 off-the-shelf decisions + KinD rho = 3.
Bootstrap (single procedure for every CI): rng = np.random.default_rng(0); groups drawn in the order
day, night_synt, night_kind, night_all, all; per group 2000 resamples of its image indices (with replacement),
the SAME indices for every operator; mIoU recomputed from the summed confusion matrices; 95% percentile CI.
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FINAL = HERE / "results" / "final"
ENH = HERE.parent / "enhancer" / "results"
JOURNAL = HERE.parents[1]
SETS = ("day", "night_synt", "night_kind")
GROUPS = {"day": ["day"], "night_synt": ["night_synt"], "night_kind": ["night_kind"],
          "night_all": ["night_synt", "night_kind"], "all": list(SETS)}
GLAB = {"day": "day", "night_synt": "night\\_synt", "night_kind": "night\\_kind", "night_all": "all nights", "all": "all images"}
ROWS = {"none": "none", "kind3": r"KinD ($\rho=3$)", "zdce": "Zero-DCE (pretrained)", "enh": "Ours (task-trained)",
        "old": r"Old pipeline (MobileNetV2 + KinD $\rho=3$)"}
COMPARISONS = [("kind3", "none"), ("zdce", "none"), ("enh", "none"), ("old", "none"), ("enh", "zdce"), ("enh", "kind3")]
A_NAMES = ["background", "building-intact", "building-damaged", "road", "water", "tree"]
B_NAMES = ["natural", "anthropogenic"]
N_BOOT = 2000


def miou(c):
    i = np.diagonal(c, axis1=-2, axis2=-1); u = c.sum(-1) + c.sum(-2) - i
    return (i / np.maximum(u, 1e-9)).mean(-1)


def iou_cls(c):
    i = np.diag(c); return i / np.maximum(c.sum(0) + c.sum(1) - i, 1e-9)


def f3(v):
    return f"{v:.3f}".lstrip("0") if v >= 0 else "-" + f"{-v:.3f}".lstrip("0")


def pts(v):
    return f"{100 * v:+.1f}"


def main():
    R = {s: dict(np.load(FINAL / f"cms_{s}.npz")) for s in SETS}
    ids = [str(i) for i in R["day"]["ids"]]
    old_pred = {(r["id"], r["subset"]): r["pred"] for r in csv.DictReader(open(JOURNAL / "results/eval/per_image.csv"))}
    clf = list(csv.DictReader(open(ENH / "classifier_preds_test.csv")))

    # ---- per-image routed matrices per row ----
    routed, checks = {}, {}
    for s in SETS:
        luma_night = R[s]["pred_luma_night"].astype(bool)
        oracle = np.full(len(ids), s != "day")
        checks[f"{s}: luminance gating == oracle"] = bool(np.array_equal(luma_night, oracle))
        clf_luma = np.array([r["pred_luma"] == "night" for r in clf if r["set"] == s])
        checks[f"{s}: final luminance decisions == classifier run"] = bool(np.array_equal(luma_night, clf_luma))
        old = np.array([old_pred[(i, s)] == "night" for i in ids])
        for row in ROWS:
            mask, op = (old, "kind3") if row == "old" else (luma_night, row)
            for h in "AB":
                routed.setdefault(row, {}).setdefault(s, {})[h] = np.where(mask[:, None, None], R[s][f"{op}__{h}"], R[s][f"none__{h}"])
            routed[row][s]["n_routed"] = int(mask.sum())
    for row in ROWS:
        for s in SETS:
            if row != "old":
                oc = {h: (R[s][f"{row}__{h}"] if s != "day" else R[s][f"none__{h}"]) for h in "AB"}
                checks[f"{row}/{s}: gated == oracle (matrices)"] = all(np.array_equal(routed[row][s][h], oc[h]) for h in "AB")

    cat = lambda row, g, h: np.concatenate([routed[row][s][h] for s in GROUPS[g]])
    point = {row: {g: {h: float(miou(cat(row, g, h).sum(0))) for h in "AB"} for g in GROUPS} for row in ROWS}
    percls = {row: {g: {"A": iou_cls(cat(row, g, "A").sum(0)).tolist(), "B": iou_cls(cat(row, g, "B").sum(0)).tolist()}
                    for g in GROUPS} for row in ROWS}

    # ---- one shared bootstrap ----
    rng = np.random.default_rng(0)
    boot = {}
    for g in GROUPS:
        n = sum(len(ids) for _ in GROUPS[g])
        idx = rng.integers(0, n, size=(N_BOOT, n))
        W = np.zeros((N_BOOT, n)); np.add.at(W, (np.repeat(np.arange(N_BOOT), n), idx.ravel()), 1)
        bm = {row: {h: miou((W @ cat(row, g, h).reshape(n, -1)).reshape(N_BOOT, *cat(row, g, h).shape[1:]))
                    for h in "AB"} for row in ROWS}
        for a, b in COMPARISONS:
            for h in "AB":
                d = bm[a][h] - bm[b][h]
                lo, hi = np.percentile(d, [2.5, 97.5])
                boot[(a, b, g, h)] = {"delta": point[a][g][h] - point[b][g][h], "lo": float(lo), "hi": float(hi),
                                      "excludes_zero": bool(lo > 0 or hi < 0), "n": n}
    with open(FINAL / "deltas.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "group", "head", "delta_mIoU_points", "ci95_lo", "ci95_hi", "ci_excludes_zero", "n_images"])
        for (a, b, g, h), v in boot.items():
            w.writerow([f"{a} - {b}", g, h, f"{100 * v['delta']:.2f}", f"{100 * v['lo']:.2f}", f"{100 * v['hi']:.2f}",
                        v["excludes_zero"], v["n"]])

    # ---- table_operators.tex ----
    cols = ["day", "night_synt", "night_kind", "night_all"]
    best = {(g, h): max(point[r][g][h] for r in ROWS) for g in cols for h in "AB"}
    cell = lambda r, g: " / ".join((f"\\textbf{{{f3(point[r][g][h])}}}" if point[r][g][h] == best[(g, h)] else f3(point[r][g][h]))
                                   for h in "AB")
    L = []
    for r, lab in ROWS.items():
        L.append(f"{lab} & " + " & ".join(cell(r, g) for g in cols) + " \\\\")
        if r != "none":
            ci = "; ".join(f"{h} ${pts(boot[(r, 'none', 'night_all', h)]['delta'])}$ [${pts(boot[(r, 'none', 'night_all', h)]['lo'])}$, "
                           f"${pts(boot[(r, 'none', 'night_all', h)]['hi'])}$]" + ("$^\\ast$" if boot[(r, 'none', 'night_all', h)]["excludes_zero"] else "")
                           for h in "AB")
            L.append(f" & & & & \\scriptsize {ci} \\\\")
    (FINAL / "table_operators.tex").write_text("\n".join(L) + "\n")

    # ---- table_perclass.tex ----
    prow = [("Day, none", "none", "day"), ("All nights, none", "none", "night_all"),
            ("All nights, Zero-DCE", "zdce", "night_all"), ("All nights, Ours", "enh", "night_all")]
    nb = {(h, k): max(percls[r][g][h][k] for _, r, g in prow[1:]) for h, n in (("A", 6), ("B", 2)) for k in range(n)}
    L = []
    for lab, r, g in prow:
        cells = [(f"\\textbf{{{f3(v)}}}" if g == "night_all" and v == nb[(h, k)] else f3(v))
                 for h in "AB" for k, v in enumerate(percls[r][g][h])]
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    (FINAL / "table_perclass.tex").write_text("\n".join(L) + "\n")

    # ---- table_classifier.tex ----
    have_cost = (FINAL / "cost_cpu.json").exists()
    cost_cpu = json.loads((FINAL / "cost_cpu.json").read_text()) if have_cost else None
    cost_gpu = json.loads((FINAL / "cost_cuda.json").read_text())
    keys = [("pred_offshelf", "MobileNetV2 off-the-shelf (500^2)"), ("pred_luma", "luminance classifier"),
            ("pred_finetuned", "MobileNetV2 fine-tuned (224^2)")]
    cstats = {}
    for k, _ in keys:
        for g, sets in (("day", ["day"]), ("night_synt", ["night_synt"]), ("night_kind", ["night_kind"]),
                        ("night_all", ["night_synt", "night_kind"])):
            rs = [r for r in clf if r["set"] in sets]
            acc = float(np.mean([r[k] == r["true"] for r in rs]))
            cstats[(k, g)] = {"accuracy": acc, "error": 1 - acc, "n": len(rs)}
    L = []
    for g, lab in (("day", "Day"), ("night_synt", "Twilight night"), ("night_kind", "KinD night"), ("night_all", "All nights")):
        L.append(f"{lab} & " + " & ".join(f"{f3(cstats[(k, g)]['accuracy'])} & " +
                                          ("--" if g == "day" else f3(cstats[(k, g)]['error'])) for k, _ in keys) + " \\\\")
    L.append("False-night (day) & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{f3(cstats[(k, 'day')]['error'])}}}" for k, _ in keys) + " \\\\")
    pm = cost_cpu["params"] if have_cost else None
    if have_cost:
      L.append(f"Params (M) / CPU (ms) & {pm['MobileNetV2'] / 1e6:.2f} & {cost_cpu['latency'][keys[0][1]]['mean_ms']:.1f} & "
             f"-- & {cost_cpu['latency']['luminance classifier']['mean_ms']:.2f} & {pm['MobileNetV2'] / 1e6:.2f} & "
             f"{cost_cpu['latency'][keys[2][1]]['mean_ms']:.1f} \\\\")
    (FINAL / "table_classifier.tex").write_text("\n".join(L) + "\n")

    # ---- table_cost.tex ----
    kc = json.loads((FINAL / "cost_kind_cpu.json").read_text())
    if not have_cost:   # CPU timings not finished yet: cost table written in the next run
        cost_cpu = {"latency": {}, "params": {}}
    ms = lambda d, k: (f"{d['latency'][k]['mean_ms']:.1f} $\\pm$ {d['latency'][k]['std_ms']:.1f}" if k in d["latency"] else "N/A")
    pmg = cost_gpu["params"]
    exp_p = sum(cost_gpu["params_experts"].values())
    full_p = pmg["task-trained enhancer"] + pmg["AnthropEco-Net"]
    pM = lambda p: "--" if p == 0 else f"{p / 1e6:.2f}"
    cost_rows = [("Luminance classifier", 0, "N/A (CPU op)", ms(cost_cpu, "luminance classifier")),
                 ("Task-trained enhancer (Ours)", pmg["task-trained enhancer"], ms(cost_gpu, "task-trained enhancer"), ms(cost_cpu, "task-trained enhancer")),
                 ("Zero-DCE (pretrained)", pmg["Zero-DCE (pretrained)"], ms(cost_gpu, "Zero-DCE (pretrained)"), ms(cost_cpu, "Zero-DCE (pretrained)")),
                 (r"KinD ($\rho=3$)", kc["params"], "N/A", ms(kc, "KinD rho=3")),
                 ("AnthropEco-Net (encoder + Head A + Head B)", pmg["AnthropEco-Net"], ms(cost_gpu, "AnthropEco-Net"), ms(cost_cpu, "AnthropEco-Net")),
                 ("Ecological experts + fusion$^\\dagger$", exp_p, ms(cost_gpu, "experts + fusion (BlockB.masks)"),
                  ms(cost_cpu, "experts + fusion (BlockB.masks)") if "experts + fusion (BlockB.masks)" in cost_cpu["latency"] else "N/A"),
                 ("Full new pipeline (classifier + Ours + AnthropEco-Net)", full_p, ms(cost_gpu, "full new pipeline"), ms(cost_cpu, "full new pipeline"))]
    (FINAL / "table_cost.tex").write_text("\n".join(f"{a} & {pM(b)} & {c} & {d} \\\\" for a, b, c, d in cost_rows) + "\n")

    # ---- table_resize.tex ----
    rz = {}
    L = []
    for s, lab in (("night_synt", "Twilight night"), ("night_kind", "KinD night")):
        Z = np.load(ENH / f"cms_test_{s}_resize.npz")
        assert [str(i) for i in Z["ids"]] == ids
        rz[s] = {"none": [float(miou(R[s][f"none__{h}"].sum(0))) for h in "AB"],
                 "resize_only": [float(miou(Z[h].sum(0))) for h in "AB"],
                 "kind3": [float(miou(R[s][f"kind3__{h}"].sum(0))) for h in "AB"]}
        for k, kl in (("none", "none"), ("resize_only", r"resize only ($713^2$ round trip)"), ("kind3", r"KinD ($\rho=3$)")):
            L.append(f"{lab} & {kl} & {f3(rz[s][k][0])} & {f3(rz[s][k][1])} \\\\")
    (FINAL / "table_resize.tex").write_text("\n".join(L) + "\n")

    # ---- ecological gate ----
    eco = {}
    for s in ("night_synt", "night_kind"):
        for o in ("none", "kind3", "zdce", "enh"):
            e = R[s]
            eco[(s, o)] = (float(e[f"eco_{o}__w_i"].sum() / e[f"eco_{o}__w_u"].sum()),
                           float(e[f"eco_{o}__n_i"].sum() / e[f"eco_{o}__n_u"].sum()))

    # ---- differences vs earlier reports ----
    diffs = []
    old_enh = json.loads((ENH / "test_summary.json").read_text())["bootstrap"]
    for s in ("night_synt", "night_kind"):
        for op in ("enh", "zdce", "kind3"):
            for h in "AB":
                o, nw = old_enh[s][op][h], boot[(op, "none", s, h)]
                old_s = f"{pts(o['delta'])} [{pts(o['ci95'][0])}, {pts(o['ci95'][1])}]"
                new_s = f"{pts(nw['delta'])} [{pts(nw['lo'])}, {pts(nw['hi'])}]"
                if old_s != new_s:
                    diffs.append(("../enhancer/RESULTS.md", f"{op} - none, {s}, Head {h}", old_s, new_s))
    old_v2 = json.loads((HERE / "results" / "bootstrap_gated_vs_never.json").read_text())
    for g in GROUPS:
        for h in "AB":
            o, nw = old_v2[g][h], boot[("enh", "none", g, h)]
            old_s = f"{pts(o['delta'])} [{pts(o['ci95'][0])}, {pts(o['ci95'][1])}]"
            new_s = f"{pts(nw['delta'])} [{pts(nw['lo'])}, {pts(nw['hi'])}]"
            if old_s != new_s:
                diffs.append(("pipeline_v2/RESULTS.md", f"gated Ours - never, {g}, Head {h}", old_s, new_s))
    old_res = json.loads((HERE / "results" / "results.json").read_text())["segmentation"]
    for g in GROUPS:
        for h in "AB":
            for row, rt in (("none", "never"), ("enh", "gated")):
                if abs(old_res[g][rt][f"head{h}_mIoU"] - point[row][g][h]) > 5e-5:
                    diffs.append(("pipeline_v2/RESULTS.md", f"{rt} {g} Head {h} mIoU", f"{old_res[g][rt][f'head{h}_mIoU']:.4f}",
                                  f"{point[row][g][h]:.4f}"))
    old_eval = {(r["set"], r["routing"]): r for r in csv.DictReader(open(JOURNAL / "results/eval/plots/metrics_table.csv"))}
    for g in GROUPS:
        for h in "AB":
            ov = float(old_eval[(g, "gated")][f"head{h}_mIoU"])
            if abs(ov - point["old"][g][h]) > 5e-5:
                diffs.append(("journal/results/eval (old pipeline)", f"gated {g} Head {h}", f"{ov:.4f}", f"{point['old'][g][h]:.4f}"))

    out = {"checks": checks, "point": point, "per_class": percls,
           "bootstrap": {f"{a}-{b}|{g}|{h}": v for (a, b, g, h), v in boot.items()},
           "n_routed": {r: {s: routed[r][s]["n_routed"] for s in SETS} for r in ROWS},
           "classifier": {f"{k}|{g}": v for (k, g), v in cstats.items()}, "resize": rz,
           "eco": {f"{s}|{o}": v for (s, o), v in eco.items()}, "diffs": diffs}
    (FINAL / "final_numbers.json").write_text(json.dumps(out, indent=2))

    # ---- markdown for the report ----
    M = ["### Operators (luminance rule, gated), Head A / Head B mIoU", "",
         "| operator | day | night_synt | night_kind | all nights | all images |", "|---|---|---|---|---|---|"]
    for r in ROWS:
        M.append(f"| {r} | " + " | ".join(f"{point[r][g]['A']:.3f} / {point[r][g]['B']:.3f}" for g in GROUPS) + " |")
    M += ["", "### Paired-bootstrap Δ (mIoU points) [95% CI]; * = CI excludes 0", "",
          "| comparison | head | day | night_synt | night_kind | all nights | all images |", "|---|---|---|---|---|---|---|"]
    for a, b in COMPARISONS:
        for h in "AB":
            M.append(f"| {a} − {b} | {h} | " + " | ".join(
                f"{pts(boot[(a, b, g, h)]['delta'])} [{pts(boot[(a, b, g, h)]['lo'])}, {pts(boot[(a, b, g, h)]['hi'])}]"
                f"{' *' if boot[(a, b, g, h)]['excludes_zero'] else ''}" for g in GROUPS) + " |")
    M += ["", "### Per-class IoU", "", "| row | " + " | ".join(A_NAMES) + " | " + " | ".join(B_NAMES) + " |",
          "|---|" + "---|" * 8]
    for lab, r, g in prow:
        M.append(f"| {lab} | " + " | ".join(f"{v:.3f}" for h in "AB" for v in percls[r][g][h]) + " |")
    M += ["", "### Classifiers (test)", "", "| set | off-the-shelf acc / err | luminance acc / err | fine-tuned acc / err |", "|---|---|---|---|"]
    for g in ("day", "night_synt", "night_kind", "night_all"):
        M.append(f"| {g} | " + " | ".join(f"{cstats[(k, g)]['accuracy']:.3f} / {cstats[(k, g)]['error']:.3f}" for k, _ in keys) + " |")
    M += ["(err = false-night rate on day, false-day rate on night sets)", "", "### Cost", "",
          "| stage | params (M) | H200 (ms) | CPU (ms) |", "|---|---|---|---|"]
    tex_pm = " $\\pm$ "
    M += [f"| {a} | {pM(b)} | {c.replace(tex_pm, ' ± ')} | {d.replace(tex_pm, ' ± ')} |" for a, b, c, d in cost_rows]
    M += ["", "### Resize control", "", "| set | none | resize only | KinD ρ=3 |", "|---|---|---|---|"]
    for s in rz:
        M.append(f"| {s} | " + " | ".join(f"{rz[s][k][0]:.3f} / {rz[s][k][1]:.3f}" for k in ("none", "resize_only", "kind3")) + " |")
    M += ["", "### Ecological gates (IoU with the day prediction)", "", "| set | operator | water | natural |", "|---|---|---|---|"]
    for (s, o), (wv, nv) in eco.items():
        M.append(f"| {s} | {o} | {wv:.3f} | {nv:.3f} |")
    M += ["", "### Checks", ""] + [f"- {k}: {v}" for k, v in checks.items()]
    M += ["", "### Differences vs earlier reports", "", "| source | quantity | earlier | now |", "|---|---|---|---|"]
    M += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in diffs]
    (FINAL / "report_tables.md").write_text("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    main()
