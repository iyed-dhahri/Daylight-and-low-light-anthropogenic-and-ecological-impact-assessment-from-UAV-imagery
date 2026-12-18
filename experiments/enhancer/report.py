#!/usr/bin/env python
"""Tables, routing, bootstrap CIs and the ecological-gate stability, from saved results only.

Routing (task-trained enhancer, per image: enhancer if routed else none):
  never, gated (off-the-shelf MobileNetV2 / luminance rule / fine-tuned MobileNetV2), oracle, always.
Bootstrap: 2000 resamples of the 450 image indices (seed 0), shared by every comparison within a set,
mIoU recomputed from summed per-image confusion matrices; 95% CI = 2.5 / 97.5 percentiles.

Writes results/{table_main,table_routing,table_classifier,table_resize}.tex, results/test_summary.json,
results/report_tables.md.
"""
import csv
import json

import numpy as np

import common as C

N_BOOT = 2000
SETS = ("day", "night_synt", "night_kind")
NIGHT = ("night_synt", "night_kind")
SET_TEX = {"day": "Day", "night_synt": "Twilight night", "night_kind": "KinD night"}
CLF = {"pred_offshelf": "MobileNetV2 (off-the-shelf)", "pred_luma": "luminance rule",
       "pred_finetuned": "MobileNetV2 (fine-tuned)"}


def miou_b(cms):
    inter = np.diagonal(cms, axis1=-2, axis2=-1)
    union = cms.sum(-1) + cms.sum(-2) - inter
    return (inter / np.maximum(union, 1e-9)).mean(-1)


def f3(v):
    return f"{v:.3f}".lstrip("0") if v >= 0 else f"-{abs(v):.3f}".replace("-0.", "-.")


def pts(v):
    return f"{100 * v:+.1f}"


def main():
    R = {s: dict(np.load(C.RESULTS / f"test_cms_{s}.npz")) for s in SETS}
    ids = list(R["day"]["ids"])
    preds = {(r["id"], r["set"]): r for r in csv.DictReader(open(C.RESULTS / "classifier_preds_test.csv"))}
    out = {"n": len(ids), "mIoU": {}, "routing": {}, "bootstrap": {}, "eco": {}}

    for s in SETS:
        out["mIoU"][s] = {op: [C.sl.miou(R[s][f"{op}__A"].sum(0)), C.sl.miou(R[s][f"{op}__B"].sum(0))]
                          for op in ("none", "kind3", "zdce", "enh") if f"{op}__A" in R[s]}

    # ---- routing for the task-trained enhancer ----
    routings = {"never": lambda s, i: False, "gated_offshelf": None, "gated_luma": None, "gated_finetuned": None,
                "oracle": lambda s, i: s != "day", "always": lambda s, i: True}
    for rt in routings:
        out["routing"][rt] = {}
        for s in SETS:
            if rt.startswith("gated"):
                key = "pred_" + rt.split("_", 1)[1]
                mask = np.array([preds[(i, s)][key] == "night" for i in ids])
            else:
                mask = np.array([routings[rt](s, i) for i in ids])
            v = {h: np.where(mask[:, None, None], R[s][f"enh__{h}"], R[s][f"none__{h}"])
                 for h in "AB"}
            out["routing"][rt][s] = {"A": C.sl.miou(v["A"].sum(0)), "B": C.sl.miou(v["B"].sum(0)),
                                     "n_enhanced": int(mask.sum())}

    # ---- paired bootstrap (oracle routing on night sets = operator applied to every image) ----
    rng = np.random.default_rng(C.SEED)
    for s in NIGHT:
        n = len(ids)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        W = np.zeros((N_BOOT, n)); np.add.at(W, (np.repeat(np.arange(N_BOOT), n), idx.ravel()), 1)
        out["bootstrap"][s] = {}
        for op in ("enh", "zdce", "kind3"):
            out["bootstrap"][s][op] = {}
            for h in "AB":
                c = R[s]["none__" + h].shape[-1]
                bo = miou_b((W @ R[s][f"{op}__{h}"].reshape(n, -1)).reshape(N_BOOT, c, c))
                bn = miou_b((W @ R[s][f"none__{h}"].reshape(n, -1)).reshape(N_BOOT, c, c))
                lo, hi = np.percentile(bo - bn, [2.5, 97.5])
                d = out["mIoU"][s][op]["AB".index(h)] - out["mIoU"][s]["none"]["AB".index(h)]
                out["bootstrap"][s][op][h] = {"delta": d, "ci95": [float(lo), float(hi)],
                                              "excludes_zero": bool(lo > 0 or hi < 0)}

    # ---- ecological gates vs day prediction ----
    for s in NIGHT:
        out["eco"][s] = {}
        for op in ("none", "zdce", "enh"):
            e = R[s]
            out["eco"][s][op] = {"water_IoU_vs_day": float(e[f"eco_{op}__w_i"].sum() / max(e[f"eco_{op}__w_u"].sum(), 1)),
                                 "natural_IoU_vs_day": float(e[f"eco_{op}__n_i"].sum() / max(e[f"eco_{op}__n_u"].sum(), 1))}

    # ---- table_main.tex ----
    L = [f"Day & none & {f3(out['mIoU']['day']['none'][0])} & {f3(out['mIoU']['day']['none'][1])} \\\\"]
    ops = [("none", "none"), ("kind3", r"KinD ($\rho=3$)"), ("zdce", "Zero-DCE (pretrained)"),
           ("enh", "task-trained enhancer")]
    for s in NIGHT:
        m = out["mIoU"][s]
        best = [max(m[o][h] for o, _ in ops) for h in (0, 1)]
        for o, lab in ops:
            L.append(f"{SET_TEX[s]} & {lab} & " + " & ".join(
                (f"\\textbf{{{f3(m[o][h])}}}" if m[o][h] == best[h] else f3(m[o][h])) for h in (0, 1)) + " \\\\")
            if o != "none":
                b = out["bootstrap"][s][o]["A"]
                L.append(f" & & \\scriptsize ${pts(b['delta'])}$ [${pts(b['ci95'][0])}$, ${pts(b['ci95'][1])}$] & \\\\")
    (C.RESULTS / "table_main.tex").write_text("\n".join(L) + "\n")

    # ---- table_routing.tex ----
    RT = {"never": "never", "gated_offshelf": "gated (MobileNetV2, off-the-shelf)", "gated_luma": "gated (luminance rule)",
          "gated_finetuned": "gated (MobileNetV2, fine-tuned)", "oracle": "oracle", "always": "always"}
    L = [f"{lab} & " + " & ".join(f"{f3(out['routing'][rt][s]['A'])} / {f3(out['routing'][rt][s]['B'])}" for s in SETS)
         + " \\\\" for rt, lab in RT.items()]
    (C.RESULTS / "table_routing.tex").write_text("\n".join(L) + "\n")

    # ---- table_classifier.tex ----
    cj = json.loads((C.RESULTS / "classifiers.json").read_text())
    L = []
    for g, lab in (("day", "Day"), ("night_synt", "Twilight night"), ("night_kind", "KinD night"), ("all_nights", "All nights")):
        cells = []
        for k in CLF:
            t = cj["test"][k][g]
            cells += [f3(t["accuracy"]), "--" if g == "day" else f3(t["false_day_rate"])]
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    lat = cj["latency"]
    L.append(f"Params / CPU ms & {cj['params']['offshelf'] / 1e6:.2f}M & {lat['offshelf_cpu_ms_500']:.1f} & "
             f"0 & {lat['luma_rule_cpu_ms_1024_input']:.2f} & {cj['params']['finetuned'] / 1e6:.2f}M & "
             f"{lat['finetuned_cpu_ms_224']:.1f} \\\\")
    (C.RESULTS / "table_classifier.tex").write_text("\n".join(L) + "\n")

    # ---- table_resize.tex ----
    s0 = json.loads((C.RESULTS / "step0_resize.json").read_text())
    L = []
    for s in NIGHT:
        for k, lab in (("none", "none"), ("resize_only", r"resize only ($713^2$ round trip)"), ("kind_r3", r"KinD ($\rho=3$)")):
            L.append(f"{SET_TEX[s]} & {lab} & {f3(s0[s][k][0])} & {f3(s0[s][k][1])} \\\\")
    (C.RESULTS / "table_resize.tex").write_text("\n".join(L) + "\n")

    (C.RESULTS / "test_summary.json").write_text(json.dumps(out, indent=2))

    # ---- markdown tables for RESULTS.md ----
    M = ["#### Test mIoU (oracle routing on night sets)", "", "| set | operator | Head A | Head B | ΔA [95% CI] | ΔB [95% CI] |",
         "|---|---|---|---|---|---|"]
    for s in SETS:
        for o in ("none", "kind3", "zdce", "enh"):
            if o not in out["mIoU"][s]:
                continue
            a, b = out["mIoU"][s][o]
            ci = ""
            if s != "day" and o != "none":
                bb = out["bootstrap"][s][o]
                ci = " | ".join(f"{pts(bb[h]['delta'])} [{pts(bb[h]['ci95'][0])}, {pts(bb[h]['ci95'][1])}]"
                                f"{' *' if bb[h]['excludes_zero'] else ''}" for h in "AB")
            else:
                ci = " | "
            M.append(f"| {s} | {o} | {a:.4f} | {b:.4f} | {ci} |")
    M += ["", "(Δ in mIoU points vs none; * = CI excludes 0)", "", "#### Routing (task-trained enhancer), Head A / Head B",
          "", "| routing | day | night_synt | night_kind |", "|---|---|---|---|"]
    for rt in RT:
        M.append(f"| {rt} | " + " | ".join(f"{out['routing'][rt][s]['A']:.4f} / {out['routing'][rt][s]['B']:.4f} "
                                           f"(n={out['routing'][rt][s]['n_enhanced']})" for s in SETS) + " |")
    M += ["", "#### Ecological gates: IoU with the day prediction", "", "| set | operator | water (Head A) | natural (Head B) |",
          "|---|---|---|---|"]
    for s in NIGHT:
        for o, e in out["eco"][s].items():
            M.append(f"| {s} | {o} | {e['water_IoU_vs_day']:.4f} | {e['natural_IoU_vs_day']:.4f} |")
    (C.RESULTS / "report_tables.md").write_text("\n".join(M) + "\n")
    print("\n".join(M))


if __name__ == "__main__":
    main()
