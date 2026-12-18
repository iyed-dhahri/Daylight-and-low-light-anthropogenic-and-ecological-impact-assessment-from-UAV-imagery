#!/usr/bin/env python
"""Numeric sections of RESULTS.md, built only from files written by the other scripts.
Writes results/report_tables.md; RESULTS.md quotes it and adds the narrative."""
import csv
import json

import sweep_lib as sl

def f3(x):
    return f"{x:.3f}"

def main():
    L = []
    rep = json.loads((sl.RESULTS / "reproduction.json").read_text())
    L += ["### (a) Reproduction (test, 450 images)", "",
          "| images | Head A | target | Δ | Head B | target | Δ | within ±0.005 |", "|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        L.append(f"| {r['set']}, {r['variant']} | {r['headA']:.4f} | {r['target_A']:.3f} | {r['dA']:+.4f} | "
                 f"{r['headB']:.4f} | {r['target_B']:.3f} | {r['dB']:+.4f} | {'yes' if r['within_tol'] else 'NO'} |")
    L.append("")
    diag = []
    for s, desc in (("night_synt_regen", "generator re-run (area 512 → filter → imwrite)"),
                    ("night_synt_proxy512", "DATA_ALL full-res twilight downsampled to 512")):
        try:
            r, _ = sl.load_cms("test", s)
        except FileNotFoundError:
            continue
        for v in ("none", "kind_r3"):
            if v in r:
                diag.append(f"| {desc} | {v} | {sl.miou(r[v]['A'].sum(0)):.4f} | {sl.miou(r[v]['B'].sum(0)):.4f} |")
    if diag:
        L += ["Twilight renderings for validation, checked on test against the original files "
              "(targets: none 0.519 / 0.636, KinD ρ=3 0.452 / 0.599):", "",
              "| rendering | variant | Head A | Head B |", "|---|---|---|---|"] + diag + [""]

    rows = list(csv.DictReader(open(sl.RESULTS / "sweep_validation.csv")))
    sel = json.loads((sl.RESULTS / "selection.json").read_text())
    L += [f"### (b) Validation sweep ({sel['n_val']} images; target luma for renorm. = {sel['day_val_luma']:.2f})", "",
          "| variant | ρ | α | renorm | synt A | synt B | kind A | kind B | luma synt | luma kind | criterion |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = "**" if r["variant"] == sel["selected"] else ""
        L.append(f"| {b}{r['variant']}{b} | {r['ratio']} | {r['alpha']} | {r['renorm']} | {f3(float(r['synt_A']))} | "
                 f"{f3(float(r['synt_B']))} | {f3(float(r['kind_A']))} | {f3(float(r['kind_B']))} | "
                 f"{float(r['mean_luma_synt']):.1f} | {float(r['mean_luma_kind']):.1f} | {float(r['criterion']):.4f} |")
    L += ["", f"Selected: **{sel['selected']}** (criterion {sel['criterion']:.4f}; none {sel['none_criterion']:.4f}; "
          f"margin {sel['margin_over_none']:+.4f}; runner-up {sel['runner_up']} {sel['runner_up_criterion']:.4f}).", ""]

    by = {r["variant"]: {k: float(v) for k, v in r.items() if k.endswith(("_A", "_B"))} for r in rows}
    L += ["### (f) Does renormalization close the gap at ρ = 3? (validation)", "",
          "| set / head | none | KinD ρ=3 | KinD+renorm ρ=3 | gap closed |", "|---|---|---|---|---|"]
    for tag, nm in (("synt", "night_synt"), ("kind", "night_kind")):
        for h in "AB":
            n, k, rn = by["none"][f"{tag}_{h}"], by["kind_r3"][f"{tag}_{h}"], by["kindrn_r3"][f"{tag}_{h}"]
            frac = (rn - k) / (n - k) if abs(n - k) > 1e-9 else float("nan")
            L.append(f"| {nm} / {h} | {f3(n)} | {f3(k)} | {f3(rn)} | {100 * frac:.0f}% |")
    L.append("")

    tr = json.loads((sl.RESULTS / "test_results.json").read_text())
    s_ = tr["selected"]
    L += [f"### (d) Test (450 images): selected = {s_}", "",
          f"Day: Head A {tr['day']['A']:.4f}, Head B {tr['day']['B']:.4f}.", "",
          "| set | head | none | KinD ρ=3 | selected | selected − none | 95% paired-bootstrap CI | CI excludes 0 |",
          "|---|---|---|---|---|---|---|---|"]
    for s in sl.NIGHT_SETS:
        m, b = tr[s]["mIoU"], tr[s]["selected_minus_none"]
        for h in "AB":
            lo, hi = b[h]["ci95"]
            L.append(f"| {s} | {h} | {m['none'][h]:.4f} | {m['kind_r3'][h]:.4f} | {m[s_][h]:.4f} | "
                     f"{b[h]['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {'yes' if b[h]['excludes_zero'] else 'no'} |")
    L += ["", "Supplementary (not used for selection), same resamples: KinD ρ=3 − none", "",
          "| set | head | KinD ρ=3 − none | 95% paired-bootstrap CI | CI excludes 0 |", "|---|---|---|---|---|"]
    for s in sl.NIGHT_SETS:
        for h in "AB":
            k = tr[s]["kind_r3_minus_none"][h]
            L.append(f"| {s} | {h} | {k['delta']:+.4f} | [{k['ci95'][0]:+.4f}, {k['ci95'][1]:+.4f}] | "
                     f"{'yes' if k['excludes_zero'] else 'no'} |")
    L.append("")
    L += ["Mean luma of Block B inputs (test): " + "; ".join(
        f"{s} " + ", ".join(f"{c} {tr[s]['mIoU'][c]['luma']:.1f}" for c in tr[s]["mIoU"]) for s in sl.NIGHT_SETS), ""]

    L += ["### (g) Runtime", "", "| split | sets | variants | GPU | seconds per set |", "|---|---|---|---|---|"]
    for line in open(sl.LOGS / "timing.jsonl"):
        t = json.loads(line)
        L.append(f"| {t['split']} | {', '.join(t['sets'])} | {len(t['variants'])} | {t['gpu']} | "
                 + ", ".join(f"{k}: {v['seconds']:.0f}" for k, v in t["timing"].items()) + " |")
    L.append("")
    (sl.RESULTS / "report_tables.md").write_text("\n".join(L))
    print("\n".join(L))

if __name__ == "__main__":
    main()
