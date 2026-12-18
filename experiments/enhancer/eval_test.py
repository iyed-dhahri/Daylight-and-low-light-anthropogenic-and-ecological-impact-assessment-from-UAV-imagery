#!/usr/bin/env python
"""Step 5 (run once): the 450 test ids, original files (day / night_synt / night_kind), evaluate.py protocol.

Per image and operator, confusion matrices for Head A and Head B:
  none   : recomputed; must equal ../sweep/results/cms_test_<set>.npz 'none' (checked, else abort)
  kind3  : KinD rho=3, reused from ../sweep (same protocol, verified identical 'none' path)
  zdce   : official pretrained Zero-DCE (night sets)
  enh    : selected task-trained enhancer (all three sets; day needed for gated / always routing)
Ecological gates: per image, intersection / union between the Head A water mask (and the Head B natural
mask) predicted on the processed night image and the same mask predicted on the day image (none), at 1024.

Writes results/test_cms_<set>.npz and results/test_meta.json. Routing / bootstrap / tables: report.py.
"""
import json
import time

import numpy as np
import torch

import common as C
import evalcore as E
from enhancer import DCENet, ZeroDCEOfficial

WATER, NATURAL = 4, 0


def main():
    dev = "cuda"
    sel = json.loads((C.RESULTS / "selection.json").read_text())["selected"]
    seg = C.load_frozen_seg(dev)
    sha0 = C.checksum(seg)
    enh = DCENet().to(dev)
    ck = torch.load(C.HERE / "runs" / sel / "best.pt", map_location=dev)
    enh.load_state_dict(ck["model"]); enh.eval()
    zd = ZeroDCEOfficial().to(dev)
    ops = {"enh": lambda rgb: C.apply_enhancer(enh, rgb, dev), "zdce": lambda rgb: C.apply_enhancer(zd, rgb, dev)}
    ids = C.sl.split_ids("test")
    sweep = {s: C.sl.load_cms("test", s)[0] for s in ("day", "night_synt", "night_kind")}

    res = {s: {} for s in ("day", "night_synt", "night_kind")}
    eco = {s: {} for s in ("night_synt", "night_kind")}
    t0, timing = time.time(), {}
    with torch.no_grad():
        for k, sid in enumerate(ids):
            gt = E.load_gt("test", sid)
            day = C.pl.load_rgb(C.sl.image_path("test", "day", sid))
            day_masks = None
            for subset in ("day", "night_synt", "night_kind"):
                rgb = day if subset == "day" else C.pl.load_rgb(C.sl.image_path("test", subset, sid))
                names = ["none", "enh"] if subset == "day" else ["none", "zdce", "enh"]
                for op in names:
                    ts = time.perf_counter()
                    x = rgb if op == "none" else ops[op](rgb)
                    d_p, m_p = E.predict(seg, x, dev)
                    timing.setdefault(f"{subset}/{op}", []).append(time.perf_counter() - ts)
                    a, b = E.cms(d_p, m_p, gt, dev)
                    r = res[subset].setdefault(op, {"A": [], "B": []})
                    r["A"].append(a); r["B"].append(b)
                    pw, pn = d_p.argmax(1)[0] == WATER, m_p.argmax(1)[0] == NATURAL
                    if subset == "day" and op == "none":
                        day_masks = (pw, pn)
                    elif subset != "day":
                        e = eco[subset].setdefault(op, {k_: [] for k_ in ("w_i", "w_u", "n_i", "n_u")})
                        e["w_i"].append(int((pw & day_masks[0]).sum())); e["w_u"].append(int((pw | day_masks[0]).sum()))
                        e["n_i"].append(int((pn & day_masks[1]).sum())); e["n_u"].append(int((pn | day_masks[1]).sum()))
            if (k + 1) % 25 == 0:
                print(f"  {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)

    meta = {"selected": sel, "epoch": ck["epoch"], "seg_sha256": [sha0, C.checksum(seg)], "versions": C.versions(),
            "seconds": time.time() - t0, "mean_s_per_image": {k: float(np.mean(v)) for k, v in timing.items()}}
    for subset, r in res.items():
        arr = {"ids": np.array(ids)}
        for op, v in r.items():
            arr[f"{op}__A"], arr[f"{op}__B"] = np.stack(v["A"]), np.stack(v["B"])
        same = bool(np.array_equal(arr["none__A"], sweep[subset]["none"]["A"]) and
                    np.array_equal(arr["none__B"], sweep[subset]["none"]["B"]))
        meta[f"{subset}_none_identical_to_sweep"] = same
        if not same:
            raise SystemExit(f"{subset}: 'none' differs from the sweep -> protocol mismatch, stopping")
        if subset != "day":
            arr["kind3__A"], arr["kind3__B"] = sweep[subset]["kind_r3"]["A"], sweep[subset]["kind_r3"]["B"]
            for op, e in eco[subset].items():
                for k_, v in e.items():
                    arr[f"eco_{op}__{k_}"] = np.array(v)
        np.savez(C.RESULTS / f"test_cms_{subset}.npz", **arr)
        for op in [o for o in ("none", "kind3", "zdce", "enh") if f"{o}__A" in arr]:
            print(f"[test/{subset}] {op:6s} A {E.miou(arr[op + '__A'].sum(0)):.4f}  B {E.miou(arr[op + '__B'].sum(0)):.4f}")
    (C.RESULTS / "test_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
