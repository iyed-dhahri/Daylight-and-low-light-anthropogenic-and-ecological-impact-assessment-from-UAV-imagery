#!/usr/bin/env python
"""Step 2: compare test-split mIoU (none / KinD ratio 3) with the earlier evaluation's values."""
import json

import sweep_lib as sl

TARGETS = {  # (set, variant): (Head A, Head B) as given in the task
    ("day", "none"): (0.763, 0.871),
    ("night_synt", "none"): (0.519, 0.636),
    ("night_synt", "kind_r3"): (0.452, 0.599),
    ("night_kind", "none"): (0.607, 0.777),
    ("night_kind", "kind_r3"): (0.585, 0.747),
}
TOL = 0.005


def main():
    rows, ok = [], True
    for (subset, var), (ta, tb) in TARGETS.items():
        r, ids = sl.load_cms("test", subset)
        a, b = sl.miou(r[var]["A"].sum(0)), sl.miou(r[var]["B"].sum(0))
        good = abs(a - ta) <= TOL and abs(b - tb) <= TOL
        ok &= good
        rows.append({"set": subset, "variant": var, "n": len(ids), "headA": a, "headB": b,
                     "target_A": ta, "target_B": tb, "dA": a - ta, "dB": b - tb, "within_tol": good})
        print(f"{subset:11s} {var:8s} A {a:.4f} (target {ta:.3f}, d {a - ta:+.4f})  "
              f"B {b:.4f} (target {tb:.3f}, d {b - tb:+.4f})  {'OK' if good else 'FAIL'}")
    (sl.RESULTS / "reproduction.json").write_text(json.dumps({"tolerance": TOL, "all_ok": ok, "rows": rows}, indent=2))
    print("ALL WITHIN TOLERANCE" if ok else "REPRODUCTION FAILED")


if __name__ == "__main__":
    main()
