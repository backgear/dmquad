"""Tables for the overnight runs: python scripts/summarize_night.py RUNS_DIR

Patch runs (results.json with args.steps and val.by_n): the settings that differ from the default,
median / p90 corner error as a fraction of the side, share within one / half a module, and median
modules by code size.  Cascade runs (--fine) are scored on their own near-aligned patches, so their
numbers are not comparable with the others; judge them with scripts/dmrs_eval.py --fine.
Dense runs (results.json with crops): recall, false positives, corner error, and recall interpolated at
0.3 and 1 false positives per frame from the threshold sweep (the number that does not depend on where
the threshold happens to sit), plus real-crop recall.
"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
DEF = {"width": 1.0, "lr": 2e-3, "seed": 0, "mod_alpha": 0.0, "aux_w": 1.0, "jit_c": 0.12, "jit_s": 0.3, "P": 128, "side": 64.0, "fine": False}


def recall_at(sweep, fp):
    pts = sorted(((r["fp_per_frame"], r["recall"]) for r in sweep if r["fp_per_frame"] > 0))
    if not pts:
        return float("nan")
    xs, ys = np.log([p[0] for p in pts]), [p[1] for p in pts]
    return float(np.interp(np.log(fp), xs, ys))


patch, dense = [], []
for f in sorted(root.glob("*/results.json")):
    r = json.load(open(f)); a = r.get("args", {})
    (dense if "crops" in r else patch).append((f.parent.name, r, a))

if patch:
    print("PATCH RUNS   (corner error: fraction of the side; modules by code size)")
    print(f"{'run':14s} {'steps':>6s} {'changes':34s} {'median':>7s} {'p90':>6s} {'<1mod':>6s} {'<.5mod':>6s}   10x10  14   18   22   26   (median modules)")
    for name, r, a in patch:
        v = r["val"]
        ch = " ".join(f"{k}={a[k]}" for k, d in DEF.items() if k in a and a[k] != d and not (k == "side" and a.get("P", 128) == 128))
        bn = v.get("by_n", {})
        sz = " ".join(f"{bn[str(n)]['median_modules']:5.2f}" if str(n) in bn else "    -" for n in (10, 14, 18, 22, 26))
        print(f"{name:14s} {a.get('steps', 0):6d} {ch[:34]:34s} {v['corner_err_median']:7.4f} {v['corner_err_p90']:6.3f} {v['within_1_module']:6.3f} {v['within_half_module']:6.3f}   {sz}")
if dense:
    print("\nDENSE RUNS   (stage 1)")
    print(f"{'run':14s} {'steps':>6s} {'changes':30s} {'recall':>7s} {'fp/fr':>6s} {'corner':>7s} {'rec@fp.3':>9s} {'rec@fp1':>8s} {'crop rec':>9s} {'jit fp/crop':>11s}")
    for name, r, a in dense:
        v = r["val"]; c = r["crops"]; sw = v.get("sweep", [])
        ch = " ".join(f"{k}={a[k]}" for k in ("width", "lr", "seed", "cw", "steps", "distractors", "rel_loss", "mosaic") if k in a and str(a[k]) not in ("1.0", "0.002", "0", "2.0", "negative", "False", "1", "12000"))
        print(f"{name:14s} {r.get('steps', 0):6d} {ch[:30]:30s} {v['recall']:7.3f} {v['fp_per_frame']:6.3f} {v['corner_err_median']:7.4f} {recall_at(sw, 0.3):9.3f} {recall_at(sw, 1.0):8.3f} "
              f"{c['base']['recall']:9.3f} {c['jitter']['fp_per_crop']:11.2f}")
