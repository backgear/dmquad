"""Tabulate run results: python scripts/summarize.py RUNS_DIR [--sweep]

One row per run with results.json: DM recall, false positives per frame and
corner error on synthetic val (at THR) and on the user's real crops, plus
recall at the loosest threshold that keeps false positives per frame under 1.
Corner error is a fraction of the code's side (0.1 = 1 module on a 10x10).
"""
import json
import sys
from pathlib import Path


def best_loose(v):
    ok = [r for r in v.get("sweep", []) if r["fp_per_frame"] <= 1.0]
    return max(ok, key=lambda r: r["recall"]) if ok else None


def main():
    root = Path(sys.argv[1])
    rows = []
    for f in sorted(root.glob("*/results.json")):
        r = json.loads(f.read_text())
        v, c = r["val"], r["crops"]
        b = c.get("base", {}); j = c.get("jitter", {}); n = c.get("neg", {})
        bl = best_loose(v)
        rows.append((f.parent.name, r["steps"], v["recall"], v["fp_per_frame"], v["corner_err_median"],
                     bl["recall"] if bl else float("nan"), bl["thr"] if bl else float("nan"),
                     b.get("recall", 0), b.get("corner_err", 0), j.get("recall", 0), n.get("fp_per_crop", 0)))
    h = ("run", "steps", "val rec", "val fp/fr", "val cornerr", "rec@fp<=1", "thr", "crop rec", "crop cornerr", "jit rec", "neg fp/crop")
    print("| " + " | ".join(h) + " |"); print("|" + "---|" * len(h))
    for r in rows:
        print("| " + " | ".join(r[0:1] + tuple(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r[1:])) + " |")


if __name__ == "__main__":
    main()
