"""Check the synthetic generator's labels against its own pixels.

    python scripts/check_synth.py [N_FRAMES] [--clean]

For every clearly visible single-region code, rectify the frame with the
label corners and ask two questions the generator cannot cheat on:

  size   does the independent module-count estimator (dmnn.dmsize) recover
         the true n?  A wrong corner or wrong geometry smears the grid.
  order  is the solid L on the labelled left and bottom edges?  The solid
         edges show little alternation; the dotted ones show a lot.

Only codes large and frontal enough for the estimator to be reliable are
checked (>= 5 px per module, tilt < 40, visible >= 0.95, not blurred past
use), so a failure here points at the labels, not at the estimator.
Also reports generation speed.
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import dmsize, synth  # noqa: E402


CLEAN = False


def alternation(sq, n):
    """Mean per-edge std of per-module brightness along each edge: solid
    edges ~0, dotted edges high.  Returns (left, bottom, top, right)."""
    S = sq.shape[0]
    m = S / n
    a, b = int(0.25 * m), int(0.75 * m)

    def alt(v):
        return np.std([v[int(k * m):int((k + 1) * m)].mean() for k in range(1, n - 1)])
    return (alt(sq[:, a:b].mean(1)), alt(sq[S - b:S - a, :].mean(0)),
            alt(sq[a:b, :].mean(0)), alt(sq[:, S - b:S - a].mean(1)))


def work(seed):
    img, labels = synth.make_frame(seed, clean=CLEAN)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    out = []
    for l in labels:
        if l["cls"] != "dm" or l["visible"] < 0.95 or l["px_per_module"] < 5 or l["tilt"] > 40:
            continue
        q = np.float32(l["quad"])
        if q.min() < 0 or q.max() > synth.OUT:
            continue
        n_est, margin = dmsize.estimate(gray, q, min_margin=0.0, sizes=dmsize.SINGLE_REGION)
        sq = dmsize.rectify(gray, q, 300).astype(float)
        aL, aB, aT, aR = alternation(sq, l["n"])
        out.append((l["n"], n_est, margin, (aL + aB) / 2 < (aT + aR) / 2))
    return out


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    CLEAN = "--clean" in sys.argv
    t = time.time()
    with Pool(6) as p:
        rows = [r for rs in p.map(work, range(1000, 1000 + N), chunksize=4) for r in rs]
    dt = time.time() - t
    print(f"{N} frames in {dt:.1f}s ({N / dt:.1f} frames/s on 6 procs, includes checking); "
          f"{len(rows)} codes checked")
    ok = np.array([r[0] == r[1] for r in rows])
    print(f"size recovered: {ok.mean() * 100:.1f}%")
    for n in sorted({r[0] for r in rows}):
        sel = [r for r in rows if r[0] == n]
        print(f"   n={n:2d}: {sum(r[0] == r[1] for r in sel)}/{len(sel)}")
    wrong = [r for r in rows if r[0] != r[1]]
    print("   confident-but-wrong (margin>=0.3):", sum(r[2] >= 0.3 for r in wrong))
    print(f"L on left+bottom: {np.mean([r[3] for r in rows]) * 100:.1f}%")
