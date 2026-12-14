"""Run dmquad on the labelled photos: codes found, corner error, other finds, time per photo.

python scripts/check_dmquad.py [--backend B] [--workers N] [--no-cascade] [--model M]
Corner error is mean corner distance in modules, against the hand labels.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dmquad

ap = argparse.ArgumentParser()
ap.add_argument("--eval", type=Path, default=Path("/mnt/backup/Models/dmnn/eval"))
ap.add_argument("--model", default="dm")
ap.add_argument("--backend")
ap.add_argument("--workers", type=int)
ap.add_argument("--no-cascade", action="store_true")
a = ap.parse_args()
locate = dmquad.Locator(a.model, backend=a.backend, workers=a.workers, cascade=not a.no_cascade)
errs, tape, n, found, other, secs = [], [], 0, 0, 0, []
for photo, labels in json.load(open(a.eval / "labels.json")).items():
    img = cv2.imread(str(a.eval / "photos" / photo))
    t = time.time()
    codes = locate(img)
    secs.append(time.time() - t)
    want = [l for l in labels if l["kind"] == "dm" and l.get("covered", 0) <= 50]
    all_dm = [np.asarray(l["corners"], float) for l in labels]
    for l in want:
        gt = np.asarray(l["corners"], float)
        d = gt - gt.mean(0)
        gt = gt[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
        side = np.linalg.norm(np.roll(gt, -1, 0) - gt, axis=1).mean()
        n += 1
        near = [c for c in codes if np.linalg.norm(c.centre - gt.mean(0)) < 0.3 * side]
        if near:
            found += 1
            c = max(near, key=lambda c: c.score)
            e = min(np.linalg.norm(np.roll(c.corners, k, 0) - gt, axis=1).mean() for k in range(4)) / side * l["n"]
            errs.append(e)
    other += sum(not any(np.linalg.norm(c.centre - q.mean(0)) < 0.6 * np.linalg.norm(q[1] - q[0]) for q in all_dm) for c in codes)
print(f"backend {locate.backend}, workers {locate.workers}: found {found}/{n}, corner error median {np.median(errs):.2f} "
      f"p90 {np.percentile(errs, 90):.2f} worst {max(errs):.2f} modules, {other} other finds, {np.median(secs):.2f} s/photo median, {max(secs):.2f} max")
