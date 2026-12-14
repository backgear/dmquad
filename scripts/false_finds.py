"""What does a dense net report where no code was drawn?  Contact sheet of those finds.

python scripts/false_finds.py DENSE.pt OUT.png [--bg photo|procedural] [--n 1000] [--thr 0.3]

A find is false if its centre lies on no labelled code of any kind.  Each is classed by what zxing
reads in the crop, since a background may carry codes of its own that the labels do not list.
"""
import argparse
import collections
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import zxingcpp
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E

ap = argparse.ArgumentParser()
ap.add_argument("dense")
ap.add_argument("out")
ap.add_argument("--bg", default="photo", choices=["photo", "procedural"])
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--thr", type=float, default=0.3)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000 and r["bg"].split(":")[0] == a.bg]
recs = recs[::max(1, len(recs) // a.n)][:a.n]
net = E.load_net(a.dense, dev).eval()
kinds, cells = collections.Counter(), []
for r, (x, *_) in zip(recs, DataLoader(D.SynthDataset(recs, train=False), batch_size=None, num_workers=6)):
    with torch.no_grad():
        dets = E.decode(*net(x[None].to(dev)), a.thr, head=net.head_kind)[0]
    img = (x[:3].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[..., ::-1]
    quads = [np.asarray(l["quad"], float) for l in r["labels"]]
    for d in dets:
        q = np.asarray(d["corners"], float)
        c = q.mean(0)
        if any(cv2.pointPolygonTest(g.astype(np.float32), (float(c[0]), float(c[1])), False) >= 0 for g in quads):
            continue
        side = int(max(np.linalg.norm(q - np.roll(q, 1, 0), axis=1).mean() * 1.8, 40))
        crop = cv2.getRectSubPix(np.ascontiguousarray(img), (side, side), (float(c[0]), float(c[1])))
        crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_CUBIC)
        res = zxingcpp.read_barcodes(crop)
        kinds[str(res[0].format) if res else "nothing read"] += 1
        cells.append((d["score"], crop))
print(f"{len(recs)} {a.bg} frames, {len(cells)} false finds ({len(cells) / len(recs):.3f} a frame); zxing reads: {dict(kinds)}")
cells = [c for _, c in sorted(cells, key=lambda t: -t[0])]
cells = cells[::max(1, len(cells) // 96)][:96]
cells += [np.zeros((160, 160, 3), np.uint8)] * (-len(cells) % 12)
if cells:
    cv2.imwrite(a.out, np.vstack([np.hstack(cells[i:i + 12]) for i in range(0, len(cells), 12)]))
