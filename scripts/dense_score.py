"""Codes found and false finds of dense nets, on every held-out frame, by kind and background.

python scripts/dense_score.py DATA LABEL=DENSE.pt ... [--thr 0.2 0.3 0.4]

A code is found if a detection matches it (dmnn.eval.score_frame).  A find is false if its centre
lies on no labelled code; those whose crop (or its mirror image) zxing reads are counted apart,
since photo backgrounds carry codes of their own.
"""
import argparse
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
ap.add_argument("data")
ap.add_argument("nets", nargs="+")
ap.add_argument("--thr", type=float, nargs="+", default=[0.2, 0.3, 0.4])
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
recs = [r for r in D.load_records(a.data) if r["id"] >= 900000]
nets = [(s.split("=", 1)[0], E.load_net(s.split("=", 1)[1], dev).eval()) for s in a.nets]
KINDS, BGS = ("dm", "multi", "qr"), ("photo", "procedural")
found, total, false, read, frames = {}, {}, {}, {}, dict.fromkeys(BGS, 0)


def add(d, key, n=1):
    d[key] = d.get(key, 0) + n


def is_code(img, q):
    c = q.mean(0)
    side = int(max(np.linalg.norm(q - np.roll(q, 1, 0), axis=1).mean() * 1.8, 40))
    crop = cv2.resize(cv2.getRectSubPix(img, (side, side), (float(c[0]), float(c[1]))), (240, 240), interpolation=cv2.INTER_CUBIC)
    return bool(zxingcpp.read_barcodes(crop) or zxingcpp.read_barcodes(np.ascontiguousarray(crop[:, ::-1])))


loader = DataLoader(D.SynthDataset(recs, train=False), batch_size=None, num_workers=8)
for r, (x, *_) in zip(recs, loader):
    bg = r["bg"].split(":")[0]
    frames[bg] += 1
    img = np.ascontiguousarray((x[:3].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[..., ::-1])
    quads = [np.asarray(l["quad"], np.float32) for l in r["labels"]]
    for label, net in nets:
        with torch.no_grad():
            dets = E.decode(*net(x[None].to(dev)), min(a.thr), head=net.head_kind)[0]
        stray = []                                  # (score, zxing reads it)
        for d in dets:
            c = np.asarray(d["corners"], float).mean(0)
            if not any(cv2.pointPolygonTest(g, (float(c[0]), float(c[1])), False) >= 0 for g in quads):
                stray.append((d["score"], is_code(img, np.asarray(d["corners"], float))))
        for t in a.thr:
            keep = [d for d in dets if d["score"] > t]
            for kind in KINDS:
                gts = [l for l in r["labels"] if l["cls"] == kind and l["visible"] >= D.VIS_MIN]
                add(found, (label, t, bg, kind), len(E.score_frame(keep, gts, [], [])[0]))
                if label == nets[0][0] and t == a.thr[0]:
                    add(total, (bg, kind), len(gts))
            add(false, (label, t, bg), sum(s > t and not z for s, z in stray))
            add(read, (label, t, bg), sum(s > t and z for s, z in stray))

print(f"{len(recs)} held-out frames: " + ", ".join(f"{frames[b]} {b}" for b in BGS))
print(f"{'net':18s} {'thr':>4s} {'bg':10s}  " + "  ".join(f"{k + ' found':>11s}" for k in KINDS) + "   false/frame  +read as code")
for t in a.thr:
    for bg in BGS:
        for label, _ in nets:
            cells = "  ".join(f"{found[label, t, bg, k] / max(total[bg, k], 1):11.3f}" for k in KINDS)
            print(f"{label:18s} {t:4.1f} {bg:10s}  {cells}   {false[label, t, bg] / frames[bg]:11.3f}  {read[label, t, bg] / frames[bg]:13.3f}")
