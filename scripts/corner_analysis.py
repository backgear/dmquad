"""Where does the corner error come from?

    python scripts/corner_analysis.py CKPT [N_FRAMES] [DEVICE]

Runs the net on validation frames (ids >= 900000), matches detections to
labelled single-region codes, and prints the median corner error (fraction of
the code's side) by pixels per module, tilt, visibility, code size and
margin, with the count behind each cell.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E

ck = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 600
dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
net = E.load_net(ck, dev).eval()
recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
recs = recs[::max(1, len(recs) // n)][:n]
rows = []
with torch.no_grad():
    i0 = 0
    for x, *_ in DataLoader(D.SynthDataset(recs, train=False), batch_size=32, num_workers=4):
        heat, reg = net(x.to(dev))
        for j, preds in enumerate(E.decode(heat, reg, 0.3)):
            pos, ign, dis = E.split_labels(recs[i0 + j]["labels"])
            matches, _, _ = E.score_frame(preds, pos, ign, dis)
            for gi, p, err in matches:
                g = pos[gi]
                m = g.get("margins") or [9, 9, 9, 9]
                rows.append((g["px_per_module"], g["tilt"], g["visible"], g["n"], min(m), err))
        i0 += x.shape[0]
a = np.array(rows)
print(f"{len(a)} matched codes; overall median {np.median(a[:, 5]):.3f}, p90 {np.percentile(a[:, 5], 90):.3f}")


def table(title, col, edges, labels):
    print(f"\n{title}")
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
        m = (a[:, col] >= lo) & (a[:, col] < hi)
        if m.sum() >= 5:
            e = a[m, 5]
            print(f"  {lab:>10}: n={m.sum():4d}  median {np.median(e):.3f}  p90 {np.percentile(e, 90):.3f}")


table("by pixels per module", 0, [0, 3, 4, 5, 6, 8, 99], ["<3", "3-4", "4-5", "5-6", "6-8", ">=8"])
table("by tilt (deg)", 1, [0, 15, 30, 45, 90], ["0-15", "15-30", "30-45", ">=45"])
table("by visible fraction", 2, [0.5, 0.7, 0.9, 1.01], ["0.5-0.7", "0.7-0.9", "0.9-1"])
table("by code size n", 3, [10, 12, 16, 20, 28], ["10-11", "12-15", "16-19", "20-27"])
table("by smallest margin (modules)", 4, [-9, 0.01, 0.5, 1.5, 99], ["<=0", "0-0.5", "0.5-1.5", ">=1.5"])
