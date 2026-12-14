"""Does averaging the patch net over the four 90-degree rotations of the patch help?

python scripts/patch_tta.py CKPT [N_FRAMES=300]

Each patch is run as is and rotated by 90, 180, 270 degrees; each answer is rotated back, aligned to the
first by the cyclic corner order that matches best, and the four quads are averaged.  Scored on the same
synthetic validation patches as everything else.  Costs 4 net passes per candidate (~4 ms on one core).
(np.rot90 maps pixel (x, y) to (y, P-1-x); the inverse is (x, y) = (P-1-y', x').)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, patch as PT


def back(q, k, P):
    for _ in range(k):
        q = torch.stack([(P - 1) - q[..., 1], q[..., 0]], -1)
    return q


def aligned(q, ref):
    d = torch.stack([((torch.roll(q, s, 1) - ref) ** 2).sum((1, 2)) for s in range(4)], 1)
    s = d.argmin(1)
    return torch.stack([torch.roll(q[i], int(s[i]), 0) for i in range(q.shape[0])])


ck = sys.argv[1]; nf = int(sys.argv[2]) if len(sys.argv) > 2 else 300
net = PT.load_patch(ck, "cpu").eval()
recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
recs = recs[::max(1, len(recs) // nf)][:nf]
ds = PT.PatchDataset(recs, train=False, seed=12345)
res = {"plain": [], "tta": [], "tta2": []}; nm = []
with torch.no_grad():
    for i in range(len(ds)):
        x, quad, par, n, y, _h = ds[i]
        pos = y > 0.5
        if not pos.any():
            continue
        x = x[pos].float() / 255.0; quad = quad[pos]
        qs = [back(PT.to_quad(net(torch.rot90(x, k, (2, 3)))), k, PT.P) for k in range(4)]
        qs = [qs[0]] + [aligned(q, qs[0]) for q in qs[1:]]
        res["plain"] += PT.corner_dist(qs[0], quad).tolist()
        res["tta"] += PT.corner_dist(torch.stack(qs).mean(0), quad).tolist()
        res["tta2"] += PT.corner_dist(torch.stack([qs[0], qs[2]]).mean(0), quad).tolist()      # 0 and 180 only
        nm += n[pos].tolist()
nm = np.array(nm)
for k, v in res.items():
    v = np.array(v); mod = v * nm
    print(f"{k:6s} median {np.median(v):.4f}  p90 {np.percentile(v, 90):.3f}  within 1 module {np.mean(mod <= 1):.3f}  half {np.mean(mod <= .5):.3f}  "
          f"10x10 {np.median(mod[nm == 10]):.2f}  18x18 {np.median(mod[nm == 18]):.2f} modules")
