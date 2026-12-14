"""Corner error by code size: python scripts/corner_by_size.py CKPT [N_FRAMES] [THR]

The dense detector's error is a fraction of the code's side, but dmrs cares about
modules.  A 0.10 error is one module on a 10x10 and 2.6 modules on a 26x26.  This
reports, per module count n: matches, median error as a fraction of the side,
median error in modules (fraction * n), and the share of codes within 1 module.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E

ck = sys.argv[1]; n_fr = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
net = E.load_net(ck, "cpu").eval()
recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
recs = recs[::max(1, len(recs) // n_fr)][:n_fr]
by_n, by_ppm, i0, total, hit = defaultdict(list), defaultdict(list), 0, 0, 0
with torch.no_grad():
    for x, *_ in DataLoader(D.SynthDataset(recs, train=False), batch_size=32, num_workers=4):
        h, r = net(x)
        for j, preds in enumerate(E.decode(h, r, thr, head=net.head_kind)):
            pos, ign, dis = E.split_labels(recs[i0 + j]["labels"])
            total += len(pos)
            m, _, _ = E.score_frame(preds, pos, ign, dis)
            for gi, p, err in m:
                g = pos[gi]; hit += 1
                by_n[g["n"]].append(err); by_ppm[min(int(g["px_per_module"]) // 2 * 2, 8)].append(err * g["n"])
        i0 += x.shape[0]
print(f"{Path(ck).parent.name}: {hit} of {total} positives matched at thr {thr}")
print("  n   matches  median err (side)  median err (modules)  within 1 module")
tot_in = 0
for n in sorted(by_n):
    e = np.array(by_n[n]); mod = e * n; tot_in += int((mod <= 1).sum())
    print(f"  {n:2d}  {len(e):6d}   {np.median(e):8.3f}          {np.median(mod):8.2f}            {np.mean(mod <= 1):6.1%}")
print(f"  all {hit:6d}   within 1 module: {tot_in / max(hit, 1):.1%}")
print("  by px/module (error in modules):", {f"{k}-{k + 2}": round(float(np.median(v)), 2) for k, v in sorted(by_ppm.items()) if len(v) >= 10})
