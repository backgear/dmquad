"""Do detections land inside the capture range of the later stage (dmrs)?

    python scripts/capture_check.py CKPT [N_FRAMES]

For matched single-region codes on validation frames: centre error in modules
(the mean of the four corners vs the label's), scale error (mean side length,
relative), and in-plane angle error modulo 90 degrees.  Reports the share
inside centre <= 1.5 modules and scale <= 10% (and <= 5%), overall and by tilt.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E


def pose(q):
    q = np.asarray(q, float)
    side = E._side(q)
    e = (q[1] - q[0]) + (q[2] - q[3])                     # top edge direction, averaged
    return q.mean(0), side, np.degrees(np.arctan2(e[1], e[0]))


def pose_errors(pred, gt, n):
    cp, sp, ap = pose(pred); cg, sg, ag = pose(gt)
    d = (ap - ag + 45) % 90 - 45                          # modulo the 4-fold symmetry
    return np.linalg.norm(cp - cg) / (sg / n), abs(sp / sg - 1), abs(d)


if __name__ == "__main__":
    ck = sys.argv[1]; nf = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    net = E.load_net(ck, "cpu").eval()
    recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
    recs = recs[::max(1, len(recs) // nf)][:nf]
    rows, i0 = [], 0
    with torch.no_grad():
        for x, *_ in DataLoader(D.SynthDataset(recs, train=False), batch_size=32, num_workers=4):
            h, r = net(x)
            for j, preds in enumerate(E.decode(h, r, 0.3)):
                pos, ign, dis = E.split_labels(recs[i0 + j]["labels"])
                m, _, _ = E.score_frame(preds, pos, ign, dis)
                for gi, p, _e in m:
                    # nearest cyclic order so the same corner is compared with itself
                    g = np.asarray(pos[gi]["quad"], float)
                    best = min(range(4), key=lambda k: np.linalg.norm(p["corners"] - np.roll(g, k, 0), axis=1).mean())
                    rows.append((*pose_errors(p["corners"], np.roll(g, best, 0), pos[gi]["n"]), pos[gi]["tilt"], E.corner_error(p["corners"], g)))
            i0 += x.shape[0]
    a = np.array(rows)
    def rep(name, m):
        c, s, ang = a[m, 0], a[m, 1], a[m, 2]
        print(f"{name:>10} n={m.sum():4d} | centre err median {np.median(c):.2f} mod, p90 {np.percentile(c, 90):.2f} | "
              f"scale err median {np.median(s)*100:.1f}%, p90 {np.percentile(s, 90)*100:.1f}% | angle err median {np.median(ang):.1f} deg, p90 {np.percentile(ang, 90):.1f} | "
              f"in range (c<=1.5 & s<=10%): {np.mean((c <= 1.5) & (s <= 0.10))*100:.0f}%  (c<=1.5 & s<=5%): {np.mean((c <= 1.5) & (s <= 0.05))*100:.0f}%")
    rep("all", np.ones(len(a), bool))
    for lo, hi in ((0, 15), (15, 30), (30, 45), (45, 90)):
        rep(f"tilt {lo}-{hi}", (a[:, 3] >= lo) & (a[:, 3] < hi))
