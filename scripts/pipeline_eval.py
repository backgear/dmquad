"""End to end on synthetic validation frames: the one yardstick for comparing whole pipelines.

python scripts/pipeline_eval.py [--bg photo] [--n 1000] LABEL=DENSE[,PATCH[,FINE]][+tta] ...

Dense detection (thr 0.3) on held-out frames, then the patch net, then the cascade stage if given.
Scored over several hundred codes: share found, false positives per frame, corner error (median, p90,
fraction of the side), share of found codes within one and half a module, and median modules by size.
Unlike each patch run's own validation, this is comparable across patch geometries and cascade stages.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E, patch as PT

dev = "cuda" if torch.cuda.is_available() else "cpu"
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("specs", nargs="+")
ap.add_argument("--bg", choices=["all", "photo", "procedural"], default="all", help="only frames with this kind of background")
ap.add_argument("--n", type=int, default=400, help="frames")
a = ap.parse_args()
recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000 and (a.bg == "all" or r["bg"].split(":")[0] == a.bg)]
recs = recs[::max(1, len(recs) // a.n)][:a.n]
print(f"{len(recs)} held-out frames, background: {a.bg}")
frames = []
for i, (x, *_) in enumerate(DataLoader(D.SynthDataset(recs, train=False), batch_size=None, num_workers=4)):
    frames.append(x)
print(f"{'pipeline':28s} {'found':>6s} {'fp/fr':>6s} {'median':>7s} {'p90':>6s} {'<1mod':>6s} {'<.5mod':>6s}  modules: 10x10  12-14  16-18  20-26")
dense_cache = {}
for spec in a.specs:
    label, rest = spec.split("=", 1)
    tta = rest.endswith("+tta"); rest = rest.removesuffix("+tta")
    parts = rest.split(",")
    if parts[0] not in dense_cache:
        net = E.load_net(parts[0], dev).eval()
        with torch.no_grad():
            dense_cache[parts[0]] = [E.decode(*net(f[None].to(dev)), 0.3, head=net.head_kind)[0] for f in frames]
    stages = [PT.load_patch(p, dev) for p in parts[1:]]
    errs, nm, found, npos, fp = [], [], 0, 0, 0
    for i, (f, dets) in enumerate(zip(frames, dense_cache[parts[0]])):
        pos, ign, dis = E.split_labels(recs[i]["labels"])
        npos += len(pos)
        gray = np.round((0.299 * f[0] + 0.587 * f[1] + 0.114 * f[2]).numpy() * 255).astype(np.uint8)
        m, nfp, _ = E.score_frame(dets, pos, ign, dis)
        fp += nfp; found += len(m)
        for gi, d, _err in m:
            g, q = pos[gi], d["corners"]
            for k, st in enumerate(stages):
                q, _ = PT.refine_corners(st, gray, q, dev, 1, derotate=(k > 0), tta=tta)
            gt = np.asarray(g["quad"], float)
            side = np.mean([np.linalg.norm(gt[(j + 1) % 4] - gt[j]) for j in range(4)])
            e = min(np.mean(np.linalg.norm(np.roll(q, s, 0) - gt, axis=1)) for s in range(4)) / side
            errs.append(e); nm.append(g["n"])
    errs, nm = np.array(errs), np.array(nm); mod = errs * nm
    bk = [np.median(mod[(nm >= a) & (nm <= b)]) for a, b in ((10, 10), (12, 14), (16, 18), (20, 26))]
    print(f"{label:28s} {found / npos:6.3f} {fp / len(frames):6.3f} {np.median(errs):7.4f} {np.percentile(errs, 90):6.3f} {np.mean(mod <= 1):6.3f} {np.mean(mod <= .5):6.3f}          "
          + " ".join(f"{v:5.2f}" for v in bk), flush=True)
