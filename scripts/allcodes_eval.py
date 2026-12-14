"""How well does a pipeline find and place each kind of code?  Single-region DM, multi-region DM, QR.

python scripts/allcodes_eval.py LABEL=DENSE,PATCH[,FINE] ...

400 held-out synthetic frames.  Per kind: share of codes (>= 50% visible) found by the dense net at
thr 0.3, then corner error of the dense quad and of the patch-refined quad (median, fraction of side).
"other fp" counts detections on nothing, per frame.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E, patch as PT

dev = "cuda" if torch.cuda.is_available() else "cpu"
recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
recs = recs[::max(1, len(recs) // 400)][:400]
frames = [x for x, *_ in DataLoader(D.SynthDataset(recs, train=False), batch_size=None, num_workers=4)]
print(f"{'pipeline':22s} {'kind':6s} {'codes':>5s} {'found':>6s} {'dense err':>9s} {'patch err':>9s} {'patch p90':>9s}")
for spec in sys.argv[1:]:
    label, rest = spec.split("=", 1)
    dp, *patches = rest.split(",")
    net = E.load_net(dp, dev).eval()
    with torch.no_grad():
        dets = [E.decode(*net(f[None].to(dev)), 0.3, head=net.head_kind)[0] for f in frames]
    stages = [PT.load_patch(p, dev) for p in patches]
    res = {k: {"n": 0, "d": [], "p": []} for k in ("dm", "multi", "qr")}
    fp = 0
    for f, r, ds in zip(frames, recs, dets):
        gray = np.round((0.299 * f[0] + 0.587 * f[1] + 0.114 * f[2]).numpy() * 255).astype(np.uint8)
        pos, ign, dis = E.split_labels(r["labels"])
        fp += E.score_frame(ds, pos, ign, dis)[1]
        for kind in res:
            gts = [l for l in r["labels"] if l["cls"] == kind and l["visible"] >= D.VIS_MIN]
            res[kind]["n"] += len(gts)
            for gi, d, err in E.score_frame(ds, gts, [], [])[0]:
                q = d["corners"]
                for k, st in enumerate(stages):             # the second pass, if given, is the upright cascade
                    q, _ = PT.refine_corners(st, gray, q, dev, 1, derotate=k > 0)
                gt = np.asarray(gts[gi]["quad"], float)
                res[kind]["d"].append(err)
                res[kind]["p"].append(E.corner_error(q, gt))
    for kind, v in res.items():
        p = np.array(v["p"])
        line = f"{np.median(v['d']):9.4f} {np.median(p):9.4f} {np.percentile(p, 90):9.3f}" if len(p) else ""
        print(f"{label:22s} {kind:6s} {v['n']:5d} {len(p) / max(v['n'], 1):6.3f} {line}", flush=True)
    print(f"{label:22s} other fp per frame {fp / len(frames):.3f}", flush=True)
