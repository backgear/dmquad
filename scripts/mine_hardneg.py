"""Mine the dense detector's false positives for the patch net's negatives.

python scripts/mine_hardneg.py DENSE_CKPT DATA_DIR OUT.json [EVERY_N] [THR]

Runs the dense net on every EVERY_N-th cached frame (degraded as in validation) and
keeps each detection that matches no single-region DM, ignoring detections on a
code that is only partly visible.  The patch net then trains on patches cut at those
spots, which are exactly what it will be shown at deployment.  Output: {frame id:
[{"c": [x, y], "s": side, "score": s}]}.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E

ckpt, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
every = int(sys.argv[4]) if len(sys.argv) > 4 else 5
thr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = E.load_net(ckpt, dev).eval()
recs = D.load_records(data)[::every]
res, kept, total = {}, 0, 0
i0 = 0
with torch.no_grad():
    for x, *_ in DataLoader(D.SynthDataset(recs, train=False), batch_size=32, num_workers=6):
        h, r = net(x.to(dev))
        for j, preds in enumerate(E.decode(h.cpu(), r.cpu(), thr, k=30, head=net.head_kind)):
            rec = recs[i0 + j]
            pos, ign, dis = E.split_labels(rec["labels"])
            m, _, _ = E.score_frame(preds, pos, ign, dis)
            matched = {id(mm[1]) for mm in m}
            ign_c = [(np.asarray(g["quad"], float).mean(0), E._side(g["quad"])) for g in ign]
            fps = []
            for p in preds:
                total += 1
                if id(p) in matched:
                    continue
                if any(np.linalg.norm(p["centre"] - c) < 0.6 * s for c, s in ign_c):
                    continue
                fps.append({"c": [float(p["centre"][0]), float(p["centre"][1])], "s": float(E._side(p["corners"])), "score": float(p["score"])})
            if fps:
                res[str(rec["id"])] = fps; kept += len(fps)
        i0 += x.shape[0]
Path(out).write_text(json.dumps(res))
print(f"{len(recs)} frames, {total} detections at thr {thr}, {kept} false positives kept on {len(res)} frames -> {out}")
