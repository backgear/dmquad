"""Compare dense checkpoints trained at 320 and at 640 (mosaic) on the same inputs.

python scripts/compare_mosaic.py LABEL=CKPT [LABEL=CKPT ...]
Reports, per checkpoint: 640 mosaic validation (400 composites), your photos at tile 640 and at
tile 320 (scales 0.5 and 1), and the 61 real crops with jitter (320).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E, infer as I

dev = "cuda" if torch.cuda.is_available() else "cpu"
recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
recs = recs[::max(1, len(recs) // 400)][:400]
mos = D.mosaic_val_records(recs, 2, seed=7)
for spec in sys.argv[1:]:
    label, ck = spec.split("=", 1)
    net = E.load_net(ck, dev).eval()
    with torch.no_grad():
        v = E.evaluate_val(net, mos, dev, bs=8)
        ok = [r for r in v.get("sweep", []) if r["fp_per_frame"] <= 1.0]
        best = max(ok, key=lambda r: r["recall"]) if ok else None
        print(f"{label:10s} 640 mosaic val: recall {v['recall']:.3f}  fp/composite {v['fp_per_frame']:.3f}  corner {v['corner_err_median']:.4f}"
              + (f"  | best recall with fp/composite <= 1: {best['recall']:.3f} (thr {best['thr']}, corner {best['corner_err_median']:.4f})" if best else "")
              + "  | sweep " + " ".join(f"{r['thr']}:{r['recall']:.2f}/{r['fp_per_frame']:.2f}" for r in v.get("sweep", [])))
        for tile in (640, 320):
            p = I.evaluate_photos(net, "/mnt/backup/Models/dmnn/eval", dev, 0.3, "tiles", (0.5, 1.0), None, 128, 0, tile)
            print(f"{'':10s} photos tile {tile}: hit {p['hit']}/{p['gt']}  fp {p['fp']}  corner {p['corner_err_median']:.4f}  sec {p.get('seconds', float('nan')):.1f}")
        c = E.evaluate_crops(net, "/mnt/backup/Models/dmnn/eval", dev, None)
        print(f"{'':10s} real crops: " + "  ".join(f"{k} {c[k]:.3f}" if isinstance(c[k], float) else f"{k} {c[k]}" for k in list(c)[:6]))
