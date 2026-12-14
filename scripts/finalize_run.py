"""Write results.json for a dense run that trained but died before its final eval.

python scripts/finalize_run.py RUN_DIR [...]     (same validation selection as dmnn.train)
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E

dev = "cuda" if torch.cuda.is_available() else "cpu"
recs = D.load_records("/mnt/backup/Models/dmnn/synth/v1")
val = [r for r in recs if r["id"] >= 900000]
val = val[::max(1, len(val) // 400)][:400]
for d in map(Path, sys.argv[1:]):
    ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
    net = E.load_net(d / "ckpt.pt", dev).eval()
    with torch.no_grad():
        v = E.evaluate_val(net, val, dev)
        c = E.evaluate_crops(net, "/mnt/backup/Models/dmnn/eval", dev, d / "crops_eval.png")
    (d / "results.json").write_text(json.dumps({"val": v, "crops": c, "steps": ck["step"], "args": {k: str(x) for k, x in ck["args"].items()}, "rescored": True}, indent=1))
    print(f"{d.name}: steps {ck['step']} recall {v['recall']:.3f} fp/frame {v['fp_per_frame']:.3f} corner {v['corner_err_median']:.4f}")
