"""Re-score a checkpoint with the current eval code: python scripts/reeval.py CKPT [N_VAL] [DEVICE]

Used when the eval itself changed or had a bug (the first pose runs decoded
with the wrong head).  Writes CKPT_DIR/reeval.json and prints the headline.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E

ck = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
net = E.load_net(str(ck), dev)
recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
recs = recs[::max(1, len(recs) // n)][:n]
v = E.evaluate_val(net, recs, dev)
c = E.evaluate_crops(net, "/mnt/backup/Models/dmnn/eval", dev)
(ck.parent / "reeval.json").write_text(json.dumps({"val": v, "crops": c, "head": net.head_kind}, indent=1))
print(f"{ck.parent.name}: head {net.head_kind} val recall {v['recall']:.3f} fp/fr {v['fp_per_frame']:.3f} corner {v['corner_err_median']:.3f} "
      f"orient_acc {v.get('orient_acc', '-')} | by angle {v['corner_err_by_angle']} | crops {c['base']['recall']:.2f} corner {c['base']['corner_err']:.3f}")
