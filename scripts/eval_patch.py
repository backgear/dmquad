"""Score patch checkpoints on one fixed set: python scripts/eval_patch.py HARDNEG.json CKPT [CKPT ...]
Val frames that have mined false positives, 300 of them x 8 patches, same seeds for every checkpoint."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, patch as PT

hn = json.loads(Path(sys.argv[1]).read_text())
dev = "cuda" if torch.cuda.is_available() else "cpu"
val = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000 and str(r["id"]) in hn]
val = val[::max(1, len(val) // 300)][:300]
vl = PT.make_loader(val, False, 16, 4, seed=12345, hardneg=hn)
for ck in sys.argv[2:]:
    r = PT.evaluate(PT.load_patch(ck, dev), vl, dev)
    print(f"{Path(ck).parent.name:12s} corner {r['corner_err_median']:.3f} (10x10: {r['by_n'].get(10, {}).get('median_modules')} modules, "
          f"{r['by_n'].get(10, {}).get('within_1_module')} within 1)  pos score {r['score_pos_median']:.2f}  "
          f"plain neg score {r['score_neg_median']:.3f}  HARD neg: {r['hard_neg_n']} patches, median score {r['hard_neg_score_median']:.3f}, "
          f"rejected at 0.5: {r['hard_neg_rejected_at_0.5']:.1%}  acc {r['acc_at_0.5']:.3f}")
