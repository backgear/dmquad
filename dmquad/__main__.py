"""python -m dmquad PHOTO... [--crops DIR] [--overlay DIR]: print each photo's quads as JSON."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from . import Locator, rectify


def main():
    ap = argparse.ArgumentParser(prog="dmquad", description=__doc__)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--model", default="dm", help="model set name or directory (default: dm)")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--backend", choices=["onnxruntime", "opencv"])
    ap.add_argument("--workers", type=int)
    ap.add_argument("--crops", type=Path, help="write each code, dewarped, into this directory")
    ap.add_argument("--overlay", type=Path, help="write each photo with its quads drawn into this directory")
    a = ap.parse_args()
    locate = Locator(a.model, threshold=a.threshold, backend=a.backend, workers=a.workers)
    bad = 0
    for path in a.photos:
        img = cv2.imread(str(path))
        if img is None:
            print(f"dmquad: cannot read {path}", file=sys.stderr)
            bad = 1
            continue
        codes = locate(img)
        print(json.dumps({"photo": str(path), "codes": [{"corners": np.round(c.corners, 1).tolist(), "score": round(c.score, 3),
                                                        "patch_score": None if c.patch_score is None else round(c.patch_score, 3)} for c in codes]}))
        if a.crops:
            a.crops.mkdir(parents=True, exist_ok=True)
            for i, c in enumerate(codes):
                cv2.imwrite(str(a.crops / f"{path.stem}-{i}.png"), rectify(img, c.corners)[0])
        if a.overlay:
            a.overlay.mkdir(parents=True, exist_ok=True)
            for c in codes:
                cv2.polylines(img, [np.round(c.corners).astype(np.int32)], True, (0, 220, 0), max(1, int(c.side / 40)))
            cv2.imwrite(str(a.overlay / f"{path.stem}.jpg"), img)
    return bad


if __name__ == "__main__":
    sys.exit(main())
