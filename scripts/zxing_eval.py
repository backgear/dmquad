"""Validation without priors: does a conventional reader (zxing-cpp) read the codes from our quads?

python scripts/zxing_eval.py --dense CKPT [--patch CKPT] [--fine CKPT] --out RESULT.json

dmrs needs a size, a centre and a module width before it starts.  zxing needs nothing but
an image, so this track asks the plainer question: given only a quad from us, can an ordinary
Data Matrix reader read the code?  Modes, per hand-labelled single-region code (>= 50% visible):
  photo   zxing on the whole photo, no help at all (also the reference text for the others)
  gt      zxing on the labelled quad, warped upright to a fixed 120 px side + 18 px margin
  dense   the same from the dense net's quad
  patch   the same from the patch-refined quad
  fine    the same from the cascade stage's quad, if --fine is given
The warp uses no module count: the output side is fixed, so no prior about the symbol is used.
A code counts as read when zxing returns text for a DataMatrix; agree = same text as the
reference (zxing on the whole photo if it read that code, else on the labelled quad).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import zxingcpp

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmrs_eval import EVAL, clockwise, side_of          # noqa: E402  (also puts dmrs on the path; unused here)
from dmnn import eval as E, infer as I, patch as PT      # noqa: E402

FMT = zxingcpp.BarcodeFormat.DataMatrix


def warp(img, quad, side=120, margin=18):
    S = side + 2 * margin
    dst = np.float32([[margin, margin], [margin + side, margin], [margin + side, margin + side], [margin, margin + side]])
    H = cv2.getPerspectiveTransform(np.float32(clockwise(quad)), dst)
    return cv2.warpPerspective(img, H, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def decode(img):
    t = time.time()
    try:
        res = zxingcpp.read_barcodes(img, formats=FMT)
    except Exception as e:
        return [], round(time.time() - t, 2), str(e)[:60]
    return res, round(time.time() - t, 2), None


def centre_of(b):
    p = b.position
    return np.mean([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y], [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True)
    ap.add_argument("--patch")
    ap.add_argument("--fine")
    ap.add_argument("--tta", action="store_true", help="patch net: average over the four 90-degree rotations")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    net = E.load_net(a.dense, dev).eval()
    pnet = PT.load_patch(a.patch, dev) if a.patch else None
    fnet = PT.load_patch(a.fine, dev) if a.fine else None
    labels = json.load(open(EVAL / "labels.json"))
    rows, n_all = [], 0
    for photo, codes in labels.items():
        bgr = cv2.imread(str(EVAL / "photos" / photo))
        if bgr is None:
            continue
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        whole, whole_s, _ = decode(gray)                                    # zxing alone, whole photo
        n_all += len(whole)
        dets, _ = I.detect(net, rgb, dev, a.thr, "tiles", (0.5, 1.0), 128, 640)
        for l in codes:
            if l["kind"] != "dm" or 1 - l.get("covered", 0) / 100.0 < 0.5:
                continue
            gt = clockwise(l["corners"]); gc = gt.mean(0); gs = side_of(gt)
            hit = [b for b in whole if np.linalg.norm(centre_of(b) - gc) < 0.5 * gs]
            near = [d for d in dets if np.linalg.norm(d["centre"] - gc) < 0.5 * gs]
            d = max(near, key=lambda d: d["score"]) if near else None
            quads = {"gt": gt}
            if d is not None:
                quads["dense"] = clockwise(d["corners"])
                if pnet is not None:
                    q, _ = PT.refine_corners(pnet, gray, d["corners"], dev, 1, tta=a.tta)
                    quads["patch"] = clockwise(q)
                    if fnet is not None:
                        q2, _ = PT.refine_corners(fnet, gray, q, dev, 1, derotate=True, tta=a.tta)
                        quads["fine"] = clockwise(q2)
            row = {"photo": photo, "id": l.get("id"), "n": int(l["n"]), "side": round(gs, 1), "found": d is not None,
                   "modes": {"photo": {"text": hit[0].text if hit else None, "secs": whole_s}}}
            for mode, q in quads.items():
                res, secs, err = decode(warp(gray, q))
                row["modes"][mode] = {"text": res[0].text if res else None, "secs": secs, **({"error": err} if err else {})}
            rows.append(row)
            print(photo[:22], l.get("id"), row["n"], {m: (r["text"] or "-") for m, r in row["modes"].items()}, flush=True)
    summ = {}
    for m in ("photo", "gt", "dense", "patch", "fine"):
        rs = [r for r in rows if m in r["modes"]]
        if not rs:
            continue
        got = [r for r in rs if r["modes"][m]["text"]]
        ref = lambda r: r["modes"]["photo"]["text"] or r["modes"]["gt"]["text"]
        summ[m] = {"codes": len(rs), "read": len(got), "agree_with_reference": sum(r["modes"][m]["text"] == ref(r) for r in got if ref(r)),
                   "median_secs": float(np.median([r["modes"][m]["secs"] for r in rs]))}
    union = sum(1 for r in rows if any(r["modes"].get(m, {}).get("text") for m in ("photo", "gt")))
    Path(a.out).write_text(json.dumps({"summary": summ, "reference_available": union, "rows": rows, "args": vars(a)}, indent=1))
    print(f"\ncodes with a reference text (zxing on the photo or on the labelled quad): {union} of {len(rows)}")
    print("mode    codes  read  agree  secs")
    for m, s in summ.items():
        print(f"{m:7s} {s['codes']:5d} {s['read']:5d} {s['agree_with_reference']:6d}  {s['median_secs']}")


if __name__ == "__main__":
    main()
