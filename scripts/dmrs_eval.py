"""Final validation: can dmrs read the codes from our quads?

python scripts/dmrs_eval.py --dense CKPT [--patch CKPT] [--fine CKPT] --out RESULT.json [--sizes oracle|blind]

For each hand-labelled single-region code (>= 50% visible) in the eval photos:
  gt        the labelled quad                                   (upper bound for "warp, then dmrs")
  dense     the dense net's quad (tile 640, scales 0.5 and 1)
  patch     that quad refined by the patch net (one pass)
  fine      ... and by the cascade stage, if --fine is given
Each quad is turned into an upright square image (perspective warp, 3 modules of margin) and
given to dmrs.locate with size = the code's true size ("oracle", default) or, with --sizes
blind, the best-fitting of 10..26 by border score.  "direct" runs dmrs on the original photo
from the quad's centre and side / n, the way dmrs is meant to be called, with no warp.
A code counts as read when dmrs says the border is worth decoding and the decode is unique
(Reed-Solomon leaves one text).  agree = same text as the labelled-quad read.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/claude/dmrs/src")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dmrs
from dmnn import eval as E, infer as I, patch as PT

SIZES = (10, 12, 14, 16, 18, 20, 22, 24, 26)
EVAL = Path("/mnt/backup/Models/dmnn/eval")


def clockwise(q):
    q = np.asarray(q, float)
    u, v = q[1] - q[0], q[2] - q[1]
    cross = u[0] * v[1] - u[1] * v[0]
    return q if cross > 0 else q[::-1].copy()


def side_of(q):
    return float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]))


def rectify(img, quad, n, margin=3):
    mp = int(np.clip(round(side_of(quad) / n), 5, 12))
    W, m = n * mp, margin * mp
    S = W + 2 * m
    dst = np.float32([[m, m], [m + W, m], [m + W, m + W], [m, m + W]])
    H = cv2.getPerspectiveTransform(np.float32(clockwise(quad)), dst)
    return cv2.warpPerspective(img, H, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), (S / 2, S / 2), float(mp)


def read(img, size, centre, mp, strategy="grid"):
    t = time.time()
    try:
        pl = dmrs.locate(img, size=size, center=tuple(map(float, centre)), module_px=float(mp), strategy=strategy)
        out = {"worth": bool(pl.border.worth_decoding), "score": float(pl.border.score), "margin": float(pl.border.margin)}
        if out["worth"]:
            rd = pl.decode(max_order=3, margin=10.0, limit=1000)      # uncapped, a wrong size can search for many minutes
            out.update(text=str(rd.text), unique=bool(rd.unique))
    except Exception as e:                                   # a bad quad must not stop the run
        out = {"worth": False, "error": str(e)[:80]}
    out["secs"] = round(time.time() - t, 2)
    return out


def try_sizes(img_fn, quad, sizes, **kw):
    """Blind size: run every size, keep the best border score."""
    best = None
    for n in sizes:
        im, c, mp = img_fn(quad, n)
        r = read(im, n, c, mp, **kw)
        r["size"] = n
        if best is None or (r.get("worth") and (not best.get("worth") or r["score"] > best["score"])) or (best.get("score") is None and r.get("score") is not None):
            best = r
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True)
    ap.add_argument("--patch")
    ap.add_argument("--fine")
    ap.add_argument("--tta", action="store_true", help="patch net: average over the four 90-degree rotations")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", choices=["oracle", "blind"], default="oracle")
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    net = E.load_net(a.dense, dev).eval()
    pnet = PT.load_patch(a.patch, dev) if a.patch else None
    fnet = PT.load_patch(a.fine, dev) if a.fine else None
    labels = json.load(open(EVAL / "labels.json"))
    rows = []
    for photo, codes in labels.items():
        bgr = cv2.imread(str(EVAL / "photos" / photo))
        if bgr is None:
            continue
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        dets, _ = I.detect(net, rgb, dev, a.thr, "tiles", (0.5, 1.0), 128, 640)
        for l in codes:
            if l["kind"] != "dm" or 1 - l.get("covered", 0) / 100.0 < 0.5:
                continue
            gt = clockwise(l["corners"]); n = int(l["n"]); gc = gt.mean(0); gs = side_of(gt)
            near = [d for d in dets if np.linalg.norm(d["centre"] - gc) < 0.5 * gs]
            d = max(near, key=lambda d: d["score"]) if near else None
            quads = {"gt": gt}
            if d is not None:
                quads["dense"] = clockwise(d["corners"])
                if pnet is not None:
                    q, sc = PT.refine_corners(pnet, gray, d["corners"], dev, 1, tta=a.tta)
                    quads["patch"] = clockwise(q)
                    if fnet is not None:
                        q2, sc2 = PT.refine_corners(fnet, gray, q, dev, 1, derotate=True, tta=a.tta)
                        quads["fine"] = clockwise(q2)
            row = {"photo": photo, "id": l.get("id"), "n": n, "side": round(gs, 1), "found": d is not None, "modes": {}}
            for mode, q in quads.items():
                err = None if mode == "gt" else round(float(min(np.mean(np.linalg.norm(np.roll(q, k, 0) - gt, axis=1)) for k in range(4)) / gs), 4)
                if a.sizes == "oracle":
                    im, c, mp = rectify(bgr, q, n)
                    r = read(im, n, c, mp)
                else:
                    r = try_sizes(lambda qq, nn: rectify(bgr, qq, nn), q, SIZES)
                r["corner_err"] = err
                row["modes"][mode] = r
            if d is not None:                                  # dmrs as designed: photo, centre, module size; no warp
                q = quads.get("patch", quads["dense"])
                row["modes"]["direct"] = read(bgr, n, q.mean(0), side_of(q) / n)
                row["modes"]["direct-affine"] = read(bgr, n, q.mean(0), side_of(q) / n, strategy="affine")
            rows.append(row)
            print(photo[:22], l.get("id"), n, {m: ("ok" if (r.get("unique")) else ("amb" if r.get("worth") else "no")) + (f":{r['text']}" if r.get("text") else "") for m, r in row["modes"].items()}, flush=True)
    modes = ["gt", "dense", "patch", "fine", "direct", "direct-affine"]
    summ = {}
    for m in modes:
        rs = [(r, r["modes"][m]) for r in rows if m in r["modes"]]
        if not rs:
            continue
        ref = {id(r): r["modes"].get("gt", {}) for r, _ in rs}
        read_ok = [x for _, x in rs if x.get("unique")]
        agree = [x for r, x in rs if x.get("unique") and ref[id(r)].get("unique") and x["text"] == ref[id(r)]["text"]]
        summ[m] = {"codes": len(rs), "worth": sum(bool(x.get("worth")) for _, x in rs), "read_unique": len(read_ok), "agree_with_gt": len(agree),
                   "median_corner_err": float(np.median([x["corner_err"] for _, x in rs if x.get("corner_err") is not None])) if m in ("dense", "patch", "fine") else None,
                   "median_secs": float(np.median([x["secs"] for _, x in rs]))}
    Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows, "args": vars(a)}, indent=1))
    print("\nmode           codes  worth  read(unique)  agree-with-gt  corner-err  secs")
    for m, s in summ.items():
        print(f"{m:14s} {s['codes']:5d} {s['worth']:6d} {s['read_unique']:12d} {s['agree_with_gt']:14d}  {s['median_corner_err'] if s['median_corner_err'] is not None else '':>10}  {s['median_secs']}")


if __name__ == "__main__":
    main()
