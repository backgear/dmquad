"""Which labelled Data Matrix codes does a phone camera's decoder (ML Kit barhopper) read?

BH_WORK=DIR python -I -B scripts/barhopper_eval.py --dense CKPT --patch CKPT --out RESULT.json

barhopper runs under qemu through tools/barhopper in the dmrs worktree (see ~/barhopper.md).  It shrinks
every input to 320x320, so the input size decides what it can see.  Modes, per code as in zxing_eval.py:
  photo          the whole photo at full size, one call, as the camera app treats a frame (primary)
  photo-w1280    the same after shrinking to 1280 wide, like a preview frame
  photo-tile     full photo plus overlapping 640/960/1440 windows (not something the app does)
  gt|dense|patch zxing_eval's warp of the labelled, dense-net and patch-net quad (120 px side, 18 px margin)
  *-m60          the same with a 60 px margin, so the code fills half the frame
All formats are enabled, as in the app, and finds that were not decoded are kept ("found").
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.append("/home/claude/dmrs/.claude/worktrees/rs-demo-codes/tools/barhopper")
from zxing_eval import EVAL, clockwise, side_of, warp     # noqa: E402
from dmnn import eval as E, infer as I, patch as PT        # noqa: E402
from detect import run                                     # noqa: E402
from scan import ALL_FORMATS, FORMATS, scan                # noqa: E402


def match(found, centre, side):
    """The find at this code: a read one if any, else an unread one, else nothing."""
    near = [(b, c) for b, c in found if np.linalg.norm(np.mean(c, 0) - centre) < 0.5 * side]
    near.sort(key=lambda f: (not f[0]["text"], np.linalg.norm(np.mean(f[1], 0) - centre)))
    if not near:
        return {"text": None, "found": False}
    b = near[0][0]
    return {"text": b["text"] or None, "found": True, "format": FORMATS[b["format"] or 0] if b["text"] else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.2)
    a = ap.parse_args()
    torch.set_num_threads(4)
    net = E.load_net(a.dense, "cpu").eval()
    pnet = PT.load_patch(a.patch, "cpu")
    labels = json.load(open(EVAL / "labels.json"))
    rows, photos = [], {}
    for photo, codes in labels.items():
        bgr = cv2.imread(str(EVAL / "photos" / photo))
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        scored = [l for l in codes if l["kind"] == "dm" and l.get("covered", 0) <= 50]
        looks, info = {}, {}
        small = gray
        if gray.shape[1] > 1280:
            small = cv2.resize(gray, None, fx=1280 / gray.shape[1], fy=1280 / gray.shape[1], interpolation=cv2.INTER_AREA)
        for mode, img, tile in (("photo", gray, False), ("photo-w1280", small, False), ("photo-tile", gray, True)):
            t = time.time()
            found = scan(img, tile, ALL_FORMATS)
            secs = time.time() - t
            k = np.array([gray.shape[1] / img.shape[1], gray.shape[0] / img.shape[0]])
            looks[mode] = [(b, np.array(c) * k) for b, c in found]
            matched = [(b, c) for b, c in looks[mode]
                       if any(np.linalg.norm(c.mean(0) - np.mean(l["corners"], 0)) < 0.5 * side_of(clockwise(l["corners"])) for l in scored)]
            info[mode] = {"secs": round(secs, 2), "size": [img.shape[1], img.shape[0]], "finds": len(found),
                          "reads": sum(bool(b["text"]) for b, _ in found),
                          "other_finds": [{"text": b["text"] or None, "format": FORMATS[b["format"] or 0] if b["text"] else None,
                                           "centre": [round(float(v)) for v in c.mean(0)]}
                                          for b, c in looks[mode] if not any(c is m for _, m in matched)]}
        photos[photo] = info
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        dets, _ = I.detect(net, rgb, "cpu", a.thr, "tiles", (0.5, 1.0), 128, 640)
        crops, keys = [], []
        for l in scored:
            gt = clockwise(l["corners"]); gc = gt.mean(0); gs = side_of(gt)
            near = [d for d in dets if np.linalg.norm(d["centre"] - gc) < 0.5 * gs]
            d = max(near, key=lambda d: d["score"]) if near else None
            quads = {"gt": gt}
            if d is not None:
                quads["dense"] = clockwise(d["corners"])
                q, _ = PT.refine_corners(pnet, gray, d["corners"], "cpu", 1, tta=False)
                quads["patch"] = clockwise(q)
            row = {"photo": photo, "id": l.get("id"), "n": int(l["n"]), "side": round(gs, 1), "covered": l.get("covered", 0),
                   "found": d is not None, "modes": {m: match(looks[m], gc, gs) for m in looks}}
            rows.append(row)
            for mode, q in quads.items():
                for suffix, margin in (("", 18), ("-m60", 60)):
                    crops.append((mode + suffix, warp(gray, q, margin=margin)))
                    keys.append((row, mode + suffix))
        t = time.time()
        res = run(crops, formats=ALL_FORMATS) if crops else []
        info["crops"] = {"count": len(crops), "secs": round(time.time() - t, 2)}
        assert len(res) == len(crops)
        for (row, mode), (_, img), r in zip(keys, crops, res):
            centre = np.array([img.shape[1] / 2, img.shape[0] / 2])
            found = [(b, np.array(b["corners"])) for b in r["barcodes"] if b["corners"]]
            row["modes"][mode] = match(found, centre, 120)
        print(photo, {m: v["secs"] for m, v in info.items()}, flush=True)

    modes = ["photo", "photo-w1280", "photo-tile"] + [m + s for s in ("", "-m60") for m in ("gt", "dense", "patch")]
    summ = {}
    for m in modes:
        rs = [r["modes"][m] for r in rows if m in r["modes"]]
        summ[m] = {"codes": len(rs), "found": sum(x["found"] for x in rs), "read": sum(bool(x["text"]) for x in rs)}
    Path(a.out).write_text(json.dumps({"summary": summ, "photos": photos, "rows": rows, "args": vars(a)}, indent=1))
    print("mode          codes found read")
    for m, s in summ.items():
        print(f"{m:13s} {s['codes']:5d} {s['found']:5d} {s['read']:4d}")


if __name__ == "__main__":
    main()
