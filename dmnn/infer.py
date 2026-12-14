"""Whole-photo detection: run the net over an image bigger than 320x320.

    python -m dmnn.infer CKPT [--mode full|tiles] [--scales 1,0.5] [--thr 0.3]
                              [--eval-dir DIR] [--device cuda|cpu] [--out-dir DIR]

The net is fully convolutional, so it can take a whole photo in one pass
(mode full: no seams, but activations grow with the image) or overlapping
320x320 tiles (mode tiles: bounded memory and latency, which is how a CPU
deployment would run; a code cut by a tile edge must be whole in a
neighbouring tile, so the overlap has to exceed the largest code).  Several
scales form an image pyramid: the net was trained on codes of roughly
2.5-10 px per module, so a photo where codes are bigger or smaller is
resized until they fall in that range.  Detections from all tiles and scales
are merged by score: a detection is dropped when a higher-scoring one has its
centre within MERGE_FRAC of its side.

Scoring is against the hand labels in EVAL_DIR/labels.json, in photo pixels,
with the same positive / ignored / distractor rules as dmnn.eval.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import eval as E

MERGE_FRAC = 0.35
TILE = 320


def _pad_to(img, mult):
    h, w = img.shape[:2]
    ph, pw = (-h) % mult, (-w) % mult
    return cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE) if ph or pw else img


def _to_tensor(img, device):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255).to(device)


@torch.no_grad()
def detect_full(net, img, device, thr):
    """One pass over the whole image.  img: HxWx3 uint8 RGB."""
    x = _to_tensor(_pad_to(img, 32), device)[None]
    heat, reg = net(x)
    return E.decode(heat, reg, thr, k=200, head=net.head_kind)[0]


@torch.no_grad()
def detect_tiles(net, img, device, thr, overlap=128, batch=16, tile=TILE):
    """Overlapping tile x tile windows, batched; coordinates mapped back.  The
    net is fully convolutional, so tile need not be the 320 it trained at.  A
    bigger tile wastes less on overlap: the net runs on (tile/(tile-overlap))^2
    times the image area (2.8x at 320 with 128 overlap, 1.6x at 640)."""
    h, w = img.shape[:2]
    batch = max(1, round(batch * (TILE / tile) ** 2))      # keep activations per batch about constant
    step = tile - overlap
    xs = list(range(0, max(w - tile, 0) + step, step))
    ys = list(range(0, max(h - tile, 0) + step, step))
    padded = cv2.copyMakeBorder(img, 0, max(ys[-1] + tile - h, 0), 0, max(xs[-1] + tile - w, 0), cv2.BORDER_REPLICATE)
    origins = [(x, y) for y in ys for x in xs]
    out = []
    for i in range(0, len(origins), batch):
        chunk = origins[i:i + batch]
        x = torch.stack([_to_tensor(padded[y:y + tile, x0:x0 + tile], device) for x0, y in chunk])
        heat, reg = net(x)
        for (x0, y), dets in zip(chunk, E.decode(heat, reg, thr, k=50, head=net.head_kind)):
            for d in dets:
                out.append({"score": d["score"], "centre": d["centre"] + [x0, y], "corners": d["corners"] + [x0, y]})
    return out, len(origins)


def merge(dets, frac=MERGE_FRAC):
    kept = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        side = E._side(d["corners"])
        if all(np.linalg.norm(d["centre"] - k["centre"]) >= frac * min(side, E._side(k["corners"])) for k in kept):
            kept.append(d)
    return kept


def detect(net, img, device, thr=0.3, mode="full", scales=(1.0,), overlap=128, tile=TILE):
    """-> (detections in the image's own pixels, number of net passes)."""
    allp, passes = [], 0
    for s in scales:
        im = img if s == 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if mode == "full":
            ds, n = detect_full(net, im, device, thr), 1
        else:
            ds, n = detect_tiles(net, im, device, thr, overlap, tile=tile)
        passes += n
        allp += [{"score": d["score"], "centre": d["centre"] / s, "corners": d["corners"] / s} for d in ds]
    return merge(allp), passes


@torch.no_grad()
def refine_det(net, img, det, device, target_side=80.0, win=TILE, min_score=0.05):
    """Second look at one detection: re-run the net on a 320x320 window centred
    on it and scaled so the code is about target_side px wide (inside the
    2.5-10 px/module range the net trained on), then map the strongest
    detection near the window centre back to photo pixels.  Returns the
    refined detection, or the original if the second look finds nothing."""
    side = E._side(det["corners"])
    s = float(np.clip(target_side / max(side, 1.0), 0.25, 4.0))
    c = det["centre"]
    M = np.array([[s, 0, win / 2 - s * c[0]], [0, s, win / 2 - s * c[1]]], np.float64)
    tile = cv2.warpAffine(img, M, (win, win), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    heat, reg = net(_to_tensor(tile, device)[None])
    best = None
    for d in E.decode(heat, reg, min_score, k=20, head=net.head_kind)[0]:
        if np.linalg.norm(d["centre"] - win / 2) < 0.35 * target_side and (best is None or d["score"] > best["score"]):
            best = d
    if best is None:
        return det
    inv = lambda p: (p - win / 2) / s + c
    return {"score": best["score"], "centre": inv(best["centre"]), "corners": inv(best["corners"])}


def photo_truth(codes):
    pos, ign, dis = [], [], []
    for l in codes:
        g = {"quad": np.asarray(l["corners"], float)}
        cov = l.get("covered", 0) / 100.0
        if l["kind"] == "dm":
            (pos if 1 - cov >= 0.5 else ign).append(g)
        elif l["kind"] in ("multi", "qr"):
            dis.append(g)
    return pos, ign, dis


THRS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def evaluate_photos(net, eval_dir, device, thr=0.3, mode="full", scales=(1.0,), out_dir=None, overlap=128, refine=0, tile=TILE,
                    patch_net=None, patch_iters=2):
    """Detect once at the lowest threshold (min(thr, THRS)); report at thr and
    rescored at each of THRS (recall / false positives vs the cut-off)."""
    eval_dir = Path(eval_dir)
    labels = json.load(open(eval_dir / "labels.json"))
    net.eval()
    tot = dict(gt=0, hit=0, fp=0, fpd=0, errs=[], secs=0.0, passes=0)
    sw = {t: dict(gt=0, hit=0, fp=0, errs=[]) for t in THRS}
    ref = dict(hit=0, fp=0, errs=[], errs_before=[])
    pat = dict(errs_before=[], errs=[], hit=0, fp=0, hit_f=0, fp_f=0, gt=0, s_hit=[], s_fp=[])      # patch-net refinement (stage 2)
    per = {}
    low = min(thr, min(THRS))
    for photo, codes in labels.items():
        path = eval_dir / "photos" / photo
        img = cv2.imread(str(path))
        if img is None:
            continue
        img = img[..., ::-1]
        pos, ign, dis = photo_truth(codes)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        all_dets, passes = detect(net, np.ascontiguousarray(img), device, low, mode, scales, overlap, tile)
        for th in THRS:
            m, f, _ = E.score_frame([d for d in all_dets if d["score"] >= th], pos, ign, dis)
            sw[th]["gt"] += len(pos); sw[th]["hit"] += len(m); sw[th]["fp"] += f; sw[th]["errs"] += [x[2] for x in m]
        dets = [d for d in all_dets if d["score"] >= thr]
        if refine:
            first = dets
            for _ in range(refine):
                dets = [refine_det(net, np.ascontiguousarray(img), d, device) for d in dets]
            mb, _, _ = E.score_frame(first, pos, ign, dis)
            ref["errs_before"] += [x[2] for x in mb]
        if patch_net is not None:
            from . import patch as PT
            gray = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
            mb, _, _ = E.score_frame(dets, pos, ign, dis)
            pat["errs_before"] += [x[2] for x in mb]
            new = []
            for d in dets:
                q, sc = PT.refine_corners(patch_net, gray, d["corners"], device, patch_iters)
                new.append({"score": d["score"], "patch_score": sc, "centre": q.mean(0), "corners": q})
            dets = new
            mf, ff, _ = E.score_frame([d for d in dets if d["patch_score"] >= 0.5], pos, ign, dis)
            pat["hit_f"] += len(mf); pat["fp_f"] += ff
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t
        matches, fp, fpd = E.score_frame(dets, pos, ign, dis)
        per[photo] = dict(size=list(img.shape[:2][::-1]), gt=len(pos), hit=len(matches), fp=fp, fp_distractor=fpd,
                          seconds=round(dt, 2), passes=passes,
                          corner_err=round(float(np.mean([m[2] for m in matches])), 3) if matches else None)
        if refine:
            ref["hit"] += len(matches); ref["fp"] += fp; ref["errs"] += [x[2] for x in matches]
        if patch_net is not None:
            pat["hit"] += len(matches); pat["fp"] += fp; pat["errs"] += [x[2] for x in matches]
            hit_ids = {id(m[1]) for m in matches}
            for d in dets:
                pat["s_hit" if id(d) in hit_ids else "s_fp"].append(round(d["patch_score"], 3))
        tot["gt"] += len(pos); tot["hit"] += len(matches); tot["fp"] += fp; tot["fpd"] += fpd
        tot["errs"] += [m[2] for m in matches]; tot["secs"] += dt; tot["passes"] += passes
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            vis = np.ascontiguousarray(img[..., ::-1]).copy()
            hits = {id(m[1]) for m in matches}
            for g in pos:
                cv2.polylines(vis, [np.round(g["quad"]).astype(np.int32)], True, (255, 255, 0), 2)
            for d in dets:
                col = (0, 220, 0) if id(d) in hits else (0, 0, 255)
                q = np.round(d["corners"]).astype(np.int32)
                cv2.polylines(vis, [q], True, col, 3)
                cv2.polylines(vis, [q[[0, 3, 2]]], False, col, 5)
            cv2.imwrite(str(Path(out_dir) / f"{Path(photo).stem}-{mode}.jpg"), cv2.resize(vis, None, fx=0.4, fy=0.4))
    net.train()
    return {"mode": mode, "scales": list(scales), "thr": thr, "recall": tot["hit"] / max(tot["gt"], 1),
            "gt": tot["gt"], "hit": tot["hit"], "fp": tot["fp"], "fp_distractor": tot["fpd"],
            "corner_err_median": float(np.median(tot["errs"])) if tot["errs"] else None,
            "seconds_total": round(tot["secs"], 2), "passes_total": tot["passes"],
            "sweep": [{"thr": t, "recall": sw[t]["hit"] / max(sw[t]["gt"], 1), "hit": sw[t]["hit"], "fp": sw[t]["fp"],
                       "corner_err_median": float(np.median(sw[t]["errs"])) if sw[t]["errs"] else None} for t in THRS],
            "refine": ({"passes": refine, "hit": ref["hit"], "fp": ref["fp"],
                        "corner_err_median_before": float(np.median(ref["errs_before"])) if ref["errs_before"] else None,
                        "corner_err_median_after": float(np.median(ref["errs"])) if ref["errs"] else None,
                        "corner_err_p90_after": float(np.percentile(ref["errs"], 90)) if ref["errs"] else None}
                       if refine else None),
            "patch": ({"iters": patch_iters, "hit": pat["hit"], "fp": pat["fp"],
                       "hit_if_patch_score_ge_0.5": pat["hit_f"], "fp_if_patch_score_ge_0.5": pat["fp_f"],
                       "corner_err_median_before": float(np.median(pat["errs_before"])) if pat["errs_before"] else None,
                       "corner_err_median_after": float(np.median(pat["errs"])) if pat["errs"] else None,
                       "corner_err_p90_before": float(np.percentile(pat["errs_before"], 90)) if pat["errs_before"] else None,
                       "corner_err_p90_after": float(np.percentile(pat["errs"], 90)) if pat["errs"] else None,
                       "patch_scores_true": sorted(pat["s_hit"]), "patch_scores_false": sorted(pat["s_fp"])}
                      if patch_net is not None else None),
            "per_photo": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--mode", choices=["full", "tiles"], default="full")
    ap.add_argument("--scales", default="1")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--tile", type=int, default=TILE, help="tile size for --mode tiles (trained at 320, any size works)")
    ap.add_argument("--eval-dir", default="/mnt/backup/Models/dmnn/eval")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir")
    ap.add_argument("--refine", type=int, default=0, help="refine passes per detection")
    ap.add_argument("--patch", help="patch-net checkpoint: stage-2 corner refinement (dmnn.patch)")
    ap.add_argument("--patch-iters", type=int, default=2)
    a = ap.parse_args()
    net = E.load_net(a.ckpt, a.device)
    pnet = None
    if a.patch:
        from . import patch as PT
        pnet = PT.load_patch(a.patch, a.device)
    r = evaluate_photos(net, a.eval_dir, a.device, a.thr, a.mode, tuple(float(s) for s in a.scales.split(",")),
                        a.out_dir, a.overlap, a.refine, a.tile, pnet, a.patch_iters)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
