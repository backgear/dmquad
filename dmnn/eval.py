"""Decode network output into code detections and score them.

    python -m dmnn.eval RUN_DIR/ckpt.pt --val SYNTH_ROOT [--eval-dir EVAL_DIR]

decode() turns the heatmap into peaks (3x3 max-pool compare, then top-k, so no
NMS op) and each peak into four corners.  A detection matches a ground-truth
code when its centre is within 0.3 of the code's side of the true centre.

What counts as what (PLAN.md, Occlusion policy and Experiments):
  positive   single-region DM, visible >= 0.5: a miss counts against recall
  ignored    a DM that is more than half covered/outside: firing is not an error
  distractor multi-region DM or QR: firing there is a distractor false positive
Everything else a detection lands on is a plain false positive.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import data as D
from . import model as M

THR = 0.3
THRS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


@torch.no_grad()
def decode(heat_logits, reg, thr=THR, k=30, head="corner"):
    """-> per image, a list of {score, centre (2,), corners (4,2)} in 320 px.
    head "pose" also gives orient (the L shift) and rebuilds the quad from
    rotation, size and residuals; its corners are in L order."""
    h = heat_logits.sigmoid()
    keep = (h == F.max_pool2d(h, 3, 1, 1)) & (h > thr)
    out = []
    for b in range(h.shape[0]):
        ys, xs = keep[b, 0].nonzero(as_tuple=True)
        sc = h[b, 0, ys, xs]
        order = sc.argsort(descending=True)[:k]
        ys, xs, sc = ys[order], xs[order], sc[order]
        r = reg[b][:, ys, xs].T.float().cpu().numpy()
        xy = np.stack([xs.cpu().numpy(), ys.cpu().numpy()], 1)
        scs = sc.cpu().numpy()
        if head == "pose":
            cen = (xy + r[:, 11:13]) * D.STRIDE
            dets = []
            for s_, c_, r_ in zip(scs, cen, r):
                qa, _ = D.pose_to_quad(c_, r_[0], r_[1], r_[2], r_[3:11])
                o = int(np.argmax(r_[13:17]))
                dets.append({"score": float(s_), "centre": c_, "corners": np.roll(qa, -o, 0), "orient": o})
            out.append(dets)
        else:
            cen = (xy + r[:, 8:10]) * D.STRIDE
            cor = cen[:, None, :] + r[:, :8].reshape(-1, 4, 2) * D.CSCALE
            out.append([{"score": float(s), "centre": c, "corners": q} for s, c, q in zip(scs, cen, cor)])
    return out


def _side(q):
    q = np.asarray(q, float)
    return float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]))


def corner_error(pred, gt):
    """Mean corner distance / side, minimised over the 4 cyclic corner orders."""
    gt = np.asarray(gt, float)
    return min(np.linalg.norm(pred - np.roll(gt, k, 0), axis=1).mean() for k in range(4)) / _side(gt)


def score_frame(preds, pos, ign, dis):
    """pos/ign/dis: lists of dicts with quad (+ whatever extra). Returns
    (matches, fp, fp_dis): matches = [(gt_index, pred, corner_err)]."""
    pos_c = [np.asarray(g["quad"], float).mean(0) for g in pos]
    pos_s = [_side(g["quad"]) for g in pos]
    taken, matches, fp, fp_dis = set(), [], 0, 0
    for p in sorted(preds, key=lambda p: -p["score"]):
        best, bd = None, 1e9
        for i, (c, s) in enumerate(zip(pos_c, pos_s)):
            d = np.linalg.norm(p["centre"] - c)
            if i not in taken and d < 0.3 * s and d < bd:
                best, bd = i, d
        if best is not None:
            taken.add(best)
            matches.append((best, p, corner_error(p["corners"], pos[best]["quad"])))
            continue
        near = lambda zs: any(np.linalg.norm(p["centre"] - np.asarray(z["quad"], float).mean(0)) < 0.6 * _side(z["quad"]) for z in zs)
        if near(ign):
            continue
        if near(dis):
            fp_dis += 1
        else:
            fp += 1
    return matches, fp, fp_dis


def split_labels(labels):
    pos = [l for l in labels if l["cls"] == "dm" and l["visible"] >= D.VIS_MIN]
    ign = [l for l in labels if l["cls"] == "dm" and 0 < l["visible"] < D.VIS_MIN]
    dis = [l for l in labels if l["cls"] in ("multi", "qr")]
    return pos, ign, dis


def bucket(v, edges, names):
    for e, n in zip(edges, names):
        if v < e:
            return n
    return names[-1]


@torch.no_grad()
def evaluate_val(net, recs, device, bs=32):
    """Scores at THR with breakdowns, plus a sweep over THRS (recall, false
    positives and corner error vs the score threshold)."""
    ds = D.SynthDataset(recs, train=False)
    dl = DataLoader(ds, batch_size=bs, num_workers=4)
    net.eval()
    acc = {t: dict(n_pos=0, hit=0, fp=0, fpd=0, errs=[]) for t in THRS}
    by_n, by_ppm = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    n_frames, i0 = 0, 0
    orient = [0, 0]                                   # correct, total (pose head only)
    by_angle = defaultdict(list)                      # corner error by the code's in-plane angle mod 90
    for x, *_ in dl:
        heat, reg = net(x.to(device))
        dets = decode(heat, reg, min(THRS), head=net.head_kind)
        for j, all_preds in enumerate(dets):
            pos, ign, dis = split_labels(recs[i0 + j]["labels"])
            for t in THRS:
                preds = [p for p in all_preds if p["score"] >= t]
                matches, f, fd = score_frame(preds, pos, ign, dis)
                a = acc[t]
                a["n_pos"] += len(pos); a["hit"] += len(matches); a["fp"] += f; a["fpd"] += fd
                a["errs"] += [m[2] for m in matches]
                if t == THR:
                    for gi_, p_, e_ in matches:
                        q_ = np.asarray(pos[gi_]["quad"], float)
                        v_ = (q_[1] - q_[0]) + (q_[2] - q_[3])
                        by_angle[int((np.degrees(np.arctan2(v_[1], v_[0])) % 90) // 15)].append(e_)
                        if "orient" in p_:
                            orient[1] += 1
                            orient[0] += p_["orient"] == D.pose_target(pos[gi_]["quad"])[1]
                    hit = {m[0] for m in matches}
                    for gi, g in enumerate(pos):
                        for tbl, key in ((by_n, g["n"]), (by_ppm, bucket(g["px_per_module"], (3, 5, 8), ("<3", "3-5", "5-8", ">=8")))):
                            tbl[key][1] += 1
                            tbl[key][0] += gi in hit
            n_frames += 1
        i0 += x.shape[0]
    net.train()
    def row(t):
        a = acc[t]
        return {"thr": t, "recall": a["hit"] / max(a["n_pos"], 1), "fp_per_frame": a["fp"] / n_frames,
                "fp_distractor_per_frame": a["fpd"] / n_frames,
                "corner_err_median": float(np.median(a["errs"])) if a["errs"] else None,
                "corner_err_p90": float(np.percentile(a["errs"], 90)) if a["errs"] else None}
    out = row(THR)
    if orient[1]:
        out["orient_acc"] = orient[0] / orient[1]
    out["corner_err_by_angle"] = {f"{15 * b}-{15 * b + 15}": round(float(np.median(v)), 3) for b, v in sorted(by_angle.items()) if len(v) >= 5}
    out.update(n_pos=acc[THR]["n_pos"], sweep=[row(t) for t in THRS],
               recall_by_n={k: round(v[0] / v[1], 3) for k, v in sorted(by_n.items())},
               recall_by_ppm={k: round(v[0] / v[1], 3) for k, v in sorted(by_ppm.items())})
    return out


def poly_area(q):
    q = np.asarray(q, float)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inside_fraction(q):
    """Fraction of a quad (320-px frame coords) that lies inside the frame."""
    q = np.asarray(q, float)
    a = poly_area(q)
    if a < 1e-6:
        return 0.0
    pad = 960
    m = np.zeros((pad + 640, pad + 640), np.uint8)
    cv2.fillPoly(m, [np.round((q + pad / 2 + 160) * 1).astype(np.int32)], 1)
    c = m[pad // 2 + 160:pad // 2 + 160 + 320, pad // 2 + 160:pad // 2 + 160 + 320].sum()
    return float(c) / a


@torch.no_grad()
def evaluate_crops(net, eval_dir, device, out_png=None, thr=THR):
    """The user's photos, cut into the crops in eval_dir/crops.json, scored
    against hand labels in eval_dir/labels.json (native photo pixels)."""
    eval_dir = Path(eval_dir)
    crops = json.load(open(eval_dir / "crops.json"))
    labels = json.load(open(eval_dir / "labels.json"))
    net.eval()
    tiles = []
    tot = defaultdict(float)
    for photo, cs in crops.items():
        img = cv2.imread(str(eval_dir / "photos" / photo))[..., ::-1]
        codes = labels.get(photo, [])
        for c in cs:
            x, y, w, h = c["box"]
            tile = cv2.resize(np.ascontiguousarray(img[y:y + h, x:x + w]), (320, 320), interpolation=cv2.INTER_AREA)
            sx, sy = 320 / w, 320 / h
            pos, ign, dis = [], [], []
            for l in codes:
                q = (np.asarray(l["corners"], float) - [x, y]) * [sx, sy]
                vis = inside_fraction(q) * (1 - l.get("covered", 0) / 100.0)
                g = {"quad": q, "kind": l["kind"], "vis": vis}
                if l["kind"] == "dm":
                    (pos if vis >= D.VIS_MIN else ign if vis > 0 else []).append(g)
                elif l["kind"] in ("multi", "qr") and vis > 0:
                    dis.append(g)
            xt = torch.from_numpy(tile.copy()).permute(2, 0, 1).float()[None] / 255
            heat, reg = net(xt.to(device))
            preds = decode(heat, reg, thr, head=net.head_kind)[0]
            matches, fp, fpd = score_frame(preds, pos, ign, dis)
            grp = "neg" if c["kind"] == "neg" else ("jitter" if ".j" in c["name"] else "base")
            tot[grp + "_pos"] += len(pos); tot[grp + "_hit"] += len(matches)
            tot[grp + "_fp"] += fp; tot[grp + "_crops"] += 1
            tot[grp + "_err"] += sum(m[2] for m in matches)
            if ".j" not in c["name"] and out_png:
                t = tile[..., ::-1].copy()
                for g in pos + ign:
                    cv2.polylines(t, [np.round(g["quad"]).astype(np.int32)], True,
                                  (255, 255, 0) if any(g is q for q in pos) else (150, 150, 150), 1)
                hitp = {id(m[1]) for m in matches}
                for p in preds:
                    col = (0, 220, 0) if id(p) in hitp else (0, 0, 255)
                    q = np.round(p["corners"]).astype(np.int32)
                    cv2.polylines(t, [q], True, col, 2)
                    cv2.polylines(t, [q[[0, 3, 2]]], False, col, 3)
                    cv2.putText(t, f'{p["score"]:.2f}', tuple(q[0] + [0, -4]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
                cv2.putText(t, f'{photo[:12]}:{c["name"]}', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(cv2.resize(t, (240, 240)))
    net.train()
    if out_png and tiles:
        cols = 8
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out_png), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    res = {}
    for g in ("base", "jitter", "neg"):
        if tot[g + "_crops"]:
            res[g] = {"crops": int(tot[g + "_crops"]), "gt": int(tot[g + "_pos"]), "hit": int(tot[g + "_hit"]),
                      "recall": round(tot[g + "_hit"] / max(tot[g + "_pos"], 1), 3),
                      "fp_per_crop": round(tot[g + "_fp"] / tot[g + "_crops"], 2),
                      "corner_err": round(tot[g + "_err"] / max(tot[g + "_hit"], 1), 3)}
    return res


def load_net(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = M.Net(ck.get("width", 1.0), ck.get("in_ch", 3), ck.get("head", "corner")).to(device)
    net.load_state_dict(ck["model"])
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--val")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--eval-dir", default="/mnt/backup/Models/dmnn/eval")
    ap.add_argument("--out-png")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_net(a.ckpt, dev)
    if a.val:
        recs = [r for r in D.load_records(a.val) if r["id"] >= 900000]
        recs = recs[::max(1, len(recs) // a.n)][:a.n]
        print("synthetic val:", json.dumps(evaluate_val(net, recs, dev), indent=1))
    print("real crops:", json.dumps(evaluate_crops(net, a.eval_dir, dev, a.out_png), indent=1))


if __name__ == "__main__":
    main()
