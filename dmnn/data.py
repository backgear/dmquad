"""Training data: cached synthetic frames -> network inputs and targets.

Targets are CenterNet-style at stride 4 (an 80x80 grid for a 320 input):

  heat     1 channel; a Gaussian at each positive code's centre cell (peak
           exactly 1 in the centre cell)
  weight   1 channel; 0 where the heatmap loss is ignored (a code that is
           more than half covered or outside the frame: neither a positive
           nor a false positive; PLAN.md, Occlusion policy)
  idx      per object: flat index of its centre cell (or -1 padding)
  corners  per object: its 4 corners relative to its centre, / CSCALE, in the
           code's own canonical order (TL, TR, BR, BL of the upright symbol)
  off      per object: sub-cell offset of the centre, in [0, 1)

Positives are single-region DataMatrix with visible >= VIS_MIN.  Multi-region
DataMatrix and QR are negatives (nothing is drawn for them): the baseline of
the distractor experiment in PLAN.md.  Rotation by 90 degrees is a valid
augmentation (corner identity belongs to the code, not the image axes), flips
are not (a mirrored code is not valid).
"""
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import synth

STRIDE = 4
OUT = 320
G = OUT // STRIDE          # 80
MAXOBJ = 24
CSCALE = 64.0              # corner offsets are divided by this (pixels)
VIS_MIN = 0.5


def load_records(root):
    """All records under root/labels-*.jsonl, each tagged with its root."""
    recs = []
    for f in sorted(glob.glob(str(Path(root) / "labels-*.jsonl"))):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:          # a partial last line from a run still writing
                continue
            r["root"] = str(root)
            recs.append(r)
    return recs


def rot90_quad(q, k):
    """Rotate points (N,2) as np.rot90(img, k) does: (x,y) -> (y, S-x)."""
    q = np.asarray(q, np.float64).copy()
    for _ in range(k % 4):
        q = np.column_stack([q[:, 1], OUT - q[:, 0]])
    return q


SQ = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])        # TL, TR, BR, BL of a unit square (y down)


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def pose_target(q):
    """The pose head's targets for one quad (corners in L order, 4x2):
    11 numbers [cos4t, sin4t, log(side/64), 8 residuals] and the shift k such
    that np.roll(q, k, 0) is the 'angle order' the numbers refer to.

    The rotation enters only as (cos4t, sin4t) of the fixed edge 0->1 / 3->2
    direction, so it is exactly continuous as the code turns.  Decoding takes
    t = atan2(sin4t, cos4t) / 4, in [-45, 45) degrees, and builds the quad as
    c + side * (SQ + residual) @ R(t).T.  k is the roll that makes the
    residuals smallest for that t, so they only hold perspective and lens
    distortion; at the 90-degree wrap k changes and the (small) residuals
    change places, which is the only discontinuity left."""
    q = np.asarray(q, np.float64)
    e = (q[1] - q[0]) + (q[2] - q[3])
    th0 = np.arctan2(e[1], e[0])
    c4, s4 = np.cos(4 * th0), np.sin(4 * th0)
    th = np.arctan2(s4, c4) / 4
    c = q.mean(0)
    side = float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]))
    best = None
    for k in range(4):
        res = ((np.roll(q, k, 0) - c) / side) @ rot(th) - SQ
        cost = np.abs(res).sum()
        if best is None or cost < best[0]:
            best = (cost, k, res)
    _, k, res = best
    return np.concatenate([[c4, s4, np.log(side / CSCALE)], res.reshape(-1)]), k


def pose_to_quad(centre, c4, s4, logs, res):
    """Inverse of pose_target (angle-ordered corners, image pixels)."""
    th = np.arctan2(s4, c4) / 4
    side = CSCALE * np.exp(logs)
    return np.asarray(centre) + side * ((SQ + np.asarray(res).reshape(4, 2)) @ rot(th).T), th


def build_targets(labels, policy="negative", out=OUT, maxobj=MAXOBJ):
    """policy for multi-region DM and QR (PLAN.md, Experiments):
    negative = nothing drawn; ignore = loss masked around them;
    positive = labelled like single-region DM.
    out: input side in pixels (320, or 640 for a 2x2 mosaic); maxobj: codes kept per image."""
    G, MAXOBJ, OUT = out // STRIDE, maxobj, out
    heat = np.zeros((G, G), np.float32)
    weight = np.ones((G, G), np.float32)
    idx = np.full(MAXOBJ, -1, np.int64)
    corners = np.zeros((MAXOBJ, 8), np.float32)
    off = np.zeros((MAXOBJ, 2), np.float32)
    pose = np.zeros((MAXOBJ, 11), np.float32)
    orient = np.full(MAXOBJ, -1, np.int64)
    ys, xs = np.mgrid[0:G, 0:G].astype(np.float32)
    n = 0
    ignore = []
    for l in labels:
        distractor = l["cls"] in ("multi", "qr")
        if l["cls"] != "dm" and not (distractor and policy != "negative"):
            continue
        as_pos = not distractor or policy == "positive"
        q = np.asarray(l["quad"], np.float64)
        c = q.mean(0)
        side = float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]))
        inside = 0 <= c[0] < OUT and 0 <= c[1] < OUT
        if as_pos and l["visible"] >= VIS_MIN and inside and n < MAXOBJ:
            cx, cy = c / STRIDE
            ix, iy = int(cx), int(cy)
            sigma = float(np.clip(side / STRIDE / 6.0, 0.7, 12.0))
            heat = np.maximum(heat, np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * sigma ** 2)))
            idx[n] = iy * G + ix
            corners[n] = ((q - c) / CSCALE).reshape(-1)
            off[n] = (cx - ix, cy - iy)
            pose[n], k = pose_target(q)
            if not distractor:
                orient[n] = k                                          # QR / multi-region: no L to classify
            n += 1
        elif l["visible"] > 0 or not inside:
            ignore.append((c / STRIDE, side / STRIDE / 2))
    for (cx, cy), r in ignore:
        weight[(xs - cx) ** 2 + (ys - cy) ** 2 <= max(r, 1.0) ** 2] = 0
    weight[heat > 0.05] = 1.0           # never ignore where a real positive lives
    return heat[None], weight[None], idx, corners, off, pose, orient


def mosaic_val_records(recs, n=2, seed=0):
    """Composite validation records: each is an n x n mosaic of cached frames (the record's own
    frame in the top-left, the rest drawn from recs), with every label shifted into place.
    SynthDataset renders them; evaluate_val scores against their merged "labels"."""
    rng = np.random.default_rng(seed)
    out = []
    for j, r in enumerate(recs):
        tiles = [r] + [recs[int(k)] for k in rng.integers(len(recs), size=n * n - 1)]
        labels = []
        for t, tr in enumerate(tiles):
            dx, dy = (t % n) * OUT, (t // n) * OUT
            labels += [{**l, "quad": (np.asarray(l["quad"], float) + [dx, dy]).tolist()} for l in tr["labels"]]
        out.append({"id": r["id"], "tiles": tiles, "labels": labels, "root": r["root"], "file": r["file"]})
    return out


class SynthDataset(Dataset):
    def __init__(self, records, train=True, p_gray=0.2, val_degrade=True, policy="negative", as_uint8=False, mosaic=1):
        """train: random degrade (noise, JPEG, gamma), rot90, gray.  Otherwise
        the frame is deterministic; with val_degrade it gets a fixed per-frame
        degradation so validation looks like what the model will see.
        mosaic=n (train): each sample is an n x n mosaic of random cached frames, an input of
        320n px.  A record with "tiles" (mosaic_val_records) is always rendered as its mosaic."""
        self.recs, self.train, self.p_gray, self.val_degrade = records, train, p_gray, val_degrade
        self.policy, self.as_uint8, self.mosaic = policy, as_uint8, mosaic

    def __len__(self):
        return len(self.recs)

    def _frame(self, r, rng, seed):
        """One cached 320 px frame and its labels.  rng: train augmentation (degrade, rot90, gray);
        None: the fixed per-frame degradation of validation."""
        img = cv2.imread(str(Path(r["root"]) / r["file"]))[..., ::-1]
        labels = r["labels"]
        if rng is not None:
            img = synth.degrade(rng, np.ascontiguousarray(img))
            k = int(rng.integers(4))
            if k:
                img = np.rot90(img, k)
                labels = [{**l, "quad": rot90_quad(l["quad"], k).tolist()} for l in labels]
            if rng.random() < self.p_gray:
                g = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
                img = np.repeat(g[..., None], 3, -1)
        elif self.val_degrade:
            img = synth.degrade(np.random.default_rng(seed), np.ascontiguousarray(img))
        return img, labels

    def __getitem__(self, i):
        r = self.recs[i]
        rng = np.random.default_rng() if self.train else None
        tiles = r.get("tiles")
        if tiles is None and self.mosaic > 1 and self.train:
            tiles = [r] + [self.recs[int(j)] for j in rng.integers(len(self.recs), size=self.mosaic ** 2 - 1)]
            tiles = [tiles[j] for j in rng.permutation(len(tiles))]
        if tiles is None:
            img, labels = self._frame(r, rng, i)
            n = 1
        else:
            n = int(round(len(tiles) ** 0.5))
            img, labels = np.zeros((OUT * n, OUT * n, 3), np.uint8), []
            for t, tr in enumerate(tiles):
                im, lb = self._frame(tr, rng, int(tr["id"]))
                dx, dy = (t % n) * OUT, (t // n) * OUT
                img[dy:dy + OUT, dx:dx + OUT] = im
                labels += [{**l, "quad": (np.asarray(l["quad"], float) + [dx, dy]).tolist()} for l in lb]
        heat, weight, idx, corners, off, pose, orient = build_targets(labels, self.policy, out=OUT * n, maxobj=MAXOBJ * n * n)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous()
        if not self.as_uint8:
            x = x.float() / 255.0         # as_uint8: the caller divides on the GPU (4x less to copy over PCIe)
        return x, torch.from_numpy(heat), torch.from_numpy(weight), \
            torch.from_numpy(idx), torch.from_numpy(corners), torch.from_numpy(off), \
            torch.from_numpy(pose), torch.from_numpy(orient)
