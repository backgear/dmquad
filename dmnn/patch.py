"""Second-stage patch net: refine one detection into four accurate corners.

The dense detector finds codes but places corners about 1.3-1.5 modules off on a
10x10 (PLAN.md, "Corner error by code size").  Its error is a fixed fraction of the
code's side, because one stride-4 cell has to regress all four corners of a code that
may be tilted, and it never learned rotation.  This net has one easier job:

    input   a 128x128 gray patch cut around a detection, rotated by anything,
            scaled so the code's *estimated* side is 64 px
    output  the code's pose in that patch: rotation (cos4t, sin4t), log side,
            centre offset, eight residuals for perspective and lens, and a
            "this is a single-region DM" score

The corners are rebuilt from the pose exactly as the dense pose head does
(data.pose_target / pose_to_quad), so the rotation is continuous and the 4-fold
symmetry of a square is built in.  The loss is the metric itself: mean corner
distance / side, minimised over the 4 cyclic corner orders (a hidden L must not
be punished), plus small terms on the raw pose numbers to steady early training.

Why it should work where the dense net did not: the patch is normalised, so every
code looks about the same size and the net spends all its capacity on one thing;
nothing competes with detection.  Why it might not: the first stage's estimate of
centre and scale is off by up to ~20%, so the net must tolerate that (training
jitters both, and PLAN.md has the measured first-stage errors).  The cost is
one extra net pass per candidate, ~10 M multiply-adds at width 1.

Score: patches centred on a real code are positives; patches on multi-region
DM / QR, and on random background, are negatives.  The score lets later code throw
away the dense net's false positives.  It is not a substitute for decoding.

Run:  python -m dmnn.patch --data DIR --out RUN [--steps N] [--width W] ...
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from . import data as D
from . import synth
from .model import cbr, dwsep

cv2.setNumThreads(1)

P = 128                      # patch size, px
SIDE = 64.0                  # the code's estimated side maps to this many patch px (== data.CSCALE)
K = 8                        # patches per frame: one expensive PNG decode + degrade feeds several
NOUT = 14                    # 3 pose + 8 residuals + 2 centre offset + 1 score logit


def set_geometry(p, side):
    """Patch size and the px the code's side maps to (experiments; checkpoints record them)."""
    global P, SIDE
    P, SIDE = int(p), float(side)


# --------------------------------------------------------------------------- geometry

def patch_matrix(centre, side_est, phi=0.0):
    """2x3 matrix taking frame px to patch px: the point `centre` goes to the patch
    centre, `side_est` px become SIDE px, and the frame is turned by phi radians."""
    s = SIDE / max(side_est, 1.0)
    c, sn = s * math.cos(phi), s * math.sin(phi)
    R = np.array([[c, -sn], [sn, c]])
    t = np.array([P / 2, P / 2]) - R @ np.asarray(centre, float)
    return np.hstack([R, t[:, None]])


def apply_m(M, pts):
    pts = np.asarray(pts, float)
    return pts @ M[:, :2].T + M[:, 2]


def invert_m(M):
    A = np.vstack([M, [0, 0, 1]])
    return np.linalg.inv(A)[:2]


def cut_patch(gray, centre, side_est, phi=0.0):
    M = patch_matrix(centre, side_est, phi)
    return cv2.warpAffine(gray, M, (P, P), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), M


# --------------------------------------------------------------------------- data

class PatchDataset(Dataset):
    """One item = one cached frame -> K patches with targets.

    Positives: a random single-region DM with >= 50% visible, centre jittered by
    ~12% of its side (clipped at 30%) and scale by up to +-30%, turned by a random
    angle.  Those are the first stage's typical errors and then some.
    Negatives (p_neg of patches): a multi-region DM / QR with the same jitter, or a
    random spot and scale that is not on any DM.  Training degrades the frame
    (gamma, noise, JPEG) before cutting, as it would be at deployment."""

    def __init__(self, records, train=True, p_neg=0.25, seed=0, hardneg=None, jit_c=0.12, jit_s=0.3, fine=False, rot_sigma=5.0, all_codes=False):
        """all_codes: multi-region DM and QR are positives too (the module count recorded for a QR is 0).
        jit_c / jit_s: centre jitter sigma (fraction of the side; clipped at 2.5 sigma) and scale jitter (+-, log).
        fine: the cascade stage.  Positives are cut turned upright (by the true angle plus N(0, rot_sigma) degrees)
        instead of by a random angle, so the net only ever sees a nearly aligned code and can spend everything on
        precision; pair it with small jit_c / jit_s.  hardneg: {frame id (str): [{"c": [x, y], "s": side}]}, the dense net's false
        positives (scripts/mine_hardneg.py).  A frame that has some gets more negatives,
        most of them cut at those spots."""
        self.recs, self.train, self.p_neg, self.seed = records, train, p_neg, seed
        self.hardneg = hardneg or {}
        self.jit_c, self.jit_s, self.fine, self.rot_sigma = jit_c, jit_s, fine, rot_sigma
        self.all_codes = all_codes

    def __len__(self):
        return len(self.recs)

    @staticmethod
    def _cs(l):
        q = np.asarray(l["quad"], float)
        return q.mean(0), float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]))

    def __getitem__(self, i):
        r = self.recs[i]
        rng = np.random.default_rng() if self.train else np.random.default_rng(self.seed + i)
        img = np.ascontiguousarray(cv2.imread(str(Path(r["root"]) / r["file"]))[..., ::-1])
        img = synth.degrade(rng if self.train else np.random.default_rng(i), img)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        pos, dis, allc = [], [], []
        for l in r["labels"]:
            c, s = self._cs(l)
            if l["cls"] == "dm":
                allc.append((c, s))
                if l["visible"] >= D.VIS_MIN and 0 <= c[0] < D.OUT and 0 <= c[1] < D.OUT:
                    pos.append(l)
            elif l["cls"] in ("multi", "qr"):
                if not self.all_codes:
                    dis.append(l)
                    continue
                allc.append((c, s))
                if l["visible"] >= D.VIS_MIN and 0 <= c[0] < D.OUT and 0 <= c[1] < D.OUT:
                    pos.append(l)
        hn = self.hardneg.get(str(r["id"]), [])
        p_neg = 0.5 if hn else self.p_neg
        hard = np.zeros(K, np.float32)
        x = np.zeros((K, 1, P, P), np.uint8)
        quad = np.zeros((K, 4, 2), np.float32)
        par = np.zeros((K, 5), np.float32)      # cos4t, sin4t, log(side/64), dx, dy (in sides... see below)
        nmod = np.zeros(K, np.float32)
        y = np.zeros(K, np.float32)
        for j in range(K):
            positive = bool(pos) and rng.random() >= p_neg
            if positive:
                l = pos[rng.integers(len(pos))]
                c, s = self._cs(l)
            elif hn and rng.random() < 0.7:
                h = hn[rng.integers(len(hn))]
                l, c, s = None, np.asarray(h["c"], float), float(h["s"])
                hard[j] = 1.0
            elif dis and rng.random() < 0.5:
                l = dis[rng.integers(len(dis))]
                c, s = self._cs(l)
            else:
                l = None
                for _ in range(10):
                    c = rng.uniform(0, D.OUT, 2); s = rng.uniform(20, 160)
                    if all(np.linalg.norm(c - cc) > 0.6 * (s + ss) for cc, ss in allc):
                        break
            d = np.clip(rng.normal(0, self.jit_c * s, 2), -2.5 * self.jit_c * s, 2.5 * self.jit_c * s)
            c2, s2 = c + d, s * math.exp(rng.uniform(-self.jit_s, self.jit_s))
            if self.fine:
                phi = math.radians(rng.normal(0, self.rot_sigma))
                if positive:
                    p11, _ = D.pose_target(np.asarray(l["quad"], float))
                    phi += -math.atan2(p11[1], p11[0]) / 4
            else:
                phi = rng.uniform(0, 2 * math.pi)
            x[j, 0], M = cut_patch(gray, c2, s2, phi)
            if positive:
                q = apply_m(M, l["quad"])
                p11, _ = D.pose_target(q)
                quad[j] = q
                par[j] = [p11[0], p11[1], p11[2], *((q.mean(0) - P / 2) / SIDE)]
                nmod[j] = l["n"] or 0             # a QR has no module count here
                y[j] = 1.0
        return (torch.from_numpy(x), torch.from_numpy(quad), torch.from_numpy(par),
                torch.from_numpy(nmod), torch.from_numpy(y), torch.from_numpy(hard))


# --------------------------------------------------------------------------- model

class PatchNet(nn.Module):
    """Depthwise-separable trunk to a 4x4 map, then two small fully connected layers.
    The map is flattened, not pooled: position is the whole point.  Ops are conv,
    depthwise conv, ReLU6, reshape and matmul, so it converts to TFLite / int8."""

    def __init__(self, width=1.0, p=None):
        super().__init__()
        c = lambda n: max(8, int(round(n * width)))
        self.width, self.p = width, int(p or P)
        m = self.p // 32                                               # side of the final map: 4 at 128, 6 at 192
        self.trunk = nn.Sequential(
            cbr(1, c(24), 3, 2),                                       # 64
            dwsep(c(24), c(32), 2), dwsep(c(32), c(32)),               # 32
            dwsep(c(32), c(64), 2), dwsep(c(64), c(64)), dwsep(c(64), c(64)),     # 16
            dwsep(c(64), c(128), 2), dwsep(c(128), c(128)), dwsep(c(128), c(128)),  # 8
            dwsep(c(128), c(192), 2), dwsep(c(192), c(192)),           # 4
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(c(192) * m * m, 256), nn.ReLU6(inplace=True), nn.Linear(256, NOUT))
        nn.init.zeros_(self.fc[-1].weight); nn.init.zeros_(self.fc[-1].bias)    # start at "upright, 64 px, centred"
        with torch.no_grad():
            self.fc[-1].bias[0] = 1.0                                  # cos4t = 1

    def forward(self, x):
        """x: (B, 1, P, P) in [0, 1] -> (B, NOUT)"""
        return self.fc(self.trunk(x))


_SQ = torch.tensor(D.SQ, dtype=torch.float32)


def to_quad(o):
    """Network output (B, NOUT) -> corners (B, 4, 2) in patch px, in angle order
    (the order data.pose_target describes; compare with a min over cyclic rolls)."""
    t = torch.atan2(o[:, 1], o[:, 0]) / 4
    ct, st = torch.cos(t), torch.sin(t)
    R = torch.stack([torch.stack([ct, -st], -1), torch.stack([st, ct], -1)], -2)       # (B, 2, 2)
    pts = (_SQ.to(o.device) + o[:, 3:11].view(-1, 4, 2)) @ R.transpose(1, 2)           # (B, 4, 2)
    side = SIDE * torch.exp(o[:, 2])
    return P / 2 + o[:, 11:13, None].transpose(1, 2) * SIDE + side[:, None, None] * pts


def corner_dist(pred, gt):
    """Mean corner distance / side, min over the 4 cyclic orders.  (B,4,2) each -> (B,)"""
    side = (gt - torch.roll(gt, 1, 1)).norm(dim=2).mean(1).clamp(min=1.0)
    d = torch.stack([torch.sqrt(((pred - torch.roll(gt, k, 1)) ** 2).sum(-1) + 1e-6).mean(1) for k in range(4)], 1)
    return d.min(1).values / side


def losses(o, quad, par, y, nmod=None, alpha=0.0, aux_w=1.0):
    """alpha > 0 weights each code's corner term by (modules / 16) ** alpha: the first stage's
    error is a fixed fraction of the side, so a big code is worth more modules to dmrs."""
    pos = y > 0.5
    bce = nn.functional.binary_cross_entropy_with_logits(o[:, 13], y)
    if not pos.any():
        return bce, bce * 0, bce * 0
    op, qp, pp = o[pos], quad[pos], par[pos]
    cd = corner_dist(to_quad(op), qp)
    corner = (cd * (nmod[pos].clamp(min=8) / 16.0) ** alpha).mean() if alpha and nmod is not None else cd.mean()
    aux = ((op[:, 0:3] - pp[:, 0:3]).abs().mean() * 0.3 + (op[:, 11:13] - pp[:, 3:5]).abs().mean()) * aux_w
    return bce, corner, aux


# --------------------------------------------------------------------------- eval

@torch.no_grad()
def evaluate(net, loader, dev):
    net.eval()
    err, nm, sc_pos, sc_neg, sc_hard = [], [], [], [], []
    for x, quad, par, n, y, hard in loader:
        x = x.flatten(0, 1).to(dev).float() / 255.0
        quad, y, n = quad.flatten(0, 1).to(dev), y.flatten(0, 1).to(dev), n.flatten(0, 1)
        o = net(x)
        pos = y > 0.5
        if pos.any():
            err.append(corner_dist(to_quad(o[pos]), quad[pos]).cpu()); nm.append(n[pos.cpu()])
        s = torch.sigmoid(o[:, 13]).cpu()
        hd = hard.flatten(0, 1) > 0.5
        sc_pos.append(s[pos.cpu()]); sc_neg.append(s[(~pos.cpu()) & (~hd)]); sc_hard.append(s[hd])
    net.train()
    err, nm = torch.cat(err).numpy(), torch.cat(nm).numpy()
    # Headline numbers are single-region DM only, so runs with and without --all-codes compare.
    other = {name: {"n": int(m.sum()), "corner_err_median": float(np.median(err[m])), "corner_err_p90": float(np.percentile(err[m], 90))}
             for name, m in (("multi", nm > 26), ("qr", nm == 0)) if m.any()}
    single = (nm >= 10) & (nm <= 26)
    err, nm = err[single], nm[single]
    sp, sn, sh = torch.cat(sc_pos).numpy(), torch.cat(sc_neg).numpy(), torch.cat(sc_hard).numpy()
    mod = err * nm
    out = {"n_pos": int(len(err)), "corner_err_median": float(np.median(err)), "corner_err_p90": float(np.percentile(err, 90)),
           "modules_median": float(np.median(mod)), "within_1_module": float((mod <= 1).mean()),
           "within_half_module": float((mod <= 0.5).mean()),
           "score_pos_median": float(np.median(sp)), "score_neg_median": float(np.median(sn)) if len(sn) else None,
           "hard_neg_n": int(len(sh)), "hard_neg_score_median": float(np.median(sh)) if len(sh) else None,
           "hard_neg_rejected_at_0.5": float((sh <= 0.5).mean()) if len(sh) else None,
           "acc_at_0.5": float(((sp > 0.5).sum() + (sn <= 0.5).sum() + (sh <= 0.5).sum()) / max(len(sp) + len(sn) + len(sh), 1)),
           "by_n": {}, **({"other": other} if other else {})}
    for n_ in sorted(set(nm.tolist())):
        m = nm == n_
        if m.sum() >= 20:
            out["by_n"][int(n_)] = {"n": int(m.sum()), "median_modules": round(float(np.median(mod[m])), 3),
                                    "within_1_module": round(float((mod[m] <= 1).mean()), 3),
                                    "median_frac": round(float(np.median(err[m])), 4)}
    return out


# --------------------------------------------------------------------------- deployment helper

def _unrot(q, k):
    """Undo k quarter turns of the patch image (np.rot90 sends pixel (x, y) to (y, P-1-x))."""
    for _ in range(k):
        q = torch.stack([(P - 1) - q[..., 1], q[..., 0]], -1)
    return q


def _roll_to(q, ref):
    """The cyclic corner order of q (4x2) that is closest to ref."""
    best = min(range(4), key=lambda s: float(((torch.roll(q, s, 0) - ref) ** 2).sum()))
    return torch.roll(q, best, 0)


def predict_quad(net, patch, dev, tta=False):
    """One patch (P x P uint8) -> (quad in patch px, score).  tta: average over the four 90-degree
    rotations of the patch (test-time augmentation, ~12% lower corner error, 4x the cost)."""
    x = torch.from_numpy(patch)[None, None].to(dev).float() / 255.0
    if not tta:
        o = net(x)
        return to_quad(o)[0].cpu(), float(torch.sigmoid(o[0, 13]))
    qs, sc = [], []
    for k in range(4):
        o = net(torch.rot90(x, k, (2, 3)))
        qs.append(_unrot(to_quad(o)[0].cpu(), k)); sc.append(float(torch.sigmoid(o[0, 13])))
    qs = [qs[0]] + [_roll_to(q, qs[0]) for q in qs[1:]]
    return torch.stack(qs).mean(0), float(np.mean(sc))


@torch.no_grad()
def refine_corners(net, gray, corners, dev, iters=2, derotate=False, tta=False):
    """Refine one detection.  gray: uint8 HxW image; corners: 4x2 from the first stage
    (any cyclic order).  Cuts a patch normalised to the current estimate, runs the net,
    maps the answer back, and repeats with the improved estimate (the second pass sees a
    better-centred, better-scaled code).  Returns (corners in image px, score)."""
    if hasattr(net, "side"):
        set_geometry(net.p, net.side)     # stages may differ in patch geometry (cascade after a 192 px net)
    q = np.asarray(corners, float)
    score = 0.0
    for _ in range(iters):
        c = q.mean(0)
        s = float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]))
        phi = 0.0
        if derotate:                       # cascade stage: cut the patch upright, as it was trained
            p11, _ = D.pose_target(q)
            phi = -math.atan2(p11[1], p11[0]) / 4
        patch, M = cut_patch(gray, c, s, phi)
        qp, score = predict_quad(net, patch, dev, tta)
        q = apply_m(invert_m(M), qp.numpy())
    return q, score


def load_patch(path, dev="cpu"):
    ck = torch.load(path, map_location=dev, weights_only=False)
    set_geometry(ck.get("P", 128), ck.get("side", 64.0))
    net = PatchNet(ck.get("width", 1.0), ck.get("P", 128)).to(dev)
    net.load_state_dict(ck["model"])
    net.side = float(ck.get("side", 64.0))
    return net.eval()


# --------------------------------------------------------------------------- training

def make_loader(recs, train, bs, workers, seed=0, hardneg=None, **ds_kw):
    ds = PatchDataset(recs, train=train, seed=seed, hardneg=hardneg, **ds_kw)
    return DataLoader(ds, batch_size=bs, shuffle=train, num_workers=workers, drop_last=train,
                      persistent_workers=workers > 0, pin_memory=torch.cuda.is_available(), prefetch_factor=4 if workers else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=8, help="frames per batch; each gives K=8 patches")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--val-n", type=int, default=600, help="val frames (x8 patches)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hardneg", help="mined false positives (scripts/mine_hardneg.py); also restricts val to frames that have them")
    ap.add_argument("--P", type=int, default=128, help="patch size (multiple of 32)")
    ap.add_argument("--side", type=float, default=64.0, help="px the code's side maps to")
    ap.add_argument("--jit-c", type=float, default=0.12, help="centre jitter sigma, fraction of the side")
    ap.add_argument("--jit-s", type=float, default=0.3, help="scale jitter, +- log")
    ap.add_argument("--mod-alpha", type=float, default=0.0, help="weight the corner loss by (modules/16)**alpha")
    ap.add_argument("--aux-w", type=float, default=1.0, help="weight of the raw-pose auxiliary terms")
    ap.add_argument("--all-codes", action="store_true", help="multi-region DM and QR are positives, not negatives")
    ap.add_argument("--fine", action="store_true", help="cascade stage: patches cut upright (see PatchDataset)")
    ap.add_argument("--rot-sigma", type=float, default=5.0, help="fine: rotation noise, degrees")
    ap.add_argument("--init", help="start from this patch checkpoint (same width and geometry)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    set_geometry(a.P, a.side)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs = D.load_records(a.data)
    train = [r for r in recs if r["id"] < 900000]
    val = [r for r in recs if r["id"] >= 900000]
    hn = json.loads(Path(a.hardneg).read_text()) if a.hardneg else None
    if hn:
        val = [r for r in val if str(r["id"]) in hn] or val        # val frames that have mined false positives
    val = val[::max(1, len(val) // a.val_n)][:a.val_n]
    dev = a.device
    net = PatchNet(a.width, a.P).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["model"])
    nparam = sum(p.numel() for p in net.parameters())
    print(f"PatchNet width {a.width}: {nparam / 1e6:.2f} M parameters; {len(train)} train frames, {len(val)} val frames", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    kw = dict(jit_c=a.jit_c, jit_s=a.jit_s, fine=a.fine, rot_sigma=a.rot_sigma, all_codes=a.all_codes)
    dl = make_loader(train, True, a.bs, a.workers, hardneg=hn, **kw)
    vl = make_loader(val, False, 16, max(2, a.workers // 2), seed=12345, hardneg=hn, **kw)
    step, t0, acc, log = 0, time.time(), np.zeros(3), []
    done = False
    while not done:
        for x, quad, par, n, y, _hard in dl:
            if step >= a.steps:
                done = True
                break
            lr = a.lr * min(1, (step + 1) / 300) * (0.5 * (1 + math.cos(math.pi * step / a.steps)) * 0.98 + 0.02)
            for g in opt.param_groups:
                g["lr"] = lr
            x = x.flatten(0, 1).to(dev, non_blocking=True).float() / 255.0
            quad, par, y, nm = (t.flatten(0, 1).to(dev, non_blocking=True) for t in (quad, par, y, n))
            o = net(x)
            bce, corner, aux = losses(o, quad, par, y, nm, a.mod_alpha, a.aux_w)
            loss = bce * 0.5 + corner * 10.0 + aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            step += 1
            acc += np.array([float(bce), float(corner), float(aux)])
            if step % 200 == 0:
                el = time.time() - t0
                print(f"step {step:6d} t={el / 60:5.1f}m lr={lr:.5f} bce={acc[0] / 200:.3f} corner={acc[1] / 200:.4f} aux={acc[2] / 200:.4f}  "
                      f"{step * a.bs * K / el:.0f} patch/s", flush=True)
                acc[:] = 0
            if step % a.eval_every == 0 or step == a.steps:
                r = evaluate(net, vl, dev)
                log.append({"step": step, **{k: v for k, v in r.items() if k != "by_n"}})
                print("  val:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "by_n"}), flush=True)
                torch.save({"model": net.state_dict(), "width": a.width, "P": a.P, "side": a.side, "step": step, "args": vars(a)}, out / "ckpt.pt")
    r = evaluate(net, vl, dev)
    torch.save({"model": net.state_dict(), "width": a.width, "P": a.P, "side": a.side, "step": step, "args": vars(a)}, out / "ckpt.pt")
    (out / "results.json").write_text(json.dumps({"val": r, "log": log, "params": nparam, "train_seconds": time.time() - t0,
                                                  "args": vars(a)}, indent=1))
    print("final val:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "by_n"}))
    print("by n (median modules / within 1 module):", {k: (v["median_modules"], v["within_1_module"]) for k, v in r["by_n"].items()})


if __name__ == "__main__":
    main()
