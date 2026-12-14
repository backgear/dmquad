"""Simulate int8 quantisation of the patch net, to see what a TFLite int8 export would cost.

python scripts/quantsim.py PATCH_CKPT [N_BATCHES]

What it does, in the way TFLite's post-training quantisation does it:
  * folds each BatchNorm into the conv before it;
  * weights: per-output-channel symmetric int8;
  * activations: every conv / linear output (after its ReLU6) is rounded to 8 bits.
    ReLU6 outputs have a known range [0, 6]; the last linear layer has none, so its
    range comes from calibration batches (training-style patches);
  * the input is already 8-bit (uint8 / 255).
It runs in float with rounding in between, so it shows the accuracy cost, not the speed.
(None of our CPUs has AVX2, so int8 speed has to be measured on the target machine.)
Prints the validation numbers (fp32 vs int8) and the real-photo refinement error.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, patch as PT


def fold_bn(m):
    for name, child in list(m.named_children()):
        fold_bn(child)
    if isinstance(m, nn.Sequential):
        kids = list(m.children())
        for i in range(len(kids) - 1):
            if isinstance(kids[i], nn.Conv2d) and isinstance(kids[i + 1], nn.BatchNorm2d):
                m[i] = fuse_conv_bn_eval(kids[i].eval(), kids[i + 1].eval())
                m[i + 1] = nn.Identity()
    return m


def quant_weights(m):
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w = mod.weight.data
            flat = w.reshape(w.shape[0], -1)
            s = flat.abs().amax(1).clamp(min=1e-8) / 127.0
            mod.weight.data = (torch.round(flat / s[:, None]).clamp(-127, 127) * s[:, None]).reshape(w.shape)


class FakeQ(nn.Module):
    """Rounds to 8 bits over [lo, hi]; range fixed or calibrated.  per_channel (a
    diagnostic, not something TFLite activations can do) gives each output its own range."""
    PER_CHANNEL = False
    GROUPS = None            # e.g. [(0, 2), (2, 13), (13, 14)]: output slices that each get their own range

    def __init__(self, lo=None, hi=None):
        super().__init__()
        self.lo, self.hi, self.calibrating = lo, hi, lo is None
        self.seen = None

    def forward(self, x):
        if self.calibrating:
            if self.GROUPS:
                lo = torch.stack([x[:, a:b].min() for a, b in self.GROUPS]); hi = torch.stack([x[:, a:b].max() for a, b in self.GROUPS])
                self.seen = (lo, hi) if self.seen is None else (torch.minimum(self.seen[0], lo), torch.maximum(self.seen[1], hi))
                return x
            lo, hi = (x.amin(0), x.amax(0)) if self.PER_CHANNEL else (x.min(), x.max())
            self.seen = (lo, hi) if self.seen is None else (torch.minimum(self.seen[0], lo), torch.maximum(self.seen[1], hi))
            return x
        if self.GROUPS and torch.is_tensor(self.hi) and self.hi.numel() == len(self.GROUPS):
            outs = []
            for g, (a, b) in enumerate(self.GROUPS):
                sc = (self.hi[g] - self.lo[g]) / 255.0
                outs.append(torch.round((x[:, a:b].clamp(min=self.lo[g], max=self.hi[g]) - self.lo[g]) / sc) * sc + self.lo[g])
            return torch.cat(outs, 1)
        s = (self.hi - self.lo) / 255.0
        return torch.round((x.clamp(min=self.lo, max=self.hi) - self.lo) / s) * s + self.lo

    def freeze(self):
        if self.calibrating:
            self.lo, self.hi, self.calibrating = self.seen[0], self.seen[1], False


def insert_actq(m):
    """Quantise after every ReLU6 (range 0..6); after the last Linear (calibrated)."""
    qs = []
    for name, child in list(m.named_children()):
        if isinstance(child, nn.ReLU6):
            q = FakeQ(0.0, 6.0); setattr(m, name, nn.Sequential(child, q))
        else:
            qs += insert_actq(child)
    if isinstance(m, nn.Sequential):
        kids = list(m.children())
        if isinstance(kids[-1], nn.Linear):
            q = FakeQ(); m.append(q); qs.append(q)
    return qs


def build(ckpt, dev, calib_batches):
    net = PT.load_patch(ckpt, dev).eval()
    q = copy.deepcopy(net)
    fold_bn(q); quant_weights(q)
    qs = insert_actq(q)
    ds = PT.PatchDataset(D.load_records("/mnt/backup/Models/dmnn/synth/v1")[:20000], train=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4, shuffle=True)
    with torch.no_grad():
        for i, (x, *_r) in enumerate(dl):
            if i >= calib_batches:
                break
            q(x.flatten(0, 1).to(dev).float() / 255.0)
    for f in qs:
        f.freeze()
    return net, q.eval()


if __name__ == "__main__":
    ck = sys.argv[1]; nb = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    FakeQ.PER_CHANNEL = len(sys.argv) > 3 and sys.argv[3] == "per-channel-last"
    if len(sys.argv) > 3 and sys.argv[3] == "split3":
        FakeQ.GROUPS = [(0, 2), (2, 13), (13, 14)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fp, q = build(ck, dev, nb)
    recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
    recs = recs[::max(1, len(recs) // 300)][:300]
    vl = PT.make_loader(recs, False, 16, 4, seed=12345)
    for name, net in (("fp32", fp), ("int8 sim", q)):
        r = PT.evaluate(net, vl, dev)
        b = r["by_n"]
        print(f"{name:9s} corner median {r['corner_err_median']:.4f}  p90 {r['corner_err_p90']:.3f}  within 1 module {r['within_1_module']:.3f}  "
              f"10x10 {b.get(10, {}).get('median_modules')} mod  18x18 {b.get(18, {}).get('median_modules')} mod  pos score {r['score_pos_median']:.3f}  acc {r['acc_at_0.5']:.3f}")
    last = [m for m in q.modules() if isinstance(m, FakeQ) and m.calibrating is False and not (isinstance(m.hi, float) and m.hi == 6.0)]
    print("last-layer output range(s):", [[(round(float(a), 2), round(float(b), 2)) for a, b in zip(f.lo.reshape(-1), f.hi.reshape(-1))][:14] for f in last])
