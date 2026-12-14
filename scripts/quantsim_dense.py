"""Simulate int8 quantisation of the dense detector: python scripts/quantsim_dense.py DENSE_CKPT [REG_MODE]

As scripts/quantsim.py (BN folded, per-channel int8 weights, every ReLU6 output rounded to
8 bits over [0, 6]) plus the two things the patch net lacks: the top-down path's adds
(range calibrated) and two output tensors, heat and reg.  REG_MODE: "one" = a single range
for all reg channels (what a plain TFLite export gives), "split" = corners / offsets
each with their own range (export reg as two tensors).  Scores fp32 vs int8 on synthetic
val and on the real photos (tiles 640, scales 0.5 and 1).
"""
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dmnn import data as D, eval as E, infer as I
from quantsim import FakeQ, fold_bn, insert_actq, quant_weights


class QDense(nn.Module):
    def __init__(self, net, groups):
        super().__init__()
        self.n = copy.deepcopy(net).eval()
        fold_bn(self.n); quant_weights(self.n)
        self.act = insert_actq(self.n)                      # ReLU6 -> FakeQ(0, 6)   (also catches nothing else)
        self.q_add = nn.ModuleList([FakeQ() for _ in range(3)])
        self.q_heat, self.q_reg = FakeQ(), FakeQ()
        self.reg_groups = groups
        self.in_ch, self.head_kind = net.in_ch, net.head_kind
        # the output convs have no ReLU6: the last-Linear rule in insert_actq does not apply to them

    def forward(self, x):
        n = self.n
        if n.in_ch == 1 and x.shape[1] == 3:
            x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        x = n.stem(x); f4 = n.s4(x); f8 = n.s8(f4); f16 = n.s16(f8); f32 = n.s32(f16)
        p = n.l32(f32)
        p = n.sm16(self.q_add[0](n.l16(f16) + F.interpolate(p, scale_factor=2, mode="nearest")))
        p = n.sm8(self.q_add[1](n.l8(f8) + F.interpolate(p, scale_factor=2, mode="nearest")))
        p = n.sm4(self.q_add[2](n.l4(f4) + F.interpolate(p, scale_factor=2, mode="nearest")))
        p = n.head(p)
        return self.q_heat(n.heat(p)), self.q_reg(n.reg(p))

    def freeze(self):
        for m in self.modules():
            if isinstance(m, FakeQ):
                m.freeze()


def build(ckpt, dev, mode, calib_batches=40):
    net = E.load_net(ckpt, dev).eval()
    reg_ch = net.reg.out_channels
    groups = [(0, reg_ch)] if mode == "one" else ([(0, 8), (8, 10)] if reg_ch == 10 else [(0, 2), (2, 13), (13, reg_ch)])
    q = QDense(net, groups).to(dev).eval()
    # per-group range for reg: reuse FakeQ.GROUPS machinery on that one instance
    class G(FakeQ):
        GROUPS = groups if len(groups) > 1 else None
    q.q_reg = G()
    recs = D.load_records("/mnt/backup/Models/dmnn/synth/v1")[:20000]
    dl = torch.utils.data.DataLoader(D.SynthDataset(recs, train=True, p_gray=0.0), batch_size=16, num_workers=4, shuffle=True)
    with torch.no_grad():
        for i, (x, *_r) in enumerate(dl):
            if i >= calib_batches:
                break
            q(x.to(dev))
    q.freeze()
    return net, q


if __name__ == "__main__":
    ck = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else "one"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fp, q = build(ck, dev, mode)
    recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
    recs = recs[::max(1, len(recs) // 400)][:400]
    for name, net in (("fp32", fp), ("int8 sim (reg: %s)" % mode, q)):
        v = E.evaluate_val(net, recs, dev)
        p = I.evaluate_photos(net, "/mnt/backup/Models/dmnn/eval", dev, 0.3, "tiles", (0.5, 1.0), None, 128, 0, 640)
        print(f"{name:22s} val recall {v['recall']:.3f} fp/frame {v['fp_per_frame']:.3f} corner {v['corner_err_median']:.4f} | "
              f"photos hit {p['hit']}/{p['gt']} fp {p['fp']} corner {p['corner_err_median']:.4f}")
