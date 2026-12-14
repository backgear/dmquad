"""A small CenterNet-style detector for Data Matrix corners.

Input  (B, 3, 320, 320), values in [0, 1].
Output (B, 1, 80, 80) heatmap logits, and (B, 10, 80, 80): 8 corner offsets
(TL, TR, BR, BL; x then y; relative to the centre, in units of CSCALE pixels)
and 2 sub-cell centre offsets.

Backbone: depthwise-separable blocks down to stride 32 (so a 160 px code has
context), then a top-down path with skip connections back to stride 4.  Ops
are limited to conv, depthwise conv, ReLU6, nearest resize, add and sigmoid,
so the net converts cleanly to TFLite (and int8).  The peak extraction and
the corner arithmetic run outside the net (dmnn.eval.decode).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cbr(cin, cout, k=3, s=1, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU6(inplace=True))


def dwsep(cin, cout, s=1):
    return nn.Sequential(cbr(cin, cin, 3, s, groups=cin), cbr(cin, cout, 1))


class Net(nn.Module):
    def __init__(self, width=1.0, in_ch=3, head="corner"):
        """in_ch=1 is a gray net: it accepts the usual 3-channel RGB tensor
        and takes the luminance itself, so data and eval code are unchanged
        (an exported gray net would take the Y plane directly)."""
        super().__init__()
        self.in_ch = in_ch
        self.head_kind = head                 # not 'head': the trunk below already uses that name
        c = [int(round(v * width)) for v in (16, 24, 48, 96, 128)]
        self.stem = cbr(in_ch, c[0], 3, 2)                                   # /2
        self.s4 = nn.Sequential(dwsep(c[0], c[1], 2), dwsep(c[1], c[1]))     # /4
        self.s8 = nn.Sequential(dwsep(c[1], c[2], 2), dwsep(c[2], c[2]))     # /8
        self.s16 = nn.Sequential(dwsep(c[2], c[3], 2), dwsep(c[3], c[3]), dwsep(c[3], c[3]))   # /16
        self.s32 = nn.Sequential(dwsep(c[3], c[4], 2), dwsep(c[4], c[4]), dwsep(c[4], c[4]))   # /32
        d = c[1]
        self.l32, self.l16, self.l8, self.l4 = (cbr(c[4], d, 1), cbr(c[3], d, 1), cbr(c[2], d, 1), cbr(c[1], d, 1))
        self.sm16, self.sm8, self.sm4 = dwsep(d, d), dwsep(d, d), dwsep(d, d)
        self.head = nn.Sequential(dwsep(d, d), dwsep(d, d))
        self.heat = nn.Conv2d(d, 1, 1)
        self.reg = nn.Conv2d(d, POSE_CH if head == "pose" else 10, 1)
        nn.init.constant_(self.heat.bias, -2.19)         # start with ~10% prior, as CenterNet

    def forward(self, x):
        if self.in_ch == 1 and x.shape[1] == 3:
            x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        x = self.stem(x)
        f4 = self.s4(x)
        f8 = self.s8(f4)
        f16 = self.s16(f8)
        f32 = self.s32(f16)
        p = self.l32(f32)
        p = self.sm16(self.l16(f16) + F.interpolate(p, scale_factor=2, mode="nearest"))
        p = self.sm8(self.l8(f8) + F.interpolate(p, scale_factor=2, mode="nearest"))
        p = self.sm4(self.l4(f4) + F.interpolate(p, scale_factor=2, mode="nearest"))
        p = self.head(p)
        return self.heat(p), self.reg(p)


# Output layout of the pose head (17 channels):
#   0:2 cos4t, sin4t   in-plane rotation of the quad, 4-fold symmetric (continuous)
#   2   log(side / 64)
#   3:11 residuals     corner offsets in the code's own frame, / side, beyond a perfect square
#   11:13 centre offset inside the heatmap cell
#   13:17 L orientation logits (which of the 4 corners is where the L is)
POSE_CH = 17


def count_params(m):
    return sum(p.numel() for p in m.parameters())
