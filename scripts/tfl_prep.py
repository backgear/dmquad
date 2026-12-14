"""Calibration images and torch reference outputs for the TFLite build.

python scripts/tfl_prep.py dense|patch CKPT OUTDIR

Writes OUTDIR/calib.npy (uint8, N x H x W x 1, training-style: degraded, rotated, etc.),
OUTDIR/ref_in.npy (float32 in [0,1], a few images), OUTDIR/ref_out.npz (the torch net's
outputs for them, NHWC, split the way tfl_build.py splits them) and OUTDIR/weights.npz.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E, patch as PT

kind, ck, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
recs = D.load_records("/mnt/backup/Models/dmnn/synth/v1")
train = [r for r in recs if r["id"] < 900000]
rng = np.random.default_rng(0)
pick = [train[i] for i in rng.choice(len(train), 400, replace=False)]
subprocess.run([sys.executable, str(Path(__file__).parent / "tfl_weights.py"), kind, ck, str(out / "weights.npz")], check=True)
with torch.no_grad():
    if kind == "dense":
        net = E.load_net(ck, "cpu").eval()
        ds = D.SynthDataset(pick, train=True)
        gray = lambda x: (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[..., None]          # (H, W, 1) float [0,1]
        imgs = np.stack([gray(ds[i][0]).numpy() for i in range(len(pick))])
        np.save(out / "calib.npy", np.round(imgs[:300] * 255).astype(np.uint8))
        ref = torch.from_numpy(imgs[300:303]).permute(0, 3, 1, 2).float()
        np.save(out / "ref_in.npy", ref.permute(0, 2, 3, 1).numpy())
        h, r = net(ref)
        h, r = h.permute(0, 2, 3, 1).numpy(), r.permute(0, 2, 3, 1).numpy()
        o = [h, r[..., :8], r[..., 8:10]] if r.shape[-1] == 10 else [h, r[..., :2], r[..., 2:13], r[..., 13:]]
    else:
        net = PT.load_patch(ck, "cpu").eval()
        ds = PT.PatchDataset(pick[:250], train=True)
        x = np.concatenate([ds[i][0].numpy() for i in range(250)])                      # (2000, 1, 128, 128) uint8
        np.save(out / "calib.npy", x.transpose(0, 2, 3, 1))
        ref = torch.from_numpy(x[:4].astype(np.float32) / 255.0)
        np.save(out / "ref_in.npy", ref.permute(0, 2, 3, 1).numpy())
        y = net(ref).numpy()
        o = [y[:, :2], y[:, 2:13], y[:, 13:14]]
np.savez(out / "ref_out.npz", **{f"o{i}": v for i, v in enumerate(o)})
print(kind, "prepared:", {p.name: p.stat().st_size // 1024 for p in out.iterdir()}, "KB")
