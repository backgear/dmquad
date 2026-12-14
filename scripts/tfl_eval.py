"""Score a TFLite model with the same evals as the torch net.

python scripts/tfl_eval.py dense MODEL.tflite [THREADS]    # synthetic val + the 5 real photos (tile 320)
python scripts/tfl_eval.py patch MODEL.tflite [THREADS]    # patch net on synthetic val patches
python scripts/tfl_eval.py dense-torch CKPT                # the torch net, same code path, for comparison

The TFLite model runs in the TensorFlow venv (a separate Python); this venv talks to it
over a pipe, so every eval in dmnn/ can call it as if it were a torch net.
"""
import io
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import data as D, eval as E, infer as I, patch as PT

TFPY = "/mnt/backup/Models/dmnn/tfvenv/bin/python"
RUN = str(Path(__file__).parent / "tfl_run.py")


class TFL:
    """Calls the worker; returns the model's outputs as numpy arrays."""
    def __init__(self, model, threads=1):
        self.p = subprocess.Popen([TFPY, "-I", RUN, "serve", model, str(threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  env={"TF_CPP_MIN_LOG_LEVEL": "3", "PATH": "/usr/bin"})

    def __call__(self, x):
        b = io.BytesIO(); np.save(b, np.ascontiguousarray(x, dtype=np.float32)); b = b.getvalue()
        self.p.stdin.write(struct.pack("<Q", len(b))); self.p.stdin.write(b); self.p.stdin.flush()
        n = struct.unpack("<Q", self.p.stdout.read(8))[0]
        out = []
        for _ in range(n):
            m = struct.unpack("<Q", self.p.stdout.read(8))[0]
            out.append(np.load(io.BytesIO(self.p.stdout.read(m))))
        return {o.shape[-1]: o for o in out}              # TFLite may reorder outputs; the widths differ, so key by them

    def close(self):
        self.p.stdin.close(); self.p.wait()


class DenseTFL(torch.nn.Module):
    """A TFLite dense net that evaluate_val / evaluate_photos can call like torch's Net."""
    head_kind = "corner"

    def __init__(self, model, threads=1):
        super().__init__()
        self.t = TFL(model, threads)

    def forward(self, x):
        g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).permute(0, 2, 3, 1).cpu().numpy()
        o = self.t(g)
        heat, corners, offs = o[1], o[8], o[2]
        nchw = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()
        return nchw(heat), torch.cat([nchw(corners), nchw(offs)], 1)


def fmt_val(v):
    return f"recall {v['recall']:.3f}  fp/frame {v['fp_per_frame']:.3f}  corner {v['corner_err_median']:.4f}"


def dense(model, threads, torch_ckpt=None):
    dev = "cpu"
    net = E.load_net(torch_ckpt, dev) if torch_ckpt else DenseTFL(model, threads)
    recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
    recs = recs[::max(1, len(recs) // 400)][:400]
    v = E.evaluate_val(net, recs, dev)
    print("synthetic val (400 frames):", fmt_val(v))
    p = I.evaluate_photos(net, "/mnt/backup/Models/dmnn/eval", dev, 0.3, "tiles", (0.5, 1.0), None, 128, 0, 320)
    print(f"real photos (5, tile 320, scales 0.5 and 1): hit {p['hit']}/{p['gt']}  fp {p['fp']}  corner {p['corner_err_median']:.4f}")


def patch(model, threads):
    recs = [r for r in D.load_records("/mnt/backup/Models/dmnn/synth/v1") if r["id"] >= 900000]
    recs = recs[::max(1, len(recs) // 300)][:300]
    ds = PT.PatchDataset(recs, train=False, seed=12345)
    t = TFL(model, threads)
    errs, nm, sp, sn = [], [], [], []
    for i in range(len(ds)):
        x, quad, par, n, y, _h = ds[i]
        o3 = t(x.permute(0, 2, 3, 1).float().numpy() / 255.0)
        a, g, s = o3[2], o3[11], o3[1]
        o = torch.from_numpy(np.concatenate([a, g, s], 1))
        e = PT.corner_dist(PT.to_quad(o), quad)
        pos = y > 0.5
        errs += e[pos].tolist(); nm += (e[pos] * n[pos]).tolist()
        sp += torch.sigmoid(o[pos, 13]).tolist(); sn += torch.sigmoid(o[~pos, 13]).tolist()
    errs = np.array(errs)
    print(f"patch val ({len(errs)} positives): corner median {np.median(errs):.4f}  p90 {np.percentile(errs, 90):.3f}  "
          f"within 1 module {np.mean(np.array(nm) <= 1.0):.3f}  median modules {np.median(nm):.3f}  "
          f"score pos {np.median(sp):.3f} neg {np.median(sn):.3f}  acc@0.5 {(np.sum(np.array(sp) > .5) + np.sum(np.array(sn) <= .5)) / (len(sp) + len(sn)):.3f}")


if __name__ == "__main__":
    kind, m = sys.argv[1], sys.argv[2]
    th = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    if kind == "dense":
        dense(m, th)
    elif kind == "dense-torch":
        dense(None, 1, torch_ckpt=m)
    else:
        patch(m, th)
