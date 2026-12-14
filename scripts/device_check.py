"""Does training on the GPU lose precision relative to the CPU?

Same initial weights, same fixed batches, fp32 on both devices.  Compares one
forward/backward (outputs, loss, per-parameter gradient), then STEPS AdamW
steps (loss curve and final weights).  Float arithmetic differs by operation
order, so expect ~1e-6 relative on the first step and slow divergence after:
the question is whether it stays small, not whether it is zero.

    python scripts/device_check.py DATA_DIR [STEPS]
"""
import sys
import copy
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from dmnn import data as D, model as M, train as T

root = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40
recs = [r for r in D.load_records(root) if r["id"] < 900000][:16 * 8]
ds = D.SynthDataset(recs, train=False, val_degrade=True)           # deterministic per index
batches = []
for b in range(8):
    items = [ds[b * 16 + j] for j in range(16)]
    batches.append([torch.stack([it[k] for it in items]) for k in range(6)])

torch.manual_seed(0)
base = M.Net()
nets = {"cpu": copy.deepcopy(base), "cuda": copy.deepcopy(base).cuda()}


def loss_of(net, dev, b):
    x, heat, w, idx, cor, off = (t.to(dev) for t in b)
    lh, reg = net(x)
    lc, lo = T.reg_loss(reg, idx, cor, off)
    return T.focal_loss(lh, heat, w) + 2.0 * lc + lo, lh, reg


# 1. one forward/backward
out = {}
for dev, net in nets.items():
    net.train()
    l, lh, reg = loss_of(net, dev, batches[0])
    l.backward()
    out[dev] = (l.item(), lh.detach().cpu(), reg.detach().cpu(), [p.grad.detach().cpu() for p in net.parameters()])
print(f"step-0 loss: cpu {out['cpu'][0]:.7f}  gpu {out['cuda'][0]:.7f}  rel diff {abs(out['cpu'][0] - out['cuda'][0]) / out['cpu'][0]:.2e}")
for name, i in (("heat logits", 1), ("regression", 2)):
    a, b = out["cpu"][i], out["cuda"][i]
    print(f"{name}: max abs diff {float((a - b).abs().max()):.2e}  (range {float(a.abs().max()):.2f})")
rel = [float((a - b).norm() / a.norm().clamp(min=1e-12)) for a, b in zip(out["cpu"][3], out["cuda"][3])]
print(f"gradients: per-tensor relative L2 diff  median {sorted(rel)[len(rel) // 2]:.2e}  max {max(rel):.2e}")

# 2. a short training run on both
opts = {d: torch.optim.AdamW(n.parameters(), 1e-3) for d, n in nets.items()}
for n in nets.values():
    n.zero_grad()
curve = {"cpu": [], "cuda": []}
for s in range(steps):
    b = batches[s % 8]
    for dev, net in nets.items():
        l, _, _ = loss_of(net, dev, b)
        opts[dev].zero_grad(); l.backward(); opts[dev].step()
        curve[dev].append(l.item())
for s in (0, 9, 19, steps - 1):
    if s < steps:
        c, g = curve["cpu"][s], curve["cuda"][s]
        print(f"step {s + 1:3d}: loss cpu {c:.5f}  gpu {g:.5f}  rel diff {abs(c - g) / c:.2e}")
w = [float((p.detach().cpu() - q.detach().cpu()).norm() / p.detach().cpu().norm()) for p, q in zip(nets["cpu"].parameters(), nets["cuda"].parameters())]
print(f"weights after {steps} steps: relative L2 diff  median {sorted(w)[len(w) // 2]:.2e}  max {max(w):.2e}")
