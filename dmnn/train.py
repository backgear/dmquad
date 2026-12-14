"""Train the detector for a fixed wall-clock budget.

    python -m dmnn.train --data /mnt/backup/Models/dmnn/synth/v1 \\
        --out /mnt/backup/Models/dmnn/runs/r1 --minutes 20

Records with id >= 900000 are validation (their own background split); the
rest train.  fp32 on purpose: fp16 is slower on this Pascal card (PLAN.md).
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import data as D
from . import eval as E
from . import model as M

VAL_FROM = 900000


class Prefetcher:
    """Copy batch N+1 to the GPU on a side stream while the GPU trains on batch N.

    Without it each step does copy, then compute, one after the other.  On a
    gen-1 x4 link (the P104) the copy alone is 12 ms of a ~70 ms step.  The
    main stream waits for the copy only when it is about to use it, and
    record_stream() tells the allocator the tensors are still in use there, so
    their memory is not reused early.  The loader must pin its batches."""

    def __init__(self, loader, dev):
        self.loader, self.dev = loader, dev
        self.side = torch.cuda.Stream() if dev == "cuda" else None

    def __len__(self):
        return len(self.loader)

    def _fetch(self, it):
        try:
            batch = next(it)
        except StopIteration:
            return None
        if self.side is None:
            return batch
        with torch.cuda.stream(self.side):
            return tuple(t.to(self.dev, non_blocking=True) for t in batch)

    def __iter__(self):
        it = iter(self.loader)
        nxt = self._fetch(it)
        while nxt is not None:
            cur = nxt
            if self.side is not None:
                main = torch.cuda.current_stream()
                main.wait_stream(self.side)             # cur's copy is the only work queued on side so far
                for t in cur:
                    t.record_stream(main)
            nxt = self._fetch(it)                       # starts the next copy; it overlaps with the step on cur
            yield cur


def focal_loss(logits, heat, w):
    """CenterNet focal loss on the centre heatmap.  Cells with w == 0 (an
    ignored, mostly-covered code) contribute nothing."""
    p = logits.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = (heat == 1).float()
    pos_loss = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_loss = -(torch.log(1 - p) * p ** 2 * (1 - heat) ** 4 * (1 - pos) * w).sum()
    return (pos_loss + neg_loss) / pos.sum().clamp(min=1)


def reg_loss(reg, idx, corners, off, rel=False):
    """L1 on the corners at each positive's centre cell, minimised over the 4
    cyclic corner orders (a hidden L must not be punished), plus the sub-cell
    centre offset."""
    B, _, H, W = reg.shape
    flat = reg.flatten(2)                                  # (B, 10, H*W)
    valid = idx >= 0
    if not valid.any():
        return reg.sum() * 0, reg.sum() * 0
    b = torch.arange(B, device=reg.device)[:, None].expand_as(idx)[valid]
    p = flat[b, :, idx[valid]]                             # (N, 10)
    pc = p[:, :8].view(-1, 4, 2)
    tc = corners[valid].view(-1, 4, 2)
    cyc = torch.stack([(pc - torch.roll(tc, k, 1)).abs().mean((1, 2)) for k in range(4)], 1)
    err = cyc.min(1).values
    if rel:
        # absolute-pixel L1 lets big codes dominate; the metric (and the small 10x10s
        # the user cares about) is error relative to the code's own size.  Weight
        # each code by REF / its side, so an 80 px code keeps weight 1.
        side = (tc - torch.roll(tc, 1, 1)).norm(dim=2).mean(1).clamp(min=0.05)
        err = err * (80.0 / D.CSCALE) / side
    return err.mean(), (p[:, 8:10] - off[valid]).abs().mean()


def pose_loss(reg, idx, pose, orient):
    """Pose head at each positive's centre cell: rotation (cos4t, sin4t), log
    size, residuals in the code's frame, and the L orientation; also returns
    the gathered predictions so the caller can add the centre-offset term."""
    flat = reg.flatten(2)
    valid = idx >= 0
    if not valid.any():
        z = reg.sum() * 0
        return z, z, z, z, None
    b = torch.arange(reg.shape[0], device=reg.device)[:, None].expand_as(idx)[valid]
    p = flat[b, :, idx[valid]]                              # (N, 17)
    t, o = pose[valid], orient[valid]
    l1 = lambda a, c: (a - c).abs().mean()
    lo = F.cross_entropy(p[:, 13:17], o, ignore_index=-1) if (o >= 0).any() else p.sum() * 0
    return l1(p[:, 0:2], t[:, 0:2]), l1(p[:, 2], t[:, 2]), l1(p[:, 3:11], t[:, 3:11]), lo, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=float, default=5, help="minutes")
    ap.add_argument("--val-n", type=int, default=400)
    ap.add_argument("--eval-dir", default="/mnt/backup/Models/dmnn/eval")
    ap.add_argument("--input", choices=["rgbaug", "rgb", "gray"], default="rgbaug",
                    help="rgbaug: RGB, 20%% random gray; rgb: RGB only; gray: 1-channel net")
    ap.add_argument("--distractors", choices=["negative", "ignore", "positive"], default="negative")
    ap.add_argument("--cw", type=float, default=2.0, help="corner loss weight")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head", choices=["corner", "pose"], default="corner",
                    help="corner: regress the 4 corners; pose: rotation (cos4t, sin4t), size, residuals, L class")
    ap.add_argument("--rel-loss", action="store_true", help="weight each code's corner loss by 1/size")
    ap.add_argument("--steps", type=int, default=0,
                    help="stop after this many steps (and schedule the lr by steps) instead of by minutes; "
                         "for comparing devices at equal work")
    ap.add_argument("--mosaic", type=int, default=1,
                    help="n: train on n x n mosaics of cached frames (input 320n px; bs counts mosaics). "
                         "Validation then uses mosaic_val_records, so numbers are not comparable with n=1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch's default)")
    ap.add_argument("--profile", action="store_true", help="log data wait vs step time (syncs the GPU every step, so it slows the run a little)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    dev = a.device
    recs = D.load_records(a.data)
    train = [r for r in recs if r["id"] < VAL_FROM]
    val = [r for r in recs if r["id"] >= VAL_FROM]
    val = val[::max(1, len(val) // a.val_n)][:a.val_n]      # spread over procedural and photo blocks
    if not val:
        print("WARNING: no validation frames (ids >= %d) yet; validating on the last 100 train frames" % VAL_FROM, flush=True)
        val, train = train[-100:], train[:-100]
    if a.mosaic > 1:
        val = D.mosaic_val_records(val, a.mosaic)
    print(f"{len(train)} train frames, {len(val)} val frames" + (f" (as {a.mosaic}x{a.mosaic} mosaics)" if a.mosaic > 1 else ""), flush=True)
    net = M.Net(a.width, 1 if a.input == "gray" else 3, a.head).to(dev)
    print(f"params: {M.count_params(net):,}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    dl = DataLoader(D.SynthDataset(train, train=True, p_gray=0.0 if a.input != "rgbaug" else 0.2, policy=a.distractors, as_uint8=True, mosaic=a.mosaic), batch_size=a.bs, shuffle=True, drop_last=True,
                    num_workers=a.workers, persistent_workers=True, pin_memory=(dev == "cuda"), prefetch_factor=4)
    budget = a.minutes * 60
    t0 = time.time()
    step, last_eval, log = 0, t0, []
    acc = {"hm": 0.0, "cor": 0.0, "off": 0.0}
    pacc = {"ang": 0.0, "sc": 0.0, "res": 0.0, "or": 0.0}       # pose head terms, for the log only
    done = False
    prof, t_end = {"data": 0.0, "step": 0.0}, time.perf_counter()
    while not done:
        for x, heat, w, idx, cor, off, pose, orient in Prefetcher(dl, dev):
            if a.profile:
                t_got = time.perf_counter(); prof["data"] += t_got - t_end
            el = time.time() - t0
            if (a.steps and step >= a.steps) or (not a.steps and el > budget):
                done = True
                break
            prog = step / a.steps if a.steps else el / budget
            lr = a.lr * min(1, (step + 1) / 200) * (0.5 * (1 + math.cos(math.pi * prog)) * 0.98 + 0.02)
            for g in opt.param_groups:
                g["lr"] = lr
            x, heat, w, idx, cor, off, pose, orient = (t.to(dev, non_blocking=True) for t in (x, heat, w, idx, cor, off, pose, orient))
            x = x.float().div_(255.0)               # uint8 over the link, float on the GPU: bit-identical to dividing on the CPU
            lh, reg = net(x)
            l_hm = focal_loss(lh, heat, w)
            if a.head == "pose":
                l_ang, l_sc, l_res, l_or, p = pose_loss(reg, idx, pose, orient)
                l_cor = l_ang + l_sc + l_res
                for k_, v_ in (("ang", l_ang), ("sc", l_sc), ("res", l_res), ("or", l_or)):
                    pacc[k_] = pacc[k_] + v_.detach()           # stays on the GPU: float() here would wait for it every step
                l_off = (p[:, 11:13] - off[idx >= 0]).abs().mean() if p is not None else l_cor * 0
                loss = l_hm + a.cw * l_cor + 1.0 * l_off + 0.5 * l_or
            else:
                l_cor, l_off = reg_loss(reg, idx, cor, off, a.rel_loss)
                loss = l_hm + a.cw * l_cor + 1.0 * l_off
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            step += 1
            for k, v in (("hm", l_hm), ("cor", l_cor), ("off", l_off)):
                acc[k] = acc[k] + v.detach()
            if a.profile:                                       # split the step: waiting for data vs the step itself
                torch.cuda.synchronize() if dev == "cuda" else None
                now = time.perf_counter(); prof["step"] += now - t_got; t_end = now
            if step % 100 == 0:
                acc = {k: float(v) for k, v in acc.items()}
                if a.profile:
                    print(f"      profile: data wait {prof['data'] * 10:.1f} ms/step, step {prof['step'] * 10:.1f} ms/step", flush=True)
                    prof = {"data": 0.0, "step": 0.0}
                print(f"step {step:5d} t={el / 60:5.1f}m lr={lr:.5f} hm={acc['hm'] / 100:.3f} "
                      f"cor={acc['cor'] / 100:.3f} off={acc['off'] / 100:.3f}  {step * a.bs * a.mosaic ** 2 / el:.0f} img/s", flush=True)
                if a.head == "pose":
                    print("      pose terms: " + " ".join(f"{k}={float(v) / 100:.3f}" for k, v in pacc.items()) + "  (ang is L1 on cos4t,sin4t; chance ~0.64; or is CE, chance 1.386)", flush=True)
                    pacc = {k: 0.0 for k in pacc}
                acc = {k: 0.0 for k in acc}
            if time.time() - last_eval > a.eval_every * 60:
                last_eval = time.time()
                r = E.evaluate_val(net, val, dev)
                print("  val:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
                torch.save({"model": net.state_dict(), "width": a.width, "in_ch": net.in_ch, "head": a.head, "step": step, "args": vars(a)}, a.out / "ckpt.pt")
    torch.save({"model": net.state_dict(), "width": a.width, "in_ch": net.in_ch, "head": a.head, "step": step, "args": vars(a)}, a.out / "ckpt.pt")
    train_s = time.time() - t0
    print(f"finished: {step} steps, {step * a.bs} samples in {train_s / 60:.1f} min ({step * a.bs / train_s:.0f} img/s)", flush=True)
    r = E.evaluate_val(net, val, dev)
    print("final val:", json.dumps(r, indent=1), flush=True)
    c = None                                    # hand-labelled photos are private; a checkout has none
    if (Path(a.eval_dir) / "crops.json").exists():
        c = E.evaluate_crops(net, a.eval_dir, dev, a.out / "crops_eval.png")
        print("real crops:", json.dumps(c, indent=1), flush=True)
    (a.out / "results.json").write_text(json.dumps({"val": r, "crops": c, "steps": step, "train_seconds": train_s, "args": {k: str(v) for k, v in vars(a).items()}}, indent=1))


if __name__ == "__main__":
    main()
