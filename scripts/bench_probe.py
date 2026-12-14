"""Step-by-step probe: where does a training step spend its time, and on
which device do the kernels run?  Prints every line immediately."""
import sys
import time

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench_device import BATCH, model  # noqa: E402


def p(*a):
    print(*a, flush=True)


dev = sys.argv[1]
bs = int(sys.argv[2]) if len(sys.argv) > 2 else BATCH
p(f"device={dev} batch={bs} cudnn.benchmark={torch.backends.cudnn.benchmark}")
m = model().to(dev)
opt = torch.optim.SGD(m.parameters(), lr=1e-3)
x = torch.randn(bs, 3, 320, 320, device=dev)


def step():
    loss = m(x).square().mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if dev == "cuda":
        torch.cuda.synchronize()


for i in range(6):
    t = time.perf_counter()
    step()
    p(f"step {i}: {(time.perf_counter() - t) * 1000:8.1f} ms")

if dev == "cuda":
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
        step()
    ev = pr.key_averages()
    cuda_us = sum(e.device_time_total for e in ev if e.device_type.name == "CUDA")
    p(f"profiled step: total CUDA kernel time {cuda_us / 1000:.1f} ms")
    for e in sorted((e for e in ev if e.device_type.name == "CUDA"),
                    key=lambda e: -e.device_time_total)[:6]:
        p(f"  {e.device_time_total / 1000:7.1f} ms  {e.key[:90]}")
