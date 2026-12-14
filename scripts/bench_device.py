"""Compare CPU and GPU training-step speed on a model shaped like ours.

Depthwise-separable stack at 320x320, full fwd+bwd+SGD step.  The GPU run
lasts GPU_SECONDS so utilisation can be watched; nvidia-smi is sampled
during it to confirm the work is really on the GPU, not a CPU fallback.
"""
import subprocess
import threading
import time

import torch
import torch.nn as nn

BATCH = 8   # the desktop leaves ~1.1 GB free on the 4 GB card
GPU_SECONDS = 20


def block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin), nn.ReLU6(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU6(inplace=True))


def model():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU6(),
        block(16, 32, 1), block(32, 48, 2), block(48, 48, 1),
        block(48, 96, 2), block(96, 96, 1), block(96, 160, 2),
        block(160, 160, 1), nn.Conv2d(160, 13, 1))


def run(dev, seconds, amp=False):
    torch.backends.cudnn.benchmark = False
    m = model().to(dev)
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    x = torch.randn(BATCH, 3, 320, 320, device=dev)
    scaler_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if amp \
        else (lambda: torch.autocast("cpu", enabled=False))

    def step():
        with scaler_ctx():
            loss = m(x).float().square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(3):            # warm up (cudnn autotune, allocator)
        step()
    if dev == "cuda":
        torch.cuda.synchronize()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        step()
        n += 1
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return n * BATCH / dt, dt / n * 1000


def sample_smi(stop, out):
    while not stop.is_set():
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,clocks.sm",
             "--format=csv,noheader,nounits"], capture_output=True, text=True)
        out.append(r.stdout.strip())
        time.sleep(1)


if __name__ == "__main__":
    print(f"torch {torch.__version__}, {torch.get_num_threads()} cpu threads, "
          f"batch {BATCH}")
    ips, ms = run("cpu", 15)
    print(f"cpu   fp32: {ips:7.1f} img/s  {ms:7.1f} ms/step")
    for amp in (False, True):
        stop, samples = threading.Event(), []
        th = threading.Thread(target=sample_smi, args=(stop, samples))
        th.start()
        ips, ms = run("cuda", GPU_SECONDS, amp)
        stop.set(); th.join()
        print(f"cuda {'fp16' if amp else 'fp32'}: {ips:7.1f} img/s  {ms:7.1f} ms/step")
        print("  nvidia-smi (util %, mem MiB, W, SM MHz) samples:")
        for s in samples[2:7]:
            print("   ", s)
