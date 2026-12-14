"""Frame-generation throughput on this machine: bench_gen.py [N_FRAMES] [PROCS]"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import synth  # noqa: E402


def work(seed):
    synth.make_frame(seed)
    return 1


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count()
    synth.encoder()
    t = time.time()
    with Pool(procs) as p:
        done = sum(p.imap_unordered(work, range(n), chunksize=2))
    dt = time.time() - t
    print(f"{os.uname().nodename}: {done} frames, {procs} procs, {dt:.1f}s -> {done / dt:.1f} frames/s")
