"""Run a queue of training jobs, one at a time, on this host.

python scripts/runq.py --queue FILE --runs DIR --data DIR [--w1 CKPT] [--workers N]

FILE has one job per line:   KIND NAME ARGS...      (# comments and blank lines ignored)
  dense NAME ARGS   -> python -m dmnn.train  --data D --out RUNS/NAME --workers N --eval-every 999 --val-n 400 ARGS
  patch NAME ARGS   -> python -m dmnn.patch  --data D --out RUNS/NAME --workers N --eval-every 5000 --val-n 600 ARGS
ARGS may use {W1} (the stage-2 checkpoint to start cascade runs from).  A job whose RUNS/NAME/results.json
exists, or that failed before (RUNS/NAME.failed), is skipped.  The file is re-read after every job, so
lines can be appended while the queue runs.  Writes RUNS/QUEUE_DONE when nothing is left.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--queue", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--w1", default="")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()
runs = Path(a.runs); runs.mkdir(parents=True, exist_ok=True)
code = Path(__file__).resolve().parent.parent
(runs / "QUEUE_DONE").unlink(missing_ok=True)


def jobs():
    for line in Path(a.queue).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            kind, name, rest = (line.split(None, 2) + [""])[:3]
            yield kind, name, rest.replace("{W1}", a.w1)


def log(msg):
    with open(runs / "queue.log", "a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


while True:
    todo = [j for j in jobs() if not (runs / j[1] / "results.json").exists() and not (runs / f"{j[1]}.failed").exists()]
    if not todo:
        break
    kind, name, rest = todo[0]
    mod, extra = (("dmnn.train", ["--eval-every", "999", "--val-n", "400"]) if kind == "dense" else ("dmnn.patch", ["--eval-every", "5000", "--val-n", "600"]))
    host_eval = Path(a.data).parent / "eval"                 # other hosts keep the eval set beside the frames
    if kind == "dense" and (host_eval / "crops.json").exists():
        extra = [*extra, "--eval-dir", str(host_eval)]
    cmd = [sys.executable, "-W", "ignore", "-m", mod, "--data", a.data, "--out", str(runs / name), "--workers", str(a.workers), *extra, *shlex.split(rest)]
    log(f"start {name}: {' '.join(shlex.split(rest))}")
    t = time.time()
    with open(runs / f"{name}.log", "w") as f:
        rc = subprocess.call(cmd, cwd=code, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "1"})
    ok = (runs / name / "results.json").exists()
    log(f"{'done' if ok else 'FAILED rc=%d' % rc} {name} in {(time.time() - t) / 60:.1f} min")
    if not ok:
        (runs / f"{name}.failed").write_text(f"rc={rc}\n")
(runs / "QUEUE_DONE").write_text(time.strftime("%F %T\n"))
log("queue done")
