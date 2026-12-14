"""Run one lane of the experiment queue: python scripts/overnight.py LANE RUNS_DIR

Every run has a fixed step budget (not minutes), so a run means the same thing
on a 1050 Ti, a P620 or a CPU; only wall time differs.  Lanes are the
machines: A is the 1050 Ti on the dev box, B is the P620 on garage.  Each run
writes RUNS_DIR/NAME/results.json; a run that has one is skipped, so
re-running the script resumes after a crash or reboot; a failed run is logged
and the queue goes on.  SUMMARY.md is rewritten after every run.

Environment overrides: DMNN_DATA, DMNN_EVAL, DMNN_WORKERS (for garage).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = os.environ.get("DMNN_DATA", "/mnt/backup/Models/dmnn/synth/v1")
EVAL = os.environ.get("DMNN_EVAL", "/mnt/backup/Models/dmnn/eval")
WORKERS = os.environ.get("DMNN_WORKERS", "8")
S = 12000          # ~190k samples, about 17 min on the 1050 Ti, 24 min on the P620

EXPERIMENTS = [    # (lane, name, steps, extra train.py args)
    ("A", "gpu-4k",     4000,  []),                         # twin of cpu-4k on z2 (PLAN.md, CPU vs GPU)
    ("A", "base",       S,     []),
    ("A", "gray",       S,     ["--input", "gray"]),
    ("A", "dis-ign",    S,     ["--distractors", "ignore"]),
    ("A", "dis-pos",    S,     ["--distractors", "positive"]),
    ("A", "base-s1",    S,     ["--seed", "1"]),
    ("A", "base-36k",   3 * S, []),                         # how undertrained is the 12k run?
    ("A", "stack",      S,     ["--input", "gray", "--distractors", "ignore", "--rel-loss"]),
    ("A", "pose-ign",   S,     ["--input", "gray", "--distractors", "ignore", "--head", "pose"]),
    ("A", "pose-ign-w15", S,   ["--input", "gray", "--distractors", "ignore", "--head", "pose", "--width", "1.5"]),
    ("A", "pose-gray-w3", 6000, ["--input", "gray", "--head", "pose", "--width", "3"]),   # capacity test: does a wide net learn rotation?
    ("B", "rgb",        S,     ["--input", "rgb"]),
    ("B", "cw5",        S,     ["--cw", "5"]),
    ("B", "w15",        S,     ["--width", "1.5"]),
    ("B", "base-s2",    S,     ["--seed", "2"]),
    ("B", "rel-gray",   S,     ["--input", "gray", "--rel-loss"]),
    ("B", "rel-gray-cw5", S,   ["--input", "gray", "--rel-loss", "--cw", "5"]),
    ("B", "pose-gray",  S,     ["--input", "gray", "--head", "pose"]),
]


def main():
    lane, root = sys.argv[1], Path(sys.argv[2])
    root.mkdir(parents=True, exist_ok=True)
    for _, name, steps, extra in [e for e in EXPERIMENTS if e[0] == lane]:
        out = root / name
        # One training job per machine at a time (an orphan from an earlier launch counts).
        # Match our own interpreter at the start of the command line: a bare "m dmnn.train"
        # also matches `ssh other-host ... -m dmnn.train`, which stalled this lane once.
        while subprocess.call(["pgrep", "-f", f"^{sys.executable} -W ignore -m dmnn.train"], stdout=subprocess.DEVNULL) == 0:
            time.sleep(10)
        if (out / "results.json").exists():      # checked after the wait: the job we waited for may have finished it
            continue
        t = time.time()
        with open(root / f"{name}.log", "w") as log:
            rc = subprocess.call([sys.executable, "-W", "ignore", "-m", "dmnn.train", "--data", DATA, "--out", str(out),
                                  "--eval-dir", EVAL, "--steps", str(steps), "--minutes", "1", "--workers", WORKERS,
                                  "--eval-every", "999", "--val-n", "400", *extra],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env={**os.environ, "OMP_NUM_THREADS": "1"})
        print(f"{time.strftime('%H:%M')} {name}: exit {rc} after {(time.time() - t) / 60:.0f} min", flush=True)
        (root / "SUMMARY.md").write_text(subprocess.run([sys.executable, "scripts/summarize.py", str(root)], capture_output=True,
                                                         text=True, cwd=REPO).stdout)


if __name__ == "__main__":
    main()
