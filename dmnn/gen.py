"""Generate and cache synthetic frames (PLAN.md, Caching and publishing).

    python -m dmnn.gen OUT --start 0 --count 10000 [--procs N]
                       [--bg-index INDEX.json --images DIR]

Writes, under OUT:
    frames/<seed//1000>/<seed>.png   lossless 320x320 RGB, no sensor noise, no JPEG
    labels-<start>-<count>.jsonl     one record per frame

A record: {"id": seed, "file": relative path, "bg": "procedural" |
"photo:<name>", "gen": generator version, "labels": [...]}.  Labels are those
of synth.render (quad, cls, n, visible, covered, outside, margins,
px_per_module, tilt, theta); quads are in 320-px frame coordinates, in the
canonical order of the upright symbol.

Frames are deterministic in (seed, generator version, background list), so
seed ranges can be split across machines and re-run; an existing labels file
is read first and its seeds are skipped (resume).  Without --bg-index only
procedural backgrounds are used: that output is entirely ours and is the
publishable variant (photo backgrounds inherit the licence questions in
PLAN.md, Licensing).  Noise and JPEG are NOT applied here; see synth.degrade,
which the loader applies at train time.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2

from . import synth

_BG = ()


def gen_version():
    """Changes whenever synth.py does, so a frame can be tied to its generator
    even before the repo has commits."""
    return "synth-" + hashlib.sha1(Path(synth.__file__).read_bytes()).hexdigest()[:10]


def background_list(index, images, split="train"):
    """Photos that hold no single-region DataMatrix (so none is unlabeled
    under a synthetic code), from one split of the public set; validation
    frames must use the val split or the same photos leak into both."""
    idx = json.load(open(index))["images"]
    return [str(Path(images) / i["file"]) for i in idx            # file order = seed determinism
            if i["split"] == split and not any(o["cls"] in ("dm", "ignore") for o in i["objs"])][:2000]


def _init(bgs):
    global _BG
    _BG = bgs
    synth.encoder()


def _work(args):
    seed, out = args
    img, labels, info = synth.render(seed, _BG)
    rel = f"frames/{seed // 1000:04d}/{seed:08d}.png"
    path = Path(out) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return {"id": seed, "file": rel, "bg": info["bg"], "gen": gen_version(), "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--bg-index")
    ap.add_argument("--images")
    ap.add_argument("--bg-split", default="train", choices=["train", "val", "test"])
    a = ap.parse_args()
    bgs = background_list(a.bg_index, a.images, a.bg_split) if a.bg_index else []
    a.out.mkdir(parents=True, exist_ok=True)
    labels_path = a.out / f"labels-{a.start}-{a.count}.jsonl"
    done = set()
    if labels_path.exists():
        done = {json.loads(l)["id"] for l in open(labels_path) if l.strip()}
    todo = [(s, str(a.out)) for s in range(a.start, a.start + a.count) if s not in done]
    print(f"{gen_version()}: {len(todo)} frames to make ({len(done)} already done), "
          f"{a.procs} procs, {'photo+procedural' if bgs else 'procedural'} backgrounds", flush=True)
    t, n = time.time(), 0
    with Pool(a.procs, initializer=_init, initargs=(bgs,)) as pool, open(labels_path, "a") as f:
        for rec in pool.imap_unordered(_work, todo, chunksize=4):
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            n += 1
            if n % 500 == 0:
                f.flush()
                print(f"  {n}/{len(todo)}  {n / (time.time() - t):.1f} frames/s", flush=True)
    dt = time.time() - t
    size = sum(p.stat().st_size for p in (a.out / "frames").rglob("*.png"))
    print(f"done: {n} frames in {dt:.0f}s ({n / max(dt, 1e-9):.1f}/s); {size / 1e6:.0f} MB of PNG under {a.out}")


if __name__ == "__main__":
    sys.exit(main())
