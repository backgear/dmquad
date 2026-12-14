"""Copy the frames of a cached set that have procedural backgrounds into a new set.

python scripts/procedural_subset.py SRC DST
Photo backgrounds come from third-party pages (see PLAN.md, Licensing); a net trained on DST
has seen none of them.  Ids are kept, so the train/validation split is the same.
"""
import json
import shutil
import sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
kept = total = 0
for f in sorted(src.glob("labels-*.jsonl")):
    lines = f.read_text().splitlines()
    keep = [ln for ln in lines if json.loads(ln)["bg"] == "procedural"]
    total, kept = total + len(lines), kept + len(keep)
    for ln in keep:
        rel = json.loads(ln)["file"]
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        if not (dst / rel).exists():
            shutil.copyfile(src / rel, dst / rel)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f.name).write_text("".join(ln + "\n" for ln in keep))
    print(f"{f.name}: {len(keep)} of {len(lines)}", flush=True)
print(f"kept {kept} of {total} frames")
