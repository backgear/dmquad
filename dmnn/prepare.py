"""Turn mapo80/barcodes into one clean index for training.

    python -m dmnn.prepare DATA_DIR

Reads  DATA_DIR/ann/coco_annotations.json, DATA_DIR/dm_sizes.json
        (from scripts/dm_sizes.py), DATA_DIR/Images/
Writes DATA_DIR/prepared/index.json

What the raw data gets wrong, and what we do about it:

- 4,929 files are listed twice with identical annotations.  Deduplicate by
  file name and by (category, quad).
- The shipped train/val/test lists overlap (1,119 files in both train and
  val).  Discard them; split by a hash of the file name.  This does not
  prevent leakage through reused backgrounds, which we cannot see (the
  synthetic images share DDI-100 backgrounds); the real eval is the user's
  own photos, so a leaky val set costs us tuning accuracy, not honesty.
- The 720 real01 images have no annotations at all.  They may hold
  unlabeled codes, so they are kept out of the index.
- DataMatrix is labelled as one class, but we want single-region symbols
  (10x10 to 26x26) as positives and multi-region (32x32 and up) as
  distractors.  dm_sizes.json holds a per-code "cross depth" (strength of
  the alignment-pattern cross): below SINGLE_MAX it is single-region, above
  MULTI_MIN it is multi-region, between them we do not know, so the code is
  "ignore" (masked in the loss).

Object classes written to the index:
    dm      single-region DataMatrix (positive); "n" = module count or null
    multi   multi-region DataMatrix (distractor)
    qr      QR code (distractor)
    other   any other barcode (distractor)
    ignore  DataMatrix we cannot classify (masked)
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

SINGLE_MAX = 0.30
MULTI_MIN = 0.50
SPLITS = (("val", 4), ("test", 4))       # percent; the rest is train


def split_of(name: str) -> str:
    h = int(hashlib.sha1(name.encode()).hexdigest(), 16) % 100
    lo = 0
    for s, pct in SPLITS:
        if h < lo + pct:
            return s
        lo += pct
    return "train"


def qkey(quad):
    return tuple(round(x, 1) for x in quad)


def main(data: Path):
    d = json.load(open(data / "ann" / "coco_annotations.json"))
    sizes = {(r["file"], qkey(r["quad"])): r
             for r in json.load(open(data / "dm_sizes.json"))}
    cats = {c["id"]: c["name"] for c in d["categories"]}
    info = {i["id"]: i for i in d["images"]}
    on_disk = {p.name for p in (data / "Images").iterdir()}

    by_file = defaultdict(dict)                   # file -> {(cat, quad key): obj}
    dims = {}
    for a in d["annotations"]:
        im = info[a["image_id"]]
        f = im["file_name"]
        if f.startswith("real") or f not in on_disk:
            continue
        dims[f] = (im["width"], im["height"])
        cat, quad = cats[a["category_id"]], a["segmentation"][0]
        key = (cat, qkey(quad))
        if key in by_file[f]:
            continue
        if cat == "DataMatrix":
            r = sizes[(f, qkey(quad))]
            depth = r["depth"]
            if depth < SINGLE_MAX:
                cls, n = "dm", r["n"]
            elif depth >= MULTI_MIN:
                cls, n = "multi", None
            else:
                cls, n = "ignore", None
        else:
            cls, n = ("qr" if cat == "QRCode" else "other"), None
        by_file[f][key] = {"cls": cls, "cat": cat, "quad": quad, "n": n}

    images = []
    for f in sorted(on_disk):
        if f.startswith("real") or f not in dims:
            continue                               # unannotated: exclude
        objs = list(by_file[f].values())
        images.append({"file": f, "w": dims[f][0], "h": dims[f][1],
                       "split": split_of(f), "objs": objs})

    out = data / "prepared"
    out.mkdir(exist_ok=True)
    json.dump({"images": images}, open(out / "index.json", "w"))
    report(images)


def report(images):
    print(f"{len(images)} images")
    for sp in ("train", "val", "test"):
        ims = [i for i in images if i["split"] == sp]
        c = Counter(o["cls"] for i in ims for o in i["objs"])
        has_dm = sum(any(o["cls"] == "dm" for o in i["objs"]) for i in ims)
        print(f"  {sp:5s}: {len(ims):6d} images, {has_dm:5d} with a positive; objects {dict(c)}")
    sz = Counter(o["n"] for i in images for o in i["objs"] if o["cls"] == "dm")
    print("single-region sizes (None = unresolved):")
    for n, k in sorted(sz.items(), key=lambda t: (t[0] is None, t[0])):
        print(f"  {str(n):>5}: {k}")
    multi_imgs = sum(any(o["cls"] == "multi" for o in i["objs"]) for i in images)
    print(f"images with a multi-region distractor: {multi_imgs}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
