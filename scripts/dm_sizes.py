"""Estimate module counts for every unique DataMatrix in the public set.

usage: dm_sizes.py DATA_DIR OUT_JSON
Writes one record per unique (file, quad): file, quad, side_px, n (or null),
margin.  Also writes OUT_JSON's sibling montage.png of 32 rectified codes.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import dmsize  # noqa: E402

DATA = Path(sys.argv[1])


def work(rec):
    img = cv2.imread(str(DATA / "Images" / rec["file"]), cv2.IMREAD_GRAYSCALE)
    quad = np.float32(rec["quad"]).reshape(4, 2)
    multi, depth = dmsize.has_cross(img, quad)
    if multi:                       # 32x32 and up: size class only
        return {**rec, "multi": True, "n": None, "margin": None, "depth": round(depth, 2)}
    n, margin = dmsize.estimate(img, quad, sizes=dmsize.SINGLE_REGION)
    return {**rec, "multi": False, "n": n, "margin": round(margin, 3), "depth": round(depth, 2)}


def main():
    d = json.load(open(DATA / "ann" / "coco_annotations.json"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    imgs = {i["id"]: i["file_name"] for i in d["images"]}
    seen, recs = set(), []
    for a in d["annotations"]:
        if cats[a["category_id"]] != "DataMatrix":
            continue
        key = (imgs[a["image_id"]], tuple(round(x, 1) for x in a["segmentation"][0]))
        if key in seen:
            continue
        seen.add(key)
        q = np.array(a["segmentation"][0]).reshape(4, 2)
        side = float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]))
        recs.append({"file": key[0], "quad": a["segmentation"][0], "side_px": round(side, 1)})
    with Pool(6) as p:
        out = p.map(work, recs, chunksize=64)
    Path(sys.argv[2]).write_text(json.dumps(out))
    # montage of rectified codes, a spread of sizes
    rng = np.random.default_rng(0)
    pick = rng.choice(len(out), 32, replace=False)
    tiles = []
    for i in pick:
        r = out[i]
        img = cv2.imread(str(DATA / "Images" / r["file"]), cv2.IMREAD_GRAYSCALE)
        t = cv2.resize(dmsize.rectify(img, np.float32(r["quad"]).reshape(4, 2)), (160, 160))
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        cv2.putText(t, "32+" if r["multi"] else str(r["n"]), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(t)
    rows = [np.hstack(tiles[k:k + 8]) for k in range(0, 32, 8)]
    cv2.imwrite(str(Path(sys.argv[2]).with_name("montage.png")), np.vstack(rows))


main()
