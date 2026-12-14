"""Propose eval crops for the user's photos and draw them.

Crop centres are given in coordinates of a 1200-px-wide view of each photo
(what a person sees in a preview) and scaled to native pixels.  Writes
eval/crops.json ([x, y, w, h] in native pixels) and annotated previews.

usage: make_crops.py EVAL_DIR
"""
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

VIEW_W = 1200
VARIANTS = 2      # jittered copies per positive crop
JITTER = 0.30     # max centre offset, as a fraction of the crop side
SCALE = (0.8, 1.4)

# photo -> [(name, kind, cx, cy, side)] in view coordinates
CROPS = {
    "IMG_20261205_130435950_HDR.jpg": [
        ("A", "pos", 262, 270, 130), ("B", "pos", 428, 271, 130),
        ("C", "pos", 597, 271, 130), ("D", "pos", 735, 275, 130),
        ("E", "pos", 247, 326, 130), ("F", "pos", 422, 327, 130),
        ("G", "pos", 607, 390, 130), ("H", "pos", 172, 485, 130),
        ("I", "pos", 398, 480, 130), ("J", "pos", 168, 593, 130),
        ("lid1", "neg", 330, 110, 220), ("lid2", "neg", 640, 110, 220),
        ("lid3", "neg", 930, 120, 220),
    ],
    "IMG_20261205_132329977.jpg": [
        ("A", "pos", 295, 302, 130), ("B", "pos", 455, 308, 130),
        ("C", "pos", 762, 316, 130), ("D", "pos", 905, 322, 130),
        ("E", "pos", 268, 353, 130), ("F", "pos", 440, 356, 130),
        ("G", "pos", 598, 351, 130), ("H", "pos", 768, 428, 130),
        ("I", "pos", 812, 503, 130), ("J", "pos", 1075, 614, 130),
        ("K", "pos", 155, 490, 130), ("L", "pos", 130, 588, 130),
        ("M", "pos", 275, 588, 130),
        ("lid1", "neg", 360, 150, 220), ("lid2", "neg", 640, 150, 220),
        ("lid3", "neg", 900, 150, 220),
    ],
    "IMG_20261207_093704932.jpg": [
        ("mid", "pos", 305, 520, 420), ("right", "pos", 650, 500, 420),
        ("linear", "neg", 150, 150, 300),
    ],
}

def variants(name, cname, cx, cy, side):
    """Deterministic jittered copies of a crop, so a code is not always dead
    centre.  Seeded by name, so regenerating gives the same crops."""
    rng = random.Random(f"{name}/{cname}")
    for i in range(1, VARIANTS + 1):
        f = rng.uniform(*SCALE)
        yield (f"{cname}.j{i}", cx + rng.uniform(-JITTER, JITTER) * side,
               cy + rng.uniform(-JITTER, JITTER) * side, side * f)


def sheet(ev, im, crops, stem, cell=160, cols=8):
    """Contact sheet of the crops as the model will see them (square-resized)."""
    rows = (len(crops) + cols - 1) // cols
    img = Image.new("RGB", (cols * cell, rows * cell), "white")
    d = ImageDraw.Draw(img)
    for i, c in enumerate(crops):
        x, y, w, h = c["box"]
        t = im.crop((x, y, x + w, y + h)).resize((cell, cell))
        img.paste(t, ((i % cols) * cell, (i // cols) * cell))
        d.text(((i % cols) * cell + 3, (i // cols) * cell + 2), c["name"],
               fill="#ff00ff" if c["kind"] == "pos" else "#ff0000")
    img.save(ev / f"sheet-{stem}.png")


def main(eval_dir):
    ev = Path(eval_dir)
    out = {}
    font = ImageFont.load_default(size=18)
    for name, crops in CROPS.items():
        im = Image.open(ev / "photos" / name)
        s = im.width / VIEW_W
        view = im.resize((VIEW_W, round(im.height / s)))
        d = ImageDraw.Draw(view)
        out[name] = []
        for cname, kind, cx, cy, side in crops:
            x0, y0 = cx - side / 2, cy - side / 2
            color = "#00c040" if kind == "pos" else "#e02020"
            d.rectangle([x0, y0, x0 + side, y0 + side], outline=color, width=3)
            d.text((x0 + 4, y0 + 2), cname, fill=color, font=font)
            nx, ny = max(0, round(x0 * s)), max(0, round(y0 * s))
            nw = min(round(side * s), im.width - nx)
            nh = min(round(side * s), im.height - ny)
            out[name].append({"name": cname, "kind": kind, "box": [nx, ny, nw, nh]})
            if kind != "pos":
                continue
            for vname, vx, vy, vside in variants(name, cname, cx, cy, side):
                vx0, vy0 = vx - vside / 2, vy - vside / 2
                d.rectangle([vx0, vy0, vx0 + vside, vy0 + vside],
                            outline="#20a0ff", width=1)
                bx, by = max(0, round(vx0 * s)), max(0, round(vy0 * s))
                out[name].append({"name": vname, "kind": "pos", "box": [
                    bx, by, min(round(vside * s), im.width - bx),
                    min(round(vside * s), im.height - by)]})
        view.save(ev / f"crops-{Path(name).stem}.png")
        sheet(ev, im, out[name], Path(name).stem)
    (ev / "crops.json").write_text(json.dumps(out, indent=1))

main(sys.argv[1])
