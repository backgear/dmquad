"""Which pass of dmquad puts the corner error there, and do blur or one colour channel reduce it?

python scripts/stage_errors.py [--n 2000] [--models dm all] [--no-synth] [--no-photos]

Errors are mean corner distance in modules.  Variants change only what the patch passes see; the
dense net always gets gray.  "rot4" averages four turns of the patch: it is the control for
"r,g,b mean", since averaging several answers helps by itself.  "from truth" starts the patch net
at the labelled quad, so what error is left there is the patch net's own.
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(Path.home() / "dmrs/src")]
import dmquad
from dmnn import data as D
from dmquad.locator import _canonical, _side

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--models", nargs="+", default=["dm", "all"])
ap.add_argument("--no-synth", action="store_true")
ap.add_argument("--no-photos", action="store_true")
ap.add_argument("--plain", action="store_true", help="the shipped pipeline only, no variants")
a = ap.parse_args()
V1, EVAL = "/mnt/backup/Models/dmnn/synth/v1", Path("/mnt/backup/Models/dmnn/eval")


class Blurred:
    """A patch net that sees its patch blurred."""
    def __init__(self, net, sigma):
        self.net, self.sigma = net, sigma

    def run(self, x):
        return self.net.run(cv2.GaussianBlur(x[0, 0], (0, 0), self.sigma)[None, None])


def turned(net, size):
    """A patch net that sees its patch turned k quarter turns, with the answer turned back."""
    class T:
        def __init__(self, k):
            self.k = k

        def run(self, x):
            o = net.run(np.ascontiguousarray(np.rot90(x, self.k, (2, 3))))[0][0].astype(float)
            t = math.atan2(o[1], o[0]) / 4
            c, s = math.cos(t), math.sin(t)
            sq = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
            pts = (sq + o[3:11].reshape(4, 2)) @ np.array([[c, s], [-s, c]])
            back = o[11:13].copy()
            for _ in range(self.k):                     # undo np.rot90: (x, y) -> (-y, x)
                pts = np.stack([-pts[:, 1], pts[:, 0]], 1)
                back = np.array([-back[1], back[0]])
            # re-encode with zero angle; the residuals carry the whole quad
            o2 = o.copy()
            o2[0], o2[1] = 1.0, 0.0
            o2[3:11] = (pts - sq).ravel()
            o2[11:13] = back
            return [o2[None]]
    return [T(k) for k in range(4)]


def stages(loc, img, q, wrap=lambda net: net):
    """[quad after each patch pass]."""
    out = []
    for _name, net, geom, upright in loc.stages:
        q, _ = loc._place(img, q, wrap(net), geom["size"], geom["side"], upright)
        out.append(q)
    return out


def align(q, ref):
    return min((np.roll(q, k, 0) for k in range(4)), key=lambda p: np.linalg.norm(p - ref, axis=1).sum())


def mean_quad(qs):
    return np.mean([align(q, qs[0]) for q in qs], 0)


def variants(loc, bgr, gray, start):
    """name -> final quad."""
    base = stages(loc, gray, start)
    v = {"dense": start, "patch": base[0], "gray": base[-1]}
    if a.plain:
        return v
    v["patch twice"] = stages(loc, gray, base[0])[-1]
    v["b, twice"] = stages(loc, np.ascontiguousarray(bgr[..., 0]), stages(loc, np.ascontiguousarray(bgr[..., 0]), start)[0])[-1]
    for s in (0.7, 1.5):
        v[f"blur {s}"] = stages(loc, gray, start, lambda n: Blurred(n, s))[-1]
    for i, c in ((2, "r"), (1, "g"), (0, "b")):
        v[c] = stages(loc, np.ascontiguousarray(bgr[..., i]), start)[-1]
    v["r,g,b mean"] = mean_quad([v["r"], v["g"], v["b"]])
    qs = []
    for k in range(4):
        q = start
        for _name, net, geom, upright in loc.stages:
            q, _ = loc._place(gray, q, turned(net, geom["size"])[k], geom["size"], geom["side"], upright)
        qs.append(q)
    v["rot4 mean"] = mean_quad(qs)
    return v


def err(q, gt, n):
    return min(np.linalg.norm(np.roll(q, k, 0) - gt, axis=1).mean() for k in range(4)) / _side(gt) * n


def row(e):
    e = np.asarray(e)
    return f"{np.median(e):6.2f} {np.percentile(e, 90):6.2f} {100 * np.mean(e > 1):5.1f}%"


NAMES = ["dense", "patch", "gray", "patch twice", "b, twice", "blur 0.7", "blur 1.5", "r", "g", "b", "r,g,b mean", "rot4 mean"]
if a.plain:
    NAMES = NAMES[:3]


def synth(model):
    loc = dmquad.Locator(model, scales=(1.0,), workers=1)
    recs = [r for r in D.load_records(V1) if r["id"] >= 900000]
    recs = recs[::max(1, len(recs) // a.n)][:a.n]
    ds = D.SynthDataset(recs, train=False)
    rows = []
    for r in recs:
        rgb, labels = ds._frame(r, None, int(r["id"]))
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        found = loc._detect(gray)
        for l in labels:
            if l["cls"] not in ("dm", "multi", "qr") or l["visible"] < D.VIS_MIN:
                continue
            gt = _canonical(np.asarray(l["quad"], float))
            near = [q for _, q in found if np.linalg.norm(q.mean(0) - gt.mean(0)) < 0.3 * _side(gt)]
            if not near:
                continue
            v = variants(loc, bgr, gray, near[0])
            n = l["n"] or 25                            # QR labels carry no module count
            e = {k: err(q, gt, n) for k, q in v.items()}
            truth = stages(loc, gray, gt)
            e["truth"] = err(truth[-1], gt, n)
            e["start off"] = err(near[0], gt, n) / n
            kind = l["cls"] if l["cls"] != "dm" else "dm 10" if n == 10 else "dm 12-18" if n <= 18 else "dm 20-26"
            rows.append((kind, l["covered"] > 0.2, l["outside"] > 0.02, e, l["covered"] <= 0.02 and l["outside"] == 0))
    groups = [("dm + multi", [x for x in rows if x[0] != "qr"])] + [(k, [x for x in rows if x[0] == k]) for k in ("dm 10", "dm 12-18", "dm 20-26", "multi", "qr")]
    groups = [("qr as 25" if g == "qr" else g, x) for g, x in groups]
    groups += [("covered > 20%", [x for x in rows if x[1]]), ("cut by edge", [x for x in rows if x[2]])]
    groups += [("whole " + k, [x for x in rows if x[4] and x[0] == k]) for k in ("dm 10", "dm 12-18", "dm 20-26", "multi")]
    print(f"\n== {model}: {len(rows)} codes found on {len(recs)} held-out frames.  modules: median, p90, share over 1")
    print(f"{'':12s}" + "".join(f"| {g + ' (' + str(len(x)) + ')':21s}" for g, x in groups))
    for name in NAMES + ["truth"]:
        print(f"{name:12s}" + "".join("| " + row([r[3][name] for r in x]) + " " for _, x in groups))
    bad = [r for r in rows if r[3]["gray"] > 1 and r[0] != "qr"]
    print(f"of {len(bad)} codes over 1 module at the end:")
    c = collections.Counter()
    for r in bad:
        e = r[3]
        c["patch net misses even from the true quad" if e["truth"] > 1 else "fine from the true quad: the dense start was too poor"] += 1
        c["  were under 1 after the first patch pass (cascade made them worse)"] += e["patch"] <= 1
    for k, v in c.items():
        print(f"  {v:5d}  {k}")
    print(f"  dense start error, share of side, median: bad {np.median([r[3]['start off'] for r in bad]):.3f}, "
          f"rest {np.median([r[3]['start off'] for r in rows if r[3]['gray'] <= 1 and r[0] != 'qr']):.3f}")


def photos(model):
    import dmrs
    maps = dict(white_span=9, chroma_max=28.0)

    def read(img, q, n):
        crop = np.ascontiguousarray(dmquad.rectify(img, q, size=9 * n, margin=3 / n)[0])
        pl = dmrs.locate(crop, n, (crop.shape[1] / 2, crop.shape[0] / 2), 9.0, strategy="affine" if n == 18 else "grid",
                         **(dict(maps=maps) if n == 18 else {}))
        res = pl.decode(max_order=3, margin=10.0, limit=1000, **({"evidence": "steps"} if n == 18 else {}))
        return res.text if res.unique else None

    loc = dmquad.Locator(model)
    errs, reads, detail = collections.defaultdict(list), collections.defaultdict(dict), []
    for photo, labels in json.load(open(EVAL / "labels.json")).items():
        bgr = cv2.imread(str(EVAL / "photos" / photo))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        found = loc._detect(gray)
        for l in labels:
            if l["kind"] != "dm" or l.get("covered", 0) > 50:
                continue
            gt, n = _canonical(np.asarray(l["corners"], float)), l["n"]
            near = [q for _, q in found if np.linalg.norm(q.mean(0) - gt.mean(0)) < 0.3 * _side(gt)]
            v = variants(loc, bgr, gray, near[0])
            v["truth"] = stages(loc, gray, gt)[-1]
            for k, q in v.items():
                errs[k].append(err(q, gt, n))
                reads[k][photo, l["id"]] = read(bgr, q, n)
            detail.append((f"{photo[13:19]} {l['id']}", n, int(_side(gt)), l.get("covered", 0), {k: err(q, gt, n) for k, q in v.items()}))
    print(f"\n== {model}: {len(detail)} photo codes.  modules: median, p90, worst; dmrs unique reads (texts unlike gray's)")
    for k in NAMES + ["truth"]:
        e = errs[k]
        wrong = sum(bool(t) and bool(reads["gray"][c]) and t != reads["gray"][c] for c, t in reads[k].items())
        print(f"{k:12s} {np.median(e):6.2f} {np.percentile(e, 90):6.2f} {max(e):6.2f}   reads {sum(map(bool, reads[k].values())):2d} ({wrong})")
    print("codes over 0.5 modules at the end, and every large one:")
    for name, n, side, cov, e in detail:
        if e["gray"] > 0.5 or n > 10:
            print(f"  {name:10s} n={n} side {side:4d}px covered {cov:2d}%  dense {e['dense']:5.2f}  patch {e['patch']:5.2f}  "
                  f"cascade {e['gray']:5.2f}  from truth {e['truth']:5.2f}")


for m in a.models:
    if not a.no_photos:
        photos(m)
    if not a.no_synth:
        synth(m)
