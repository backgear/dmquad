"""The pipeline: a dense net finds codes, a patch net places their corners.

The dense net looks at the photo at several scales, in overlapping tiles, and gives rough quads
(corner error about 1.5 modules on a 10x10).  Each quad is then cut out, scaled so the code is
about 64 px wide, and given to the patch net, which places the corners (about 0.4 modules).  A third
pass, the cascade, cuts the patch turned upright and places them again (about 0.25).

Invariants the two halves share with training (dmnn/data.py, dmnn/patch.py):
  * pixels are gray, float, in [0, 1]; corners are in cyclic order, clockwise on screen;
  * dense tile sides are multiples of 32, and outputs are on a grid 4 px apart;
  * a code of side <= overlap, at a scale where the dense net sees it, lies whole in some tile.

Which corner carries the L is not known here.  dmrs, zxing and friends work that out.
"""
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).parent / "models"
MERGE_FRAC = 0.35                       # detections closer than this (in sides) are one code
MAX_PEAKS = 50                          # per tile
_SQUARE = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])


@dataclass
class Code:
    """One found code.  corners: 4x2 image pixels (x, y), clockwise on screen, starting with the
    corner nearest the image's top left.  score: how sure the dense net is (0-1).  patch_score: the
    patch net's opinion of the same spot (0-1), or None without refinement."""
    corners: np.ndarray
    score: float
    patch_score: float | None = None

    @property
    def centre(self):
        return self.corners.mean(0)

    @property
    def side(self):
        return _side(self.corners)


def _side(q):
    return float(np.linalg.norm(np.roll(q, -1, 0) - q, axis=1).mean())


def _canonical(q):
    """Clockwise on screen (y down), first corner nearest the top left."""
    d = q - q.mean(0)
    q = q[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def rectify(image, corners, size=None, margin=0.3):
    """Warp a quad to an upright square.  Returns (crop, H), H mapping image pixels to crop pixels.

    size: side of the code in the crop, px (default: its side in the image).  margin: quiet zone
    kept around it, as a fraction of the side (0.3 is three modules of a 10x10).  This undoes tilt
    and perspective.  It does not undo lens curvature or a bent label, and the crop is still turned
    by some multiple of 90 degrees."""
    q = _canonical(np.asarray(corners, float))
    size = int(round(size or _side(q)))
    m = int(round(margin * size))
    dst = np.float32([[m, m], [m + size, m], [m + size, m + size], [m, m + size]])
    H = cv2.getPerspectiveTransform(np.float32(q), dst)
    shrink = _side(q) / size
    if shrink > 2:                                  # low-pass first, or modules alias
        image = cv2.GaussianBlur(image, (0, 0), shrink / 2.5)
    out = size + 2 * m
    return cv2.warpPerspective(image, H, (out, out), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), H


class _Net:
    """One ONNX file.  run(x) -> list of outputs, in the order asked for.  Safe to call from threads."""

    def __init__(self, path, input_name, outputs, backend, threads):
        self.input, self.outputs, self.path = input_name, outputs, str(path)
        if backend == "onnxruntime":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
            self.session = ort.InferenceSession(self.path, opts, providers=["CPUExecutionProvider"])
        else:
            self.session = None
            self.local = threading.local()          # a cv2.dnn net must not be shared between threads

    def run(self, x):
        if self.session is not None:
            return self.session.run(self.outputs, {self.input: x})
        net = getattr(self.local, "net", None)
        if net is None:
            net = self.local.net = cv2.dnn.readNetFromONNX(self.path)
        net.setInput(x, self.input)
        return net.forward(self.outputs)


class Locator:
    """Loads the nets once; call it with a photo.

    model      a bundled set: "dm" (single-region Data Matrix, 10x10 to 26x26) or "all"; or a directory holding
               model.json and dense.onnx, patch.onnx and optionally fine.onnx
    threshold  dense score needed to report a code; lower finds more and invents more
    scales     the photo is searched at each; 0.25 and 0.125 are for codes hundreds of px wide
    tile       dense net window, px (a multiple of 32); images up to twice this run whole
    overlap    of neighbouring tiles; keep it above the widest code expected at any one scale
    refine     run the patch net on each find; cascade: also the upright third pass
    workers    tiles (and codes) processed at once, each on one thread.  onnxruntime only:
               OpenCV threads its own layers and its thread count is global to your program
    backend    "onnxruntime", "opencv", or None to use onnxruntime if it is installed
    """

    def __init__(self, model="dm", *, threshold=0.3, scales=(1.0, 0.5, 0.25, 0.125), tile=320, overlap=64,
                 refine=True, cascade=True, workers=None, backend=None):
        # a bare name means the bundled set, whatever the current directory holds
        bundled = os.sep not in str(model) and (MODELS / str(model) / "model.json").exists()
        path = MODELS / str(model) if bundled else Path(model)
        self.meta = json.loads((path / "model.json").read_text())
        if backend is None:
            try:
                import onnxruntime  # noqa: F401
                backend = "onnxruntime"
            except ImportError:
                backend = "opencv"
        if backend not in ("onnxruntime", "opencv"):
            raise ValueError(f"unknown backend {backend!r}")
        if tile % 32 or not 0 <= overlap < tile:
            raise ValueError("tile must be a multiple of 32, and 0 <= overlap < tile")
        self.backend, self.threshold, self.scales = backend, threshold, tuple(scales)
        self.tile, self.overlap = tile, overlap
        self.workers = workers or (min(4, os.cpu_count() or 1) if backend == "onnxruntime" else 1)
        self.dense = _Net(path / "dense.onnx", "image", ["heat", "reg"], backend, 1)
        self.stages = []                            # (name, net, geometry, cut upright?)
        for name, upright in (("patch", False), ("fine", True)):
            wanted = refine and (name == "patch" or cascade)
            if wanted and (path / f"{name}.onnx").exists():
                self.stages.append((name, _Net(path / f"{name}.onnx", "patch", ["out"], backend, 1), self.meta[name], upright))
        self.pool = ThreadPoolExecutor(self.workers) if self.workers > 1 else None

    def _map(self, fn, items):
        return list(self.pool.map(fn, items)) if self.pool and len(items) > 1 else [fn(i) for i in items]

    def __call__(self, image):
        """image: gray HxW or BGR HxWx3, uint8 (as cv2.imread gives).  -> list of Code, best first."""
        if image is None or image.dtype != np.uint8 or image.ndim not in (2, 3):
            raise ValueError("expected a uint8 image, gray HxW or BGR HxWx3")
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
        found = self._detect(gray)
        return self._map(lambda d: self._refine(gray, d), found)

    # ---------------------------------------------------------------- stage 1

    def _windows(self, gray):
        """(window, x, y, scale) for every place the dense net is to look."""
        for s in self.scales:
            if s != 1 and min(gray.shape) * s < 64:
                continue
            im = gray if s == 1 else cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            h, w = im.shape
            if max(h, w) <= 2 * self.tile:          # small: one pass, padded to the grid
                pad = cv2.copyMakeBorder(im, 0, -h % 32, 0, -w % 32, cv2.BORDER_REPLICATE)
                yield pad, 0, 0, s
                continue
            t, step = self.tile, self.tile - self.overlap
            im = cv2.copyMakeBorder(im, 0, max(t - h, 0), 0, max(t - w, 0), cv2.BORDER_REPLICATE)
            starts = lambda n: list(range(0, max(n - t, 0), step)) + [max(n - t, 0)]     # last one flush
            for y in starts(h):
                for x in starts(w):
                    yield im[y:y + t, x:x + t], x, y, s

    def _peaks(self, window):
        """One dense pass -> [(score, corners in image px)]."""
        im, x0, y0, s = window
        heat, reg = self.dense.run((im.astype(np.float32) / 255.0)[None, None])
        h = 1.0 / (1.0 + np.exp(-heat[0, 0]))
        ys, xs = np.nonzero((h == cv2.dilate(h, np.ones((3, 3), np.uint8))) & (h > self.threshold))
        best = np.argsort(-h[ys, xs])[:MAX_PEAKS]
        ys, xs = ys[best], xs[best]
        r = reg[0][:, ys, xs].T
        centres = (np.stack([xs, ys], 1) + r[:, 8:10]) * self.meta["stride"]
        corners = centres[:, None, :] + r[:, :8].reshape(-1, 4, 2) * self.meta["corner_scale"]
        return [(float(sc), (q + [x0, y0]) / s) for sc, q in zip(h[ys, xs], corners)]

    def _detect(self, gray):
        found = [d for ds in self._map(self._peaks, list(self._windows(gray))) for d in ds]
        kept = []
        for score, q in sorted(found, key=lambda d: -d[0]):
            if all(np.linalg.norm(q.mean(0) - k.mean(0)) >= MERGE_FRAC * min(_side(q), _side(k)) for _, k in kept):
                kept.append((score, q))
        return kept

    # ---------------------------------------------------------------- stage 2

    def _refine(self, gray, found):
        score, q = found
        patch_score = None
        for _name, net, geom, upright in self.stages:
            q, patch_score = self._place(gray, q, net, geom["size"], geom["side"], upright)
        return Code(_canonical(q), score, patch_score)

    @staticmethod
    def _place(gray, q, net, size, side_px, upright):
        """One patch pass: cut around q, ask the net, map the answer back."""
        c, side = q.mean(0), max(_side(q), 1.0)
        phi = 0.0
        if upright:                                 # turn the code's edges level (mod 90 degrees)
            e = (q[1] - q[0]) + (q[2] - q[3])
            phi = -math.atan2(math.sin(4 * math.atan2(e[1], e[0])), math.cos(4 * math.atan2(e[1], e[0]))) / 4
        k = side_px / side
        cs, sn = k * math.cos(phi), k * math.sin(phi)
        R = np.array([[cs, -sn], [sn, cs]])
        M = np.hstack([R, (np.array([size / 2, size / 2]) - R @ c)[:, None]])
        if k < 0.5:                                 # a big code: average down first, then warp
            reach = size / k * 0.75
            x0, y0 = np.maximum(np.floor(c - reach), 0).astype(int)
            x1, y1 = np.minimum(np.ceil(c + reach), [gray.shape[1], gray.shape[0]]).astype(int)
            if x1 - x0 > 1 and y1 - y0 > 1:
                f = 2 * k
                small = cv2.resize(gray[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                A = np.hstack([R / f, (R @ [x0, y0] + M[:, 2])[:, None]])
                patch = cv2.warpAffine(small, A, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else:
                patch = cv2.warpAffine(gray, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            patch = cv2.warpAffine(gray, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        o = net.run((patch.astype(np.float32) / 255.0)[None, None])[0][0].astype(float)
        t = math.atan2(o[1], o[0]) / 4
        turn = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        pts = (_SQUARE + o[3:11].reshape(4, 2)) @ turn.T
        in_patch = size / 2 + o[11:13] * side_px + side_px * math.exp(o[2]) * pts
        back = (in_patch - M[:, 2]) @ np.linalg.inv(R).T
        return back, 1.0 / (1.0 + math.exp(-o[13]))
