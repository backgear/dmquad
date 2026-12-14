"""Synthetic Data Matrix frames with exact corner labels.

    python -m dmnn.synth OUT.png [--n 24] [--seed 0] [--bg-index INDEX.json --images DIR]

The public data has no small coarse codes, no hard perspective, no lens
distortion and no tight margins, so most positives come from here (PLAN.md,
Data).  One call to make_frame() returns a 320x320 RGB frame and, for every
code placed, its four corners in the canonical order (top-left, top-right,
bottom-right, bottom-left of the upright symbol, whose solid L is on the left
and bottom), its module count, and how much of it is visible.

How a code reaches the frame.  Drawing and labelling use one chain, so the
labels cannot drift from the pixels:

    module coords --H (pose, pinhole)--> ideal pixels --D (radial lens)--> frame

1. A "plane" image holds the code (drawn at P px per module), a sticker of
   label stock around it, and neighbours (bars, text, another code) placed at
   a chosen gap from each side of the code.  The gap is the quiet zone; it can
   be zero or negative (the neighbour overlaps the code's outer modules).
2. The plane is warped into the frame with a 3D pose (tilt up to ~60 degrees,
   any in-plane rotation) and a radial lens model.  The frame is rendered at
   2x and averaged down, so edges anti-alias like a sensor's.
3. Occluders, shadows, glare, colour cast, blur, noise and JPEG come after,
   because in a camera they happen after the geometry.

visible = (1 - fraction outside the frame) * (1 - fraction covered), where
covered counts an occluder pixel by how much it hides modules (a faint haze
counts for nothing).  Policy for what to do with it is in PLAN.md
(Occlusion policy): at most 50% covered is a positive, more is ignored.
"""
import os
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

cv2.setNumThreads(int(os.environ.get("DMNN_CV_THREADS", "1")))   # per process; N workers x N threads thrashes,
                                                                  # so raise it only when cores outnumber workers

OUT = 320
F = 2 * OUT          # supersampled frame
P = 10               # plane raster pixels per module
E = 9                # plane extent beyond the code, in modules
SINGLE = (10, 12, 14, 16, 18, 20, 22, 24, 26)      # positives
MULTI = (32, 36, 40, 44, 48)                       # distractors
TILT_MAX = 52.0
MIN_EDGE_RATIO = 0.35        # reject quads squashed thinner than this (no detector could learn them)
THIN_BAR_P = 0.08            # labels from a bad print run: the left bar of the L comes out thin and ragged

DM = zxingcpp.BarcodeFormat.DataMatrix
QR = zxingcpp.BarcodeFormat.QRCode


# ---------------------------------------------------------------- encoders

class Encoder:
    """Makes module matrices of a requested size.  The encoder picks the
    smallest symbol that fits the content, so to get size n we look up
    content lengths that produce n (found empirically, once)."""

    def __init__(self):
        self.table = {}                      # n -> [(kind, length)]
        rng = np.random.default_rng(0)
        for kind in ("digits", "upper", "bytes"):
            for length in range(1, 300):
                m = self._encode(DM, self._text(rng, kind, length))
                if m.shape[0] == m.shape[1]:
                    self.table.setdefault(m.shape[0], []).append((kind, length))
        m = self._encode(DM, "HELLO123")
        # the writer's orientation must have the solid L on left and bottom
        self.rot = next(k for k in range(4)
                        if (np.rot90(m, k)[:, 0].all() and np.rot90(m, k)[-1, :].all()))

    @staticmethod
    def _text(rng, kind, length):
        if kind == "digits":
            return "".join(rng.choice(list("0123456789"), length))
        if kind == "upper":
            return "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), length))
        return bytes(rng.integers(0, 256, length, dtype=np.uint8))

    @staticmethod
    def _encode(fmt, text):
        b = zxingcpp.create_barcode(text, fmt)
        return np.array(b.to_image(scale=1, add_quiet_zones=False)) < 128

    def dm(self, rng, n):
        """Random content that encodes to exactly n x n.  Length alone does not
        fix the size (the packing depends on the content), so verify."""
        for _ in range(60):
            kind, length = self.table[n][rng.integers(len(self.table[n]))]
            m = self._encode(DM, self._text(rng, kind, length))
            if m.shape == (n, n):
                return np.rot90(m, self.rot).copy()
        raise RuntimeError(f"could not encode a {n}x{n} symbol")

    def qr(self, rng):
        text = self._text(rng, "upper", int(rng.integers(4, 40)))
        return self._encode(QR, text)


# ------------------------------------------------------------------ colours

def light_colour(rng):
    r = rng.random()
    if r < 0.55:
        return np.full(3, rng.uniform(200, 255)) + rng.uniform(-6, 6, 3)
    if r < 0.70:
        return np.array([250, 240, 205]) + rng.uniform(-10, 10, 3)
    if r < 0.85:
        return np.array([240, 205, 50]) + rng.uniform(-25, 15, 3)       # yellow stock
    return rng.uniform(150, 255, 3)


def dark_colour(rng):
    if rng.random() < 0.06:
        return np.full(3, rng.uniform(85, 125)) + rng.uniform(-8, 8, 3)  # faint print
    return rng.uniform(5, 70, 3) * np.array([1, 1, rng.uniform(1, 1.6)])


def neighbour_colour(rng, dark, light):
    r = rng.random()
    if r < 0.30:
        return dark.copy()                  # as dark as the code: hides the edge
    if r < 0.45:
        return rng.uniform(0, 40, 3)
    if r < 0.60:
        return np.full(3, rng.uniform(90, 170))
    if r < 0.75:
        return light.copy()                 # blends with the quiet zone
    return rng.uniform(0, 255, 3)


# ------------------------------------------------------------------- plane

def sample_margin(rng):
    r = rng.random()
    if r < 0.30:
        return 0.0
    if r < 0.40:
        return -rng.uniform(0.3, 1.5)       # neighbour overlaps the code
    if r < 0.65:
        return rng.uniform(0.3, 1.0)
    return rng.uniform(1.0, 3.5)            # a proper quiet zone


def thin_left_bar(rng, ink):
    """Replace module column 0 of an ink raster (P px per module), in place, by a thin ragged line.
    The bottom bar, including the shared corner module, stays solid.  The corners of the symbol, and so
    the labels, do not move."""
    h = ink.shape[0] - P
    width = rng.uniform(0.15, 0.5) * P
    start = (P - width) * rng.beta(1.0, 3.0)                  # usually near the outer edge
    wobble = cv2.GaussianBlur(rng.normal(0, 1, (h, 2)).astype(np.float32), (1, 0), sigmaX=0.1, sigmaY=2.0) * 2.5
    x0 = np.clip(start + wobble[:, 0] * 0.035 * P, 0, P - 1)[:, None]
    x1 = x0 + np.clip(width * (1 + 0.35 * wobble[:, 1]), 0.5, P)[:, None]
    col = np.arange(P)[None, :]
    line = np.clip(np.minimum(col + 1, x1) - np.maximum(col, x0), 0, 1).astype(np.float32) * rng.uniform(0.45, 0.95)
    for _ in range(int(rng.poisson(3.0))):                    # places where the ink did not take
        a = int(rng.integers(h))
        line[a:a + int(rng.integers(2, P))] *= rng.uniform(0.0, 0.6)
    keep = np.clip((col - 0.7 * P) / (0.3 * P), 0, 1)         # soft edge towards column 1
    ink[:h, :P] = np.maximum(cv2.GaussianBlur(line, (0, 0), 0.6), ink[:h, :P] * keep)


class Plane:
    """The flat label: raster, alpha, and the codes on it (module coords,
    main code occupying [0, n]^2)."""

    def __init__(self, enc, rng, n, kind="dm"):
        self.kind = kind
        self.M = enc.qr(rng) if kind == "qr" else enc.dm(rng, n)
        n = self.n = self.M.shape[0]          # a QR sets its own size
        W = int((n + 2 * E) * P)
        self.col = np.zeros((W, W, 3), np.float32)
        self.a = np.zeros((W, W), np.float32)
        self.codes = []
        self.light, self.dark = light_colour(rng), dark_colour(rng)
        self.margins = [sample_margin(rng) for _ in range(4)]    # L, T, R, B
        # A print defect hits every code on the label.  Its random stream is derived from the state of
        # rng without drawing from it, so a frame without the defect is pixel-identical to one made before.
        d = np.random.default_rng([rng.bit_generator.state["state"]["state"] % (1 << 63), 0x7B42])
        self.thin = d if d.random() < THIN_BAR_P else None
        self._build(enc, rng)

    def px(self, x):                         # module coord -> raster coord
        return int(round((x + E) * P))

    def rect(self, x0, y0, x1, y1, colour, alpha=1.0):
        X0, X1 = sorted((self.px(x0), self.px(x1)))
        Y0, Y1 = sorted((self.px(y0), self.px(y1)))
        X0, Y0 = max(X0, 0), max(Y0, 0)
        X1, Y1 = min(X1, self.a.shape[1]), min(Y1, self.a.shape[0])
        if X1 > X0 and Y1 > Y0:
            self.col[Y0:Y1, X0:X1] = colour
            self.a[Y0:Y1, X0:X1] = alpha

    def draw_code(self, rng, M, ox, oy, light, dark, spread):
        n = M.shape[0]
        big = cv2.resize(M.astype(np.float32), (n * P, n * P), interpolation=cv2.INTER_NEAREST)
        sigma = P * rng.uniform(0.10, 0.28)
        big = cv2.GaussianBlur(big, (0, 0), sigma)
        ink = 1 / (1 + np.exp(-(big - 0.5 + spread) * 9))            # spread > 0: bolder ink
        if self.thin is not None and not (self.kind == "qr" and M is self.M):
            thin_left_bar(self.thin, ink)
        img = light[None, None] + (dark - light)[None, None] * ink[..., None]
        X0, Y0 = self.px(ox), self.px(oy)
        h, w = img.shape[:2]
        x0, y0 = max(X0, 0), max(Y0, 0)
        x1, y1 = min(X0 + w, self.a.shape[1]), min(Y0 + h, self.a.shape[0])
        if x1 > x0 and y1 > y0:
            self.col[y0:y1, x0:x1] = img[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
            self.a[y0:y1, x0:x1] = 1.0

    def _build(self, enc, rng):
        n, light, dark = self.n, self.light, self.dark
        mL, mT, mR, mB = self.margins
        # sticker of label stock: at least the code, sometimes much more
        ext = [max(m, 0) + (0 if rng.random() < 0.35 else rng.uniform(0, 2.5)) for m in self.margins]
        self.rect(-ext[0], -ext[1], n + ext[2], n + ext[3], light)
        self.draw_code(rng, self.M, 0, 0, light, dark, rng.uniform(-0.12, 0.12))
        cls = "qr" if self.kind == "qr" else ("dm" if n < 32 else "multi")
        self.codes.append({"cls": cls, "n": None if cls == "qr" else n, "M": self.M,
                           "quad": [[0, 0], [n, 0], [n, n], [0, n]],
                           "thin_bar": self.thin is not None and cls != "qr"})
        # neighbours, one chance per side; a side with margin <= 0 always has one
        for side, m in enumerate(self.margins):
            if m > 0 and rng.random() > 0.55:
                continue
            self._neighbour(enc, rng, side, m, light, dark)

    def _neighbour(self, enc, rng, side, m, light, dark):
        n = self.n
        t = rng.uniform(1.0, 6.0)
        a, b = rng.uniform(-3, n * 0.5), rng.uniform(n * 0.5, n + 3)
        if rng.random() < 0.4:
            a, b = -3, n + 3                                   # full length
        col = neighbour_colour(rng, dark, light)
        # (side: 0 left, 1 top, 2 right, 3 bottom); lo/hi = outer/inner edge from the code
        lo, hi = (m, m + t) if m >= 0 else (m, m + t)
        if side == 0:   box = (-hi, a, -lo, b)
        elif side == 1: box = (a, -hi, b, -lo)
        elif side == 2: box = (n + lo, a, n + hi, b)
        else:           box = (a, n + lo, b, n + hi)
        r = rng.random()
        if r < 0.15 and m >= 0 and t >= 2:
            self._code_neighbour(enc, rng, side, m, light, dark)
        elif r < 0.45:                                          # text-like blocks
            self._text(rng, box, col, side)
        else:
            self.rect(*box, col)

    def _text(self, rng, box, col, side):
        x0, y0, x1, y1 = box
        horiz = side in (1, 3)
        pos = (x0 if horiz else y0)
        end = (x1 if horiz else x0 + 0) if horiz else y1
        while pos < end:
            w = rng.uniform(0.4, 1.4)
            if rng.random() < 0.8:
                if horiz:
                    self.rect(pos, y0, pos + w * 0.8, y1, col)
                else:
                    self.rect(x0, pos, x1, pos + w * 0.8, col)
            pos += w

    def _code_neighbour(self, enc, rng, side, m, light, dark):
        n = self.n
        n2 = int(rng.choice(SINGLE)) if rng.random() < 0.8 else int(rng.choice(MULTI))
        M2 = enc.dm(rng, n2)
        shift = rng.uniform(-n2 * 0.5, n * 0.5)
        gap = m + 0.0
        if side == 0:   ox, oy = -gap - n2, shift
        elif side == 1: ox, oy = shift, -gap - n2
        elif side == 2: ox, oy = n + gap, shift
        else:           ox, oy = shift, n + gap
        self.rect(ox - 0.5, oy - 0.5, ox + n2 + 0.5, oy + n2 + 0.5, light)
        self.draw_code(rng, M2, ox, oy, light, dark, rng.uniform(-0.1, 0.1))
        self.codes.append({"cls": "dm" if n2 < 32 else "multi", "n": n2, "M": M2,
                           "quad": [[ox, oy], [ox + n2, oy], [ox + n2, oy + n2], [ox, oy + n2]],
                           "thin_bar": self.thin is not None})


# ----------------------------------------------------------------- geometry

class Camera:
    """pose + lens for one plane: module coords -> frame pixels (F scale)."""

    def __init__(self, rng, n, px_per_module, centre, fov):
        f = (F / 2) / np.tan(np.radians(fov) / 2)
        tilt = TILT_MAX * (rng.random() ** 1.5) if rng.random() > 0.3 else rng.uniform(0, 6)
        az = rng.uniform(0, 2 * np.pi)
        rx, ry = np.radians(tilt) * np.cos(az), np.radians(tilt) * np.sin(az)
        r = rng.random()
        if r < 0.40:
            theta = rng.uniform(-10, 10)
        elif r < 0.55:
            theta = rng.integers(1, 4) * 90 + rng.uniform(-10, 10)
        else:
            theta = rng.uniform(0, 360)
        th = np.radians(theta)
        Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        R = Rx @ Ry @ Rz
        Z = f / px_per_module
        t = np.array([(centre[0] - F / 2) / f * Z, (centre[1] - F / 2) / f * Z, Z])
        K = np.array([[f, 0, F / 2], [0, f, F / 2], [0, 0, 1]])
        T = np.array([[1, 0, -n / 2], [0, 1, -n / 2], [0, 0, 1]])
        self.H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ T
        self.Hinv = np.linalg.inv(self.H)
        while True:          # barrel distortion, but the lens map must stay one-to-one
            self.k1, self.k2 = rng.uniform(-0.20, 0.05), rng.uniform(-0.04, 0.04)
            rho = np.linspace(0, 1.5, 60)          # frame corner is rho = 1.41
            if (1 + 3 * self.k1 * rho ** 2 + 5 * self.k2 * rho ** 4 > 0.15).all():
                break
        self.theta, self.tilt = theta % 360, tilt

    RC = 1.5     # the polynomial lens is trusted to here; beyond it, continue linearly

    def _g(self, r):                         # distorted radius for an ideal radius r
        rc = self.RC
        ri = np.minimum(r, rc)
        slope = 1 + 3 * self.k1 * rc ** 2 + 5 * self.k2 * rc ** 4
        return ri * (1 + self.k1 * ri ** 2 + self.k2 * ri ** 4) + slope * np.maximum(r - rc, 0)

    def forward(self, pts):                  # module coords (N,2) -> frame px (N,2)
        p = np.column_stack([pts, np.ones(len(pts))]) @ self.H.T
        u = p[:, :2] / p[:, 2:3]
        d = u - F / 2
        r = np.sqrt((d ** 2).sum(-1)) / (F / 2)
        k = np.where(r > 1e-9, self._g(r) / np.maximum(r, 1e-9), 1.0)
        return F / 2 + d * k[:, None]

    def backward(self, v):                   # frame px (...,2) -> module coords
        # Undo the radial lens per radius (Newton; a fixed-point iteration
        # diverges near the corners under strong distortion), then the pose.
        rc = self.RC
        d = v - F / 2
        rd = np.sqrt((d ** 2).sum(-1)) / (F / 2)
        slope = 1 + 3 * self.k1 * rc ** 2 + 5 * self.k2 * rc ** 4
        gc = self._g(np.float64(rc))
        ru = np.minimum(rd, rc)
        for _ in range(12):
            g = ru * (1 + self.k1 * ru ** 2 + self.k2 * ru ** 4) - rd
            dg = 1 + 3 * self.k1 * ru ** 2 + 5 * self.k2 * ru ** 4
            ru = np.clip(ru - g / dg, 0, rc)
        ru = np.where(rd > gc, rc + (rd - gc) / slope, ru)
        k = np.where(rd > 1e-9, ru / np.maximum(rd, 1e-9), 1.0)
        u = F / 2 + d * k[..., None]
        p = np.concatenate([u, np.ones(u.shape[:-1] + (1,))], -1) @ self.Hinv.T
        return p[..., :2] / p[..., 2:3]


def edge_polygon(cam, quad, k=12):
    """The quad's outline through the full camera model (edges curve under
    lens distortion), sampled for area/coverage."""
    q = np.array(quad, float)
    pts = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        pts += [a + (b - a) * s / k for s in range(k)]
    return cam.forward(np.array(pts))


def warp_plane(plane, cam):
    """Render the plane into an F x F premultiplied RGB + alpha layer."""
    W = plane.a.shape[0]
    c = cam.forward(np.array([[-E, -E], [plane.n + E, -E], [plane.n + E, plane.n + E], [-E, plane.n + E]], float))
    x0, y0 = np.floor(c.min(0)).astype(int) - 2
    x1, y1 = np.ceil(c.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, F), min(y1, F)
    if x1 <= x0 or y1 <= y0:
        return None
    h, w = y1 - y0, x1 - x0
    # The pose and lens maps are smooth, so invert them on a grid every STEP
    # pixels and interpolate the maps; this is ~STEP^2 cheaper than per pixel
    # and the interpolation error is far below a pixel.  (Labels use
    # cam.forward on the corners, which is exact and unaffected.)
    STEP = 4
    cx = np.unique(np.minimum(np.arange(0, w + STEP - 1, STEP), w - 1))
    cy = np.unique(np.minimum(np.arange(0, h + STEP - 1, STEP), h - 1))
    gx, gy = np.meshgrid(x0 + cx + 0.5, y0 + cy + 0.5)
    m = cam.backward(np.stack([gx, gy], -1))
    coarse = np.stack([(m[..., 0] + E) * P - 0.5, (m[..., 1] + E) * P - 0.5], -1).astype(np.float32)
    iu = np.interp(np.arange(w), cx, np.arange(len(cx))).astype(np.float32)
    iv = np.interp(np.arange(h), cy, np.arange(len(cy))).astype(np.float32)
    full = cv2.remap(coarse, *np.meshgrid(iu, iv), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mapx, mapy = np.ascontiguousarray(full[..., 0]), np.ascontiguousarray(full[..., 1])
    pre = np.concatenate([plane.col * plane.a[..., None], plane.a[..., None]], -1)
    out = cv2.remap(pre, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (x0, y0, x1, y1), out


# --------------------------------------------------------------- backgrounds

# Print and hardware that is not a code.  Flat rectangles and noise alone taught the dense net nothing
# about lettering: trained on them it reported 4x the false finds of one trained on page images.
_FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
          cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX)
_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789" + "    -.,:/#()"


def _word(rng, lo, hi):
    return "".join(_CHARS[int(i)] for i in rng.integers(0, len(_CHARS), int(rng.integers(lo, hi))))


def _text(rng, canvas, org, height, ink, lo=1, hi=14):
    font = _FONTS[int(rng.integers(len(_FONTS)))]
    scale = height / cv2.getTextSize("H", font, 1.0, 1)[0][1]
    thick = max(1, int(height * rng.uniform(0.05, 0.22)))
    cv2.putText(canvas, _word(rng, lo, hi), org, font, scale, ink, thick, cv2.LINE_AA)


def _sheet(rng):
    """A printed label or page: paper with text lines, and sometimes rules, bars, a stamp."""
    w, h = (int(v) for v in np.exp(rng.uniform(np.log(80), np.log(700), 2)))
    paper = float(rng.uniform(140, 250))
    ink = float(rng.uniform(0, 100))
    if rng.random() < 0.12:
        paper, ink = ink, paper
    img = np.full((h, w), paper, np.uint8)
    size = float(np.exp(rng.uniform(np.log(7), np.log(90))))
    y = size * 1.4
    while y < h:
        _text(rng, img, (int(rng.uniform(-10, 0.4 * w)), int(y)), size, ink, 2, 40)
        y += size * rng.uniform(1.3, 2.5)
        if rng.random() < 0.15:
            size = float(np.exp(rng.uniform(np.log(7), np.log(90))))
    if rng.random() < 0.25:                                     # ruled table
        step = int(rng.integers(20, 90))
        for v in range(int(rng.integers(0, step)), max(w, h), step):
            cv2.line(img, (v, 0), (v, h), ink, int(rng.integers(1, 4)))
            cv2.line(img, (0, v // 2), (w, v // 2), ink, int(rng.integers(1, 4)))
    if rng.random() < 0.2:                                      # linear-barcode-like bars
        x, y0 = int(rng.integers(0, max(w - 40, 1))), int(rng.integers(0, max(h - 20, 1)))
        unit, tall = rng.uniform(1.5, 6), int(rng.integers(20, 120))
        for _ in range(int(rng.integers(10, 50))):
            bar = int(unit * rng.integers(1, 4))
            cv2.rectangle(img, (x, y0), (x + bar - 1, y0 + tall), ink, -1)
            x += bar + int(unit * rng.integers(1, 3))
    if rng.random() < 0.2:                                      # stamp
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        r = int(rng.integers(15, 70))
        cv2.circle(img, c, r, ink, int(rng.integers(1, 5)), cv2.LINE_AA)
        cv2.circle(img, c, int(r * 0.7), ink, 1, cv2.LINE_AA)
        _text(rng, img, (c[0] - r // 2, c[1]), r * 0.3, ink, 3, 8)
    return img


def _paste(rng, img, patch, tint):
    """Put a gray patch on the frame, turned by any angle, anywhere."""
    h, w = patch.shape
    ang = rng.uniform(-180, 180) if rng.random() < 0.3 else rng.uniform(-12, 12) + 90 * rng.integers(4)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(ang), 1.0)
    M[:, 2] += rng.uniform(0, F, 2) - (w / 2, h / 2)
    a = cv2.warpAffine(np.ones((h, w), np.float32), M, (F, F), flags=cv2.INTER_LINEAR)[..., None]
    g = cv2.warpAffine(patch, M, (F, F), flags=cv2.INTER_LINEAR)[..., None].astype(np.float32)
    img *= 1 - a
    img += a * g * tint


def _hardware(rng, img):
    """Screws, pins and shiny things: banded bars and shaded blobs."""
    for _ in range(int(rng.integers(3, 25))):
        cx, cy = (int(v) for v in rng.integers(0, F, 2))
        tone = rng.uniform(40, 220) * rng.uniform(0.8, 1.2, 3)
        ang = float(rng.uniform(0, 180))
        ax = int(rng.integers(8, 60)), int(rng.integers(4, 25))
        cv2.ellipse(img, (cx, cy), ax, ang, 0, 360, [float(v) for v in tone], -1, cv2.LINE_AA)
        if rng.random() < 0.5:                                  # thread or a row of pins
            u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            v = np.array([-u[1], u[0]])
            pitch, t = int(rng.integers(5, 14)), float(rng.uniform(0.2, 1.8))
            for k in range(-ax[0], ax[0], pitch):
                p = np.array([cx, cy]) + u * k
                cv2.line(img, [int(x) for x in p - v * ax[1]], [int(x) for x in p + v * ax[1]],
                         [float(x) for x in tone * t], max(1, pitch // 3), cv2.LINE_AA)
        else:                                                   # highlight
            cv2.ellipse(img, (cx - ax[1] // 3, cy - ax[1] // 3), (ax[0] // 3 + 1, ax[1] // 4 + 1), ang, 0, 360,
                        [float(v) for v in np.minimum(tone * 1.9, 255)], -1, cv2.LINE_AA)


# The three things on printed pages that the dense net reported once it had not seen them: other
# companies' 2-D symbols, ink stamps, and drawings.
_LOOKALIKES = ("Aztec", "Aztec", "PDF417", "MaxiCode", "MaxiCode")


def _lookalike(rng):
    """A 2-D symbol that is not ours, on its white label: dense square modules to be rejected."""
    kind = _LOOKALIKES[int(rng.integers(len(_LOOKALIKES)))]
    fmt = getattr(zxingcpp.BarcodeFormat, kind)
    m = np.array(zxingcpp.create_barcode(_word(rng, 4, 60).strip() or "A1", fmt).to_image(scale=1, add_quiet_zones=False))
    wide = float(np.exp(rng.uniform(np.log(50), np.log(300))))
    s = wide / m.shape[1]
    code = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    ink, paper = float(rng.uniform(0, 80)), float(rng.uniform(170, 250))
    code = (ink + (paper - ink) * (code.astype(np.float32) / 255.0)).astype(np.uint8)
    pad = int(wide * rng.uniform(0.03, 0.25)) + 1
    return cv2.copyMakeBorder(code, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=paper)


def _ring_text(rng, mask, c, r):
    """Characters set round a circle, as on a seal."""
    size = max(int(r * rng.uniform(0.2, 0.32)), 7)
    n = int(2 * np.pi * r / size)
    for k in range(n):
        cell = np.zeros((size * 2, size * 2), np.uint8)
        _text(rng, cell, (size // 2, int(size * 1.4)), size * 0.7, 255, 1, 2)
        ang = 360.0 * k / n
        M = cv2.getRotationMatrix2D((size, size), -ang, 1.0)
        cell = cv2.warpAffine(cell, M, (size * 2, size * 2))
        x = int(c + (r - size * 0.6) * np.sin(np.radians(ang))) - size
        y = int(c - (r - size * 0.6) * np.cos(np.radians(ang))) - size
        if 0 <= x and 0 <= y and x + size * 2 <= mask.shape[1] and y + size * 2 <= mask.shape[0]:
            np.maximum(mask[y:y + size * 2, x:x + size * 2], cell, out=mask[y:y + size * 2, x:x + size * 2])


def _stamp(rng):
    """Ink coverage (uint8) of a round seal, a boxed rubber stamp or a triangle."""
    w = int(np.exp(rng.uniform(np.log(50), np.log(260))))
    line = max(1, int(w * rng.uniform(0.01, 0.035)))
    kind = int(rng.integers(3))
    if kind == 0:                                               # seal: rings, ring text, emblem
        m = np.zeros((w, w), np.uint8)
        c, r = w // 2, w // 2 - line - 1
        cv2.circle(m, (c, c), r, 255, line, cv2.LINE_AA)
        cv2.circle(m, (c, c), int(r * rng.uniform(0.55, 0.75)), 255, max(1, line // 2), cv2.LINE_AA)
        _ring_text(rng, m, c, r)
        for _ in range(int(rng.integers(3, 25))):
            pts = c + rng.normal(0, r * 0.16, (int(rng.integers(3, 7)), 2))
            if rng.random() < 0.5:
                cv2.fillPoly(m, [pts.astype(np.int32)], 255, cv2.LINE_AA)
            else:
                cv2.polylines(m, [pts.astype(np.int32)], False, 255, max(1, line // 2), cv2.LINE_AA)
    elif kind == 1:                                             # box with capitals
        h = max(int(w * rng.uniform(0.3, 0.6)), 24)
        m = np.zeros((h, w), np.uint8)
        cv2.rectangle(m, (line, line), (w - line - 1, h - line - 1), 255, line)
        rows = int(rng.integers(1, 4))
        for k in range(rows):
            _text(rng, m, (line * 3, int(h * (k + 0.8) / rows)), h * 0.5 / rows, 255, 4, 12)
    else:                                                       # triangle
        m = np.zeros((w, w), np.uint8)
        pts = np.array([[w // 2, line], [w - line - 1, int(w * 0.85)], [line, int(w * 0.85)]])
        cv2.polylines(m, [pts], True, 255, line, cv2.LINE_AA)
        inner = (pts - pts.mean(0)) * 0.7 + pts.mean(0)
        cv2.polylines(m, [inner.astype(np.int32)], True, 255, max(1, line // 2), cv2.LINE_AA)
        _text(rng, m, (int(w * 0.3), int(w * 0.68)), w * 0.1, 255, 3, 8)
    if rng.random() < 0.6:                                      # a worn stamp takes ink unevenly
        wear = cv2.resize(rng.random((9, 9)).astype(np.float32), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_CUBIC)
        m = (m * np.clip(wear * rng.uniform(1.0, 2.0), 0, 1)).astype(np.uint8)
    return m


def _drawing(rng):
    """A printed picture (gray): wash, hatching, pen strokes, sometimes screened to dots."""
    w, h = (int(v) for v in np.exp(rng.uniform(np.log(80), np.log(480), 2)))
    paper = float(rng.uniform(160, 250))
    img = np.full((h, w), paper, np.float32)
    for cells in (int(rng.integers(3, 8)), int(rng.integers(10, 40))):      # ink wash at two grains
        noise = cv2.resize(rng.random((cells, cells)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        img -= np.clip(noise - rng.uniform(0.4, 0.7), 0, 1) * rng.uniform(150, 500)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ink = float(rng.uniform(0, 90))
    for _ in range(int(rng.integers(0, 12))):                   # hatched patches
        c = rng.uniform(0, (w, h))
        ang, pitch = rng.uniform(0, np.pi), rng.uniform(3, 9)
        u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
        half, count = rng.uniform(8, 50), int(rng.integers(3, 15))
        for k in range(count):
            a = c + v * (k - count / 2) * pitch + rng.normal(0, 1.5, 2)
            cv2.line(img, [int(x) for x in a - u * half], [int(x) for x in a + u * half], ink, 1, cv2.LINE_AA)
    for _ in range(int(rng.integers(3, 60))):                   # pen strokes
        n = int(rng.integers(4, 30))
        turn = np.cumsum(rng.normal(0, 0.5, n)) + rng.uniform(0, 2 * np.pi)
        pts = rng.uniform(0, (w, h)) + np.cumsum(np.stack([np.cos(turn), np.sin(turn)], 1) * rng.uniform(2, 9), 0)
        cv2.polylines(img, [pts.astype(np.int32)], False, ink, int(rng.integers(1, 3)), cv2.LINE_AA)
    if rng.random() < 0.35:                                     # halftone screen
        pitch = rng.uniform(3, 6)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) * np.float32(2 * np.pi / pitch)
        screen = 128 + 64 * (np.sin(xx + yy) + np.sin(xx - yy))
        img = np.where(img.astype(np.float32) > screen, np.uint8(paper), np.uint8(ink))
    return img


def _stain(rng, img, mask):
    """Press ink through a coverage mask onto whatever is there, turned, anywhere."""
    h, w = mask.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(rng.uniform(-180, 180) if rng.random() < 0.3 else rng.uniform(-30, 30)), 1.0)
    M[:, 2] += rng.uniform(0, F, 2) - (w / 2, h / 2)
    a = cv2.warpAffine(mask, M, (F, F), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255.0
    tone = (rng.uniform(0, 130) * rng.uniform(0.6, 1.4, 3)).astype(np.float32)
    img += a * np.float32(rng.uniform(0.35, 0.95)) * (tone - img)


def procedural_bg(rng):
    base = rng.uniform(20, 235, 3)
    img = np.ones((F, F, 3), np.float32) * base
    for _ in range(int(rng.integers(0, 8))):               # clutter: bins, parts, shadows
        x0, y0 = rng.integers(0, F, 2)
        w, h = rng.integers(20, 300, 2)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + w), int(y0 + h)),
                      [float(v) for v in rng.uniform(0, 255, 3)], -1)
    if rng.random() < 0.3:
        _hardware(rng, img)
    if rng.random() < 0.75:
        for _ in range(int(rng.integers(1, 5))):
            _paste(rng, img, _sheet(rng), rng.uniform(0.85, 1.1, 3).astype(np.float32))
    if rng.random() < 0.3:
        for _ in range(int(rng.integers(1, 3))):
            _paste(rng, img, _drawing(rng), rng.uniform(0.85, 1.1, 3).astype(np.float32))
    if rng.random() < 0.3:
        for _ in range(int(rng.integers(1, 3))):
            _paste(rng, img, _lookalike(rng), rng.uniform(0.85, 1.1, 3).astype(np.float32))
    if rng.random() < 0.4:
        for _ in range(int(rng.integers(1, 4))):
            _stain(rng, img, _stamp(rng))
    img = img.astype(np.float32)
    for _ in range(int(rng.choice([0, 0, 1, 3, 6]))):           # loose lettering
        height = float(np.exp(rng.uniform(np.log(10), np.log(140))))
        org = int(rng.integers(0, F)), int(rng.integers(0, F))
        mask = np.zeros((F, F), np.uint8)                       # putText wants uint8: draw, then blend
        _text(rng, mask, org, height, 255, 1, 6)
        m = mask.astype(np.float32)[..., None] / 255.0
        img += m * (rng.uniform(0, 255) * rng.uniform(0.85, 1.15, 3).astype(np.float32) - img)
        img = img.astype(np.float32)
    lowfreq = cv2.resize(rng.normal(0, 1, (6, 6)).astype(np.float32), (F, F), interpolation=cv2.INTER_CUBIC)
    img += lowfreq[..., None] * rng.uniform(5, 30)
    img += rng.standard_normal(img.shape, dtype=np.float32) * np.float32(rng.uniform(1, 10))
    return np.clip(img, 0, 255)


def photo_bg(rng, path):
    im = cv2.imread(str(path))
    if im is None:
        return procedural_bg(rng)
    im = im[..., ::-1]
    s = rng.uniform(0.5, 1.0)
    h, w = im.shape[:2]
    ch, cw = int(h * s), int(w * s)
    y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    im = im[y:y + ch, x:x + cw]
    if rng.random() < 0.5:
        im = im[:, ::-1]
    return cv2.resize(np.ascontiguousarray(im), (F, F), interpolation=cv2.INTER_CUBIC).astype(np.float32)


# ----------------------------------------------------------- degradations

MASK_DS = 4      # soft masks are drawn and blurred at 1/MASK_DS size, then upsampled


def _upsample_mask(m, blur):
    # Never below ~0.8 low-res px (about 3 frame px): a hard edge drawn at low
    # resolution and upsampled shows MASK_DS-pixel stair steps no camera makes.
    m = cv2.GaussianBlur(m, (0, 0), max(blur / MASK_DS, 0.8))
    return cv2.resize(m, (F, F), interpolation=cv2.INTER_LINEAR)


def soft_poly_mask(rng, cx, cy, r, blur):
    k = int(rng.integers(5, 10))
    ang = np.sort(rng.uniform(0, 2 * np.pi, k))
    rad = r * rng.uniform(0.6, 1.0, k)
    pts = (np.column_stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)]) / MASK_DS).astype(np.int32)
    m = np.zeros((F // MASK_DS, F // MASK_DS), np.float32)
    cv2.fillPoly(m, [pts], 1.0)
    return _upsample_mask(m, blur)


def occluders(rng, frame, targets):
    """Apply 0-3 occluders, biased to hit a code.  Returns the coverage weight
    map: 1 where modules are fully hidden, 0 where untouched."""
    occ = np.zeros((F, F), np.float32)
    if rng.random() > 0.55 or not targets:
        return frame, occ
    for _ in range(int(rng.integers(1, 4))):
        poly = targets[int(rng.integers(len(targets)))]
        cx, cy = poly.mean(0)
        size = np.sqrt(cv2.contourArea(poly.astype(np.float32)) + 1)
        off = rng.normal(0, size * 0.45, 2)
        kind = rng.choice(["blob", "bar", "haze"], p=[0.4, 0.3, 0.3])
        blur = rng.uniform(0, 4)
        if kind == "bar":
            m = np.zeros((F // MASK_DS, F // MASK_DS), np.float32)
            ang = rng.uniform(0, np.pi)
            d = np.array([np.cos(ang), np.sin(ang)]) * F
            c0 = np.array([cx + off[0], cy + off[1]])
            cv2.line(m, tuple(int(v) for v in (c0 - d) / MASK_DS), tuple(int(v) for v in (c0 + d) / MASK_DS), 1.0,
                     int(max(1, size * rng.uniform(0.1, 0.6) / MASK_DS)))
            m = _upsample_mask(m, blur)
        else:
            m = soft_poly_mask(rng, cx + off[0], cy + off[1], size * rng.uniform(0.3, 1.0), blur)
        if kind == "haze":
            alpha = m * rng.uniform(0.25, 0.85)
            col = np.full(3, rng.uniform(170, 255)) * np.array([1, 1, rng.uniform(0.9, 1.05)])
        else:
            alpha = m
            col = rng.uniform(0, 255, 3) if rng.random() < 0.5 else np.full(3, rng.uniform(0, 90))
        frame = frame * (1 - alpha[..., None]) + np.asarray(col, np.float32) * alpha[..., None]
        occ = np.maximum(occ, np.clip((alpha - 0.25) / 0.5, 0, 1))
    return frame, occ


def illumination(rng, frame):
    h = frame.shape[0]
    # smooth shading
    gx, gy = np.meshgrid(np.linspace(-1, 1, 16, dtype=np.float32), np.linspace(-1, 1, 16, dtype=np.float32))
    a = rng.uniform(0, 2 * np.pi)
    shade = 1 + rng.uniform(0, 0.35) * (np.cos(a) * gx + np.sin(a) * gy)        # a plane: 16x16 is exact
    shade = cv2.resize(shade.astype(np.float32), (h, h), interpolation=cv2.INTER_LINEAR)
    frame = frame * shade[..., None]
    # soft shadows
    for _ in range(int(rng.integers(0, 3))):
        m = soft_poly_mask(rng, *rng.uniform(0, F, 2), rng.uniform(60, 400), rng.uniform(10, 50))
        frame = frame * (1 - m[..., None] * rng.uniform(0.2, 0.65))
    # glare: bright blobs that wash out colour toward white
    for _ in range(int(rng.integers(0, 3))) if rng.random() < 0.35 else ():
        m = soft_poly_mask(rng, *rng.uniform(0, F, 2), rng.uniform(30, 200), rng.uniform(15, 60))
        frame = frame + m[..., None] * rng.uniform(80, 300)
    frame = frame * rng.uniform(0.85, 1.15, 3).astype(np.float32)          # colour cast
    return np.clip(frame, 0, 255)


def optics(rng, frame):
    """Lens/pixel blur and the 2x -> 1x downsample.  Physical, so it is baked
    into cached frames.  Returns uint8, no noise, no compression."""
    s = rng.uniform(0.3, 1.4) if rng.random() < 0.8 else rng.uniform(1.4, 2.4)
    frame = cv2.GaussianBlur(frame, (0, 0), s)
    frame = cv2.resize(frame, (OUT, OUT), interpolation=cv2.INTER_AREA)
    return np.clip(frame, 0, 255).astype(np.uint8)


def degrade(rng, img):
    """Sensor and storage artefacts: gamma, noise, JPEG.  Applied at load time
    to cached frames, freshly each epoch, so no artefact is baked into the
    cache (PLAN.md, Compression).  Takes and returns RGB uint8."""
    # gamma through a 256-entry float table: the same float32 values as pow()
    # on every pixel, at 1/20 the cost (6.9 ms -> 0.3 ms per frame)
    lut = 255 * (np.arange(256, dtype=np.float32) / 255) ** rng.uniform(0.8, 1.25)
    f = cv2.LUT(img, lut)
    f = f + rng.standard_normal(f.shape, dtype=np.float32) * np.float32(rng.uniform(0, 7))
    img = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 96))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(img)


# ------------------------------------------------------------------- frame

_ENC = None


def encoder():
    global _ENC
    if _ENC is None:
        _ENC = Encoder()
    return _ENC


def make_frame(seed, bg_paths=(), n_codes=None, clean=False, with_bits=False, defer_degrade=False):
    """-> (RGB uint8 320x320, list of label dicts).  Deterministic in seed.
    render() plus, unless defer_degrade or clean, degrade() with its own
    seed-derived stream.  The cached dataset uses render() alone."""
    img, labels, _ = render(seed, bg_paths, n_codes, clean, with_bits)
    if not (clean or defer_degrade):
        img = degrade(np.random.default_rng([seed, 7]), img)
    return img, labels


def render(seed, bg_paths=(), n_codes=None, clean=False, with_bits=False):
    """-> (RGB uint8 320x320 without sensor noise or JPEG, labels, info).
    info = {"bg": "procedural" | "photo:<file name>"}.  Deterministic in seed
    and, for photo backgrounds, in the order of bg_paths.

    label: cls ('dm' positive single-region, 'multi' distractor, 'qr'
    distractor), n (module count, None for qr), quad (4x2, 320-px frame
    coordinates, canonical order), visible/covered/outside (0-1), margins
    (module gaps L,T,R,B of the main code: negative = overlapped), px_per_module,
    tilt/theta (degrees).  clean=True skips occluders, lighting, blur, noise,
    JPEG and lens distortion, so tests can separate label errors from degradation.  A code whose visible < 0.5 should be ignored in
    training and scoring (PLAN.md, Occlusion policy)."""
    rng = np.random.default_rng(seed)
    enc = encoder()
    if len(bg_paths) and rng.random() < 0.7:
        bg_path = bg_paths[int(rng.integers(len(bg_paths)))]
        frame, info = photo_bg(rng, bg_path), {"bg": "photo:" + Path(bg_path).name}
    else:
        frame, info = procedural_bg(rng), {"bg": "procedural"}
    fov = rng.uniform(55, 75)
    n_main = int(rng.choice([1, 2, 3, 4], p=[0.5, 0.3, 0.15, 0.05])) if n_codes is None else n_codes
    items = []                                # (cam, plane, main_is_distractor)
    placed = []                               # bounding boxes
    plans = [("dm", int(rng.choice(SINGLE, p=[0.30, 0.14, 0.10, 0.12, 0.08, 0.07, 0.06, 0.07, 0.06])))
             for _ in range(n_main)]
    plans += [("multi", int(rng.choice(MULTI))) for _ in range(int(rng.choice([0, 1, 2], p=[0.55, 0.3, 0.15])))]
    plans += [("qr", 0) for _ in range(int(rng.choice([0, 1], p=[0.7, 0.3])))]
    for kind, n in plans:
        for _try in range(15):
            plane = Plane(enc, rng, n, "qr" if kind == "qr" else "dm")
            nn = plane.n
            s = np.exp(rng.uniform(np.log(2.5), np.log(10.0))) * 2          # F-scale px per module
            s = min(s, 0.5 * F / nn)                                        # code at most half the frame
            centre = rng.uniform(0.12 * F, 0.88 * F, 2) if rng.random() < 0.8 else rng.uniform(-0.05 * F, 1.05 * F, 2)
            cam = Camera(rng, nn, s, centre, fov)
            if clean:
                cam.k1 = cam.k2 = 0.0       # a 4-corner rectify cannot undo lens curvature
            poly = edge_polygon(cam, [[0, 0], [nn, 0], [nn, nn], [0, nn]], 4)
            if not np.isfinite(poly).all() or np.abs(poly).max() > 4 * F:
                continue
            c4 = cam.forward(np.array([[0, 0], [nn, 0], [nn, nn], [0, nn]], float))
            edges = [np.linalg.norm(c4[(i + 1) % 4] - c4[i]) for i in range(4)]
            if min(edges) < MIN_EDGE_RATIO * max(edges) or cv2.contourArea(c4.astype(np.float32)) < (2.0 * nn) ** 2:
                continue
            box = np.array([*poly.min(0), *poly.max(0)])
            if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed):
                continue
            placed.append(box)
            items.append((cam, plane, kind))
            break
    labels, polys = [], []
    for cam, plane, kind in items:
        w = warp_plane(plane, cam)
        if w is None:
            continue
        (x0, y0, x1, y1), layer = w
        a = layer[..., 3:4]
        frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1 - a) + layer[..., :3]
    for cam, plane, kind in items:
        for k, c in enumerate(plane.codes):
            poly = edge_polygon(cam, c["quad"], 10)
            corners = cam.forward(np.array(c["quad"], float))
            polys.append((poly, corners, c, cam, plane, k == 0, kind))
    if clean:
        occ = np.zeros((F, F), np.float32)
    else:
        frame, occ = occluders(rng, frame, [p[0] for p in polys if p[2]["cls"] == "dm"])
        frame = illumination(rng, frame)
    for poly, corners, c, cam, plane, is_main, kind in polys:
        mask = np.zeros((F, F), np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        area = max(cv2.contourArea(poly.astype(np.float32)), 1e-6)
        inside = float(mask.sum())
        outside = float(np.clip(1 - inside / area, 0, 1))
        covered = float((occ * mask).sum() / inside) if inside > 0 else 1.0
        cls = c["cls"]
        labels.append({
            "cls": cls, "n": c["n"],
            "quad": (corners / 2).round(2).tolist(),
            "visible": round((1 - outside) * (1 - covered), 3),
            "covered": round(covered, 3), "outside": round(outside, 3),
            "margins": [round(m, 2) for m in plane.margins] if is_main else None,
            "px_per_module": None if c["n"] is None else round(float(np.mean(
                [np.linalg.norm(corners[(i + 1) % 4] - corners[i]) for i in range(4)])) / 2 / c["n"], 2),
            "tilt": round(cam.tilt, 1), "theta": round(cam.theta, 1),
            **({"thin_bar": True} if c["thin_bar"] else {}),
            **({"bits": c["M"]} if with_bits else {}),      # true module matrix (dark = True)
        })
    if clean:
        return np.clip(cv2.resize(frame, (OUT, OUT), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8), labels, info
    return optics(rng, frame), labels, info


# ------------------------------------------------------------- contact sheet

def draw(img, labels):
    big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)[..., ::-1].copy()
    colour = {"dm": (0, 220, 0), "multi": (0, 150, 255), "qr": (255, 160, 0)}
    for l in labels:
        q = (np.array(l["quad"]) * 2).astype(np.int32)
        col = colour[l["cls"]] if l["visible"] >= 0.5 else (140, 140, 140)
        cv2.polylines(big, [q], True, col, 1)
        cv2.polylines(big, [q[[0, 3, 2]]], False, col, 3)            # the L edges
        cv2.putText(big, f'{l["n"] or "qr"} {l["visible"]:.2f}', tuple(q[0] + [2, -4]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return big


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bg-index")
    ap.add_argument("--images")
    a = ap.parse_args()
    bgs = []
    if a.bg_index:
        idx = json.load(open(a.bg_index))["images"]
        bgs = [Path(a.images) / i["file"] for i in idx
               if i["split"] == "train" and not any(o["cls"] in ("dm", "ignore") for o in i["objs"])][:2000]
    tiles = [draw(*make_frame(a.seed + i, bgs)) for i in range(a.n)]
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(a.out, np.vstack(rows))


if __name__ == "__main__":
    main()
