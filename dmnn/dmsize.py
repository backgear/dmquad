"""Estimate a Data Matrix's module count from its image and corner quad.

The dataset gives each code's four corners but not its size (10x10, 12x12,
...).  We want the size distribution, because small symbols (10x10) are the
hard case: a module is a few pixels, and there is little data to vote with.

Method.  Warp the quad to a square.  Module edges fall on a regular grid, so
the gradient profile along each axis has peaks at multiples of side/n.  For
each legal size n, score how much stronger the profile is on the n-1
interior grid lines than halfway between them.  The true n scores high; 2n
has its lines on both real edges and mid-module (so a lower contrast), and
n/2 has half its lines on mid-module.  The best n wins; the margin over the
runner-up says how sure we are.

Limits: needs about 2 px per module after the warp, a roughly tight quad
(the quiet zone inside the quad shifts the grid), and a code that is not
nearly all one colour.  It returns None rather than guess when the margin
is small.
"""
import cv2
import numpy as np

# Square ECC200 symbol sizes, in modules per side.
SIZES = (10, 12, 14, 16, 18, 20, 22, 24, 26, 32, 36, 40, 44, 48)
SINGLE_REGION = (10, 12, 14, 16, 18, 20, 22, 24, 26)
WARP = 480


def rectify(gray, quad, size=WARP):
    """Warp the quad to a size x size square (corner order may be any cyclic
    order; the result is a rotated or mirrored view, which does not matter
    for counting)."""
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    m = cv2.getPerspectiveTransform(np.float32(quad), dst)
    return cv2.warpPerspective(gray, m, (size, size), flags=cv2.INTER_CUBIC)


def _profile(img, axis):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
    d = np.abs(np.diff(g, axis=axis))
    return d.sum(axis=1 - axis)          # one value per boundary position


def _score(prof, n, win):
    """Contrast of the profile on grid lines vs. between them."""
    s = len(prof) + 1
    pitch = s / n
    ks = np.arange(1, n)
    def at(pos):
        out = []
        for p in pos:
            c = int(round(p)) - 1
            lo, hi = max(0, c - win), min(len(prof), c + win + 1)
            out.append(prof[lo:hi].max())
        return np.array(out)
    on = at(ks * pitch)
    mid = at((ks - 0.5) * pitch)
    return (on.mean() - mid.mean()) / (prof.mean() + 1e-9)


def estimate(gray, quad, min_margin=0.08, sizes=SIZES):
    """Return (n, margin) or (None, margin).  margin = best - runner-up.
    Pass sizes=SINGLE_REGION once has_cross() has ruled out multi-region."""
    sq = rectify(gray, quad)
    px, py = _profile(sq, 1), _profile(sq, 0)
    scores = []
    for n in sizes:
        win = max(1, int(WARP / n * 0.12))
        scores.append(0.5 * (_score(px, n, win) + _score(py, n, win)))
    order = np.argsort(scores)[::-1]
    margin = scores[order[0]] - scores[order[1]]
    return (sizes[order[0]] if margin >= min_margin else None), float(margin)


def has_cross(gray, quad):
    """True if the code shows the alignment-pattern cross of a multi-region
    symbol (32x32 and up).  The cross has a solid bar through the middle, so
    the horizontal edge energy along the central rows (and vertical energy
    along the central columns) falls well below the typical row.  The
    outer rows are skipped: the finder pattern's solid edges dip there too.
    Returns (bool, depth) where depth = 1 - centre/median, higher is surer."""
    sq = rectify(gray, quad)
    g = cv2.GaussianBlur(sq.astype(np.float32), (0, 0), 1.0)
    row = np.abs(np.diff(g, axis=1)).sum(axis=1)     # per row
    col = np.abs(np.diff(g, axis=0)).sum(axis=0)     # per column
    depths = []
    for p in (row, col):
        mid = len(p) // 2
        centre = p[mid - 12:mid + 12].min()           # a +-12 px band at the centre
        body = p[int(0.12 * len(p)):int(0.88 * len(p))]
        depths.append(1 - centre / (np.median(body) + 1e-9))
    depth = min(depths)                               # both bars must dip
    return depth > 0.35, float(depth)
