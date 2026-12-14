# dmquad

A cleanly-licensed model for detecting QR and DM codes.[^1]  No third-party training images; MIT code
and weights.

Finds Data Matrix codes in a photo and returns the four corners of each, good enough to dewarp the
code and hand it to a decoder.  It does not decode.  Needs numpy and OpenCV (4.8 or later), no torch;
with `onnxruntime` installed it runs 1.5-3x faster.

    pip install 'dmquad-0.1.0-py3-none-any.whl[fast]'    # or '.[fast]' from a checkout
    dmquad photo.jpg --crops out/            # JSON on stdout, one dewarped PNG per code

```python
import cv2, dmquad

locate = dmquad.Locator()                    # loads the nets; keep it around
photo = cv2.imread("photo.jpg")
for code in locate(photo):                   # best first
    code.corners                             # 4x2 image pixels, clockwise on screen
    code.score, code.patch_score             # 0-1
    crop, H = dmquad.rectify(photo, code.corners, size=90, margin=0.3)
```

## What the corners mean

Clockwise on screen, starting nearest the image's top left.  The library does not say which corner
has the L; dmrs and zxing find that themselves.  `rectify` undoes tilt and perspective, not lens
curvature or a bent label.

## Model sets

| name | finds | size |
|---|---|---|
| `dm` (default) | single-region Data Matrix, 10x10 to 26x26 | 2.3 MB |
| `all` | also multi-region Data Matrix and QR; does not say which it found | 2.3 MB |

Both were trained only on frames we rendered ourselves: no third-party images.  The code and the
model weights are MIT licensed (`LICENSE`).

Neither is better at everything.  `all` finds more (on the same rendered frames, 11% more of the
whole single-region codes) and invents less on the photos below.  `dm` places large codes better,
and reports few QR or multi-region symbols.

A set is a directory: `model.json`, `dense.onnx` (finds codes, 0.4 MB), `patch.onnx` and `fine.onnx`
(place the corners, 0.9 MB each).  The last two store their weights as int8 and compute in float.
That rounding changes the share of codes placed more than one module off by about half a point.

## Knobs that matter

- `threshold` (0.3).  Lower finds more and invents more.  On 5 cluttered photos with 27 codes, all
  found at each setting, finds that were not one of those codes:

  | threshold | 0.2 | 0.3 | 0.4 |
  |---|---|---|---|
  | `dm` | 46 | 17 | 9 |
  | `all` | 16 | 7 | 4 |

  A decoder rejects them.
- `scales`.  0.25 and 0.125 are there for close-ups, codes hundreds of pixels wide.
- `workers`.  onnxruntime only.  With OpenCV, set `cv2.setNumThreads` yourself.

## Measured

Time for a 12 MP image on a 4-core Xeon E3-1225 v5:

| backend | time |
|---|---|
| onnxruntime, 4 workers | 0.26 s |
| OpenCV alone | 0.47 s |
| onnxruntime, 1 worker | 0.72 s |

On 5 photos of flat labels (27 Data Matrix codes, never trained on).  I annotated the corners myself
with this repository's `dmnn/labeler.py` (`python -m dmnn.labeler EVAL_DIR`, in a browser):

| | `dm` | `all` |
|---|---|---|
| found | 27 | 27 |
| corner error, median (modules) | 0.29 | 0.25 |
| read by dmrs from `rectify` crops, told the size | 24 | 24 |

On rendered frames the nets did not train on, codes that are whole and uncovered, found, and then
placed more than one module off:

| over 1 module | 10x10 | 12-18 | 20-26 | multi-region |
|---|---|---|---|---|
| `dm` | 1.5% | 7% | 10% | not its job |
| `all` | 1.5% | 9% | 20% | 36% |

## Limits

- Corner error is a roughly fixed fraction of a code's width, so large symbols are off by more
  modules.  10x10 is what it is best at.
- A heavily covered code can be placed badly, however large it looks.
- `rectify` cannot flatten a curved label.
- Rendered frames have no colour fringing, and nothing here was trained or tested on a specific
  phone's lens beyond the 5 photos.

[^1]: Meant as a reproducible, DM/QR-only answer to
    [mapo80/barcodes](https://huggingface.co/datasets/mapo80/barcodes).
