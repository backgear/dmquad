# dmquad

A cleanly-licensed model for detecting QR and DM codes.[^1]

It finds each code in a photo and returns its four corners, ready to dewarp and decode.  Every
training frame is drawn by the code here, and the code and weights are MIT.

![A label photographed at a slant, the four corners found, and the code dewarped](docs/example.jpg)

The picture is rendered (`scripts/make_example.py`); it shows the best find.

## Use

The library needs numpy and OpenCV (4.8 or later), no torch.  `onnxruntime` makes it faster.

    pip install '.[fast]'
    dmquad photo.jpg --crops out/

```python
import cv2, dmquad

locate = dmquad.Locator()                  # or Locator("all") to include QR and multi-region
photo = cv2.imread("photo.jpg")
for code in locate(photo):
    crop, H = dmquad.rectify(photo, code.corners)
```

It does not decode: hand the crop to a decoder.  [dmquad/README.md](dmquad/README.md) has the model
sets, the knobs, measured accuracy and limits.

The corners on the real photos used to measure it are annotations I made myself, with
`dmnn/labeler.py` (`python -m dmnn.labeler EVAL_DIR`, then click the four corners in a browser).  The
photos are not in the repository.  Training needs no annotation: the renderer knows where it put
each corner.

## How it works

Three small nets.  A dense detector (about 94,000 weights) searches the photo in 320x320 tiles at
several scales and gives rough quads.  A patch net cuts out each find and places the corners.  A
second pass does it again with the code turned upright.

## Train it yourself

Training needs torch, numpy, OpenCV, zxing-cpp and onnx, and a GPU.  The shipped nets took about an
hour each for the dense net and one to two hours for each patch net on small Pascal cards, plus the
time to render frames on a CPU.

Render the frames (126,000 of them, about 18 GB).  Ids from 900000 up are held out for validation.

    python -m dmnn.gen DATA --start 0      --count 120000
    python -m dmnn.gen DATA --start 900000 --count 6000

The `all` set:

    python -m dmnn.train --data DATA --out runs/dense --input gray --distractors positive \
        --rel-loss --steps 96000 --minutes 600
    python -m dmnn.patch --data DATA --out runs/patch --all-codes --aux-w 0 --steps 120000
    python -m dmnn.patch --data DATA --out runs/fine  --all-codes --fine --jit-c 0.04 --jit-s 0.1 \
        --lr 1e-3 --init runs/patch/ckpt.pt --steps 120000
    python scripts/export_onnx.py all runs/dense/ckpt.pt runs/patch/ckpt.pt runs/fine/ckpt.pt

The `dm` set: the same with `--distractors negative`, no `--rel-loss`, 12000 steps for the dense net,
and no `--all-codes` or `--aux-w 0` for the patch nets.

**What reproduces.**  The recipe does; the shipped weights do not come out bit for bit.  The renderer
changed while they were being trained (each frame records its version), only the `all` dense net was
trained on the current one, and GPU training is not deterministic.  Expect similar nets.  The
accuracy tables were also measured partly on private photos, which are not in the repository.

## Layout

    dmquad/     the library and its two model sets
    dmnn/       renderer (synth, gen), training (train, patch), evaluation
    scripts/    export, quantize, and the research scripts behind the measurements
    tests/      tests for the library
    PLAN.md     decisions and measurements, in the order they were made
    docs/       hardware notes and a dated report

`PLAN.md`, `docs/` and most of `scripts/` are a lab notebook: they name local paths and machines,
and describe model sets that are no longer shipped.

[^1]: Meant as a reproducible, DM/QR-only answer to
    [mapo80/barcodes](https://huggingface.co/datasets/mapo80/barcodes). That dataset covers twelve barcode classes, but
    the licences behind its images are unverified.  This project has not been benchmarked against it.
