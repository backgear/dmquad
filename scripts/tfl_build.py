"""Rebuild a dense or patch net in Keras from tfl_weights.py's file and convert to TFLite.

python scripts/tfl_build.py dense|patch WEIGHTS.npz OUTDIR [CALIB.npy]

TensorFlow venv.  Writes OUTDIR/float.tflite and, given CALIB.npy (uint8 images,
N x H x W x 1), OUTDIR/int8.tflite with full integer quantisation.  Also prints how far
the Keras model is from the torch model if OUTDIR/ref_in.npy and ref_out.npz exist.

TFL_SIZE=640 in the environment builds the dense net for a 640 input (default 320).

Details that bite:
  * torch pads a stride-2 3x3 conv symmetrically (1 each side); TF 'same' pads 0 before
    and 1 after on even sizes.  So every 3x3 conv gets an explicit ZeroPadding2D(1), 'valid'.
  * torch flattens (C, H, W); Keras flattens (H, W, C).  The first Linear's columns are
    permuted to match.
  * The gray dense net takes the Y plane directly (1 input channel; the torch net did the
    luminance mix itself when fed RGB).
  * Outputs are split so each gets its own 8-bit range: dense = heat, corners (8), offsets (2);
    patch = angle pair, geometry (log side, residuals, offsets), score logit.
"""
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers as L


class B:
    def __init__(self, w):
        self.w = w

    def conv(self, x, name, relu=True):
        W, b = self.w[f"{name}/W"], self.w[f"{name}/b"]
        s, g = int(self.w[f"{name}/stride"]), int(self.w[f"{name}/groups"])
        cout, cin_g, kh, kw = W.shape
        if kh == 3:
            x = L.ZeroPadding2D(1)(x)
        if g > 1 and g == W.shape[0] and cin_g == 1:              # depthwise
            lay = L.DepthwiseConv2D(kh, strides=s, padding="valid", use_bias=True, name=name.replace(".", "_"))
            lay.build(x.shape)
            lay.set_weights([W.transpose(2, 3, 0, 1), b])
        else:
            lay = L.Conv2D(cout, kh, strides=s, padding="valid", use_bias=True, name=name.replace(".", "_"))
            lay.build(x.shape)
            lay.set_weights([W.transpose(2, 3, 1, 0), b])
        x = lay(x)
        return L.ReLU(max_value=6.0)(x) if relu else x

    def dwsep(self, x, name):
        return self.conv(self.conv(x, name + ".0"), name + ".1")

    def blocks(self, x, name):
        n = 0
        while f"{name}.{n}.0/W" in self.w:
            x = self.dwsep(x, f"{name}.{n}"); n += 1
        return x

    def dense_out(self, x, name, lo, hi, tag):
        W, b = self.w[f"{name}/W"], self.w[f"{name}/b"]
        lay = L.Conv2D(hi - lo, 1, use_bias=True, name=tag)
        lay.build(x.shape)
        lay.set_weights([W[lo:hi].transpose(2, 3, 1, 0), b[lo:hi]])
        return lay(x)


def build_dense(w):
    b = B(w)
    cin = w["stem/W"].shape[1]
    side = int(os.environ.get("TFL_SIZE", 320))               # the net is fully convolutional: any multiple of 32
    inp = L.Input((side, side, cin), name="image")
    x = b.conv(inp, "stem")
    f4 = b.blocks(x, "s4"); f8 = b.blocks(f4, "s8"); f16 = b.blocks(f8, "s16"); f32 = b.blocks(f16, "s32")
    # One RESIZE_NEAREST_NEIGHBOR op.  Keras' UpSampling2D lowers to shape / slice / tile /
    # concat / reshape chains that XNNPACK cannot take, which chops the graph into pieces.
    # (For an exact 2x, TF's half-pixel-centre nearest picks input pixel out // 2, as torch does.)
    up = lambda t: L.Lambda(lambda v, h=t.shape[1], w=t.shape[2]: tf.image.resize(v, (2 * h, 2 * w), method="nearest"))(t)
    p = b.conv(f32, "l32")
    p = b.dwsep(L.Add()([b.conv(f16, "l16"), up(p)]), "sm16")
    p = b.dwsep(L.Add()([b.conv(f8, "l8"), up(p)]), "sm8")
    p = b.dwsep(L.Add()([b.conv(f4, "l4"), up(p)]), "sm4")
    p = b.blocks(p, "head")
    n = w["reg/W"].shape[0]
    outs = [b.dense_out(p, "heat", 0, 1, "heat"), b.dense_out(p, "reg", 0, 8, "corners"), b.dense_out(p, "reg", 8, 10, "offsets")] if n == 10 \
        else [b.dense_out(p, "heat", 0, 1, "heat"), b.dense_out(p, "reg", 0, 2, "angle"), b.dense_out(p, "reg", 2, 13, "geometry"), b.dense_out(p, "reg", 13, n, "lorient")]
    return tf.keras.Model(inp, outs)


def build_patch(w):
    b = B(w)
    inp = L.Input((128, 128, 1), name="patch")
    x = b.conv(inp, "trunk.0")
    n = 1
    while f"trunk.{n}.0/W" in w:
        x = b.dwsep(x, f"trunk.{n}"); n += 1
    C = x.shape[-1]
    x = L.Flatten()(x)                                           # (H, W, C) order
    W1 = w["fc.1/W"].reshape(w["fc.1/W"].shape[0], C, 4, 4).transpose(0, 2, 3, 1).reshape(w["fc.1/W"].shape[0], -1)
    d1 = L.Dense(W1.shape[0], name="fc1"); d1.build(x.shape); d1.set_weights([W1.T, w["fc.1/b"]])
    x = L.ReLU(max_value=6.0)(d1(x))
    W3, b3 = w["fc.3/W"], w["fc.3/b"]
    outs = []
    for tag, lo, hi in (("angle", 0, 2), ("geometry", 2, 13), ("score", 13, 14)):
        d = L.Dense(hi - lo, name=tag); d.build(x.shape); d.set_weights([W3[lo:hi].T, b3[lo:hi]])
        outs.append(d(x))
    return tf.keras.Model(inp, outs)


def convert(model, calib, out_int8=None):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    flt = conv.convert()
    if calib is None:
        return flt, None
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ({"input": (a.astype(np.float32) / 255.0)[None]} if False else [(a.astype(np.float32) / 255.0)[None]] for a in calib)
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.uint8
    c.inference_output_type = tf.float32 if False else tf.int8
    return flt, c.convert()


if __name__ == "__main__":
    kind, wf, out = sys.argv[1:4]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    w = dict(np.load(wf))
    model = build_dense(w) if kind == "dense" else build_patch(w)
    print(f"keras model: {model.count_params()} params, outputs {[o.shape[1:] for o in model.outputs]}")
    if (out / "ref_in.npy").exists() and int(os.environ.get("TFL_SIZE", 320)) == 320:    # references are 320 frames
        x = np.load(out / "ref_in.npy"); ref = np.load(out / "ref_out.npz")
        got = model.predict(x, verbose=0)
        got = got if isinstance(got, list) else [got]
        for i, g in enumerate(got):
            r = ref[f"o{i}"]
            print(f"  keras vs torch, output {i}: max abs diff {np.abs(g - r).max():.2e} (output range {np.abs(r).max():.2f})")
    calib = np.load(sys.argv[4]) if len(sys.argv) > 4 else None
    flt, q = convert(model, calib)
    (out / "float.tflite").write_bytes(flt)
    print(f"float.tflite {len(flt) / 1024:.0f} KB")
    if q is not None:
        (out / "int8.tflite").write_bytes(q)
        print(f"int8.tflite  {len(q) / 1024:.0f} KB")
