"""TFLite worker, run in the TensorFlow venv.

python scripts/tfl_run.py serve MODEL.tflite THREADS     # stdin/stdout: npy frames, see tfl_eval.py
python scripts/tfl_run.py bench MODEL.tflite THREADS     # median / p10 / p90 ms per invoke, random input

serve: reads (8-byte length, npy bytes) = float32 images in [0, 1], N x H x W x C; replies with
the number of outputs, then each output as (length, npy), float32 (int8 outputs dequantised),
one invoke per image.  A uint8 input is quantised with the model's own scale and zero point.
"""
import io
import struct
import sys
import time

import numpy as np

try:                                   # the small interpreter-only package, if installed (tangerine)
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                    # otherwise TensorFlow's own
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter


def load(path, threads):
    it = Interpreter(model_path=path, num_threads=threads)
    it.allocate_tensors()
    return it


def feed(it, x):
    d = it.get_input_details()[0]
    if d["dtype"] in (np.uint8, np.int8):
        sc, zp = d["quantization"]
        info = np.iinfo(d["dtype"])
        x = np.clip(np.round(x / sc + zp), info.min, info.max).astype(d["dtype"])
    it.set_tensor(d["index"], x)


def outs(it):
    res = []
    for d in it.get_output_details():
        a = it.get_tensor(d["index"])
        if d["dtype"] != np.float32:
            sc, zp = d["quantization"]
            a = (a.astype(np.float32) - zp) * sc
        res.append(a)
    return res


def rd(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return np.load(io.BytesIO(f.read(n)))


def wr(f, a):
    b = io.BytesIO(); np.save(b, a); b = b.getvalue()
    f.write(struct.pack("<Q", len(b))); f.write(b)


if __name__ == "__main__":
    mode, model, th = sys.argv[1], sys.argv[2], int(sys.argv[3])
    it = load(model, th)
    if mode == "bench":
        d = it.get_input_details()[0]
        x = np.random.default_rng(0).random(d["shape"]).astype(np.float32)
        for _ in range(10):
            feed(it, x); it.invoke()
        t = []
        for _ in range(100):
            s = time.perf_counter(); feed(it, x); it.invoke(); outs(it); t.append((time.perf_counter() - s) * 1000)
        t = np.sort(t)
        print(f"{np.median(t):.2f} {t[10]:.2f} {t[90]:.2f}")
    else:
        fin, fout = sys.stdin.buffer, sys.stdout.buffer
        while True:
            try:
                x = rd(fin)
            except (struct.error, EOFError):
                break
            res = []
            for i in range(x.shape[0]):
                feed(it, x[i:i + 1]); it.invoke(); res.append(outs(it))
            fout.write(struct.pack("<Q", len(res[0])))
            for k in range(len(res[0])):
                wr(fout, np.concatenate([r[k] for r in res]))
            fout.flush()
