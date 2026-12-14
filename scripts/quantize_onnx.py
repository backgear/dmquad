"""Store a net's weights as int8, to make the file a quarter of the size.

python scripts/quantize_onnx.py IN.onnx OUT.onnx

Only the stored form changes.  Each Conv and Gemm weight becomes int8 with one scale per output
channel, and a DequantizeLinear node turns it back to float; the arithmetic stays float, so speed
and the runtime code do not change.  The cost is rounding: at most half of 1/127 of a channel's
largest weight.  scripts/export_onnx.py applies this to the patch nets.
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def int8_weights(model, min_size=256):
    g = model.graph
    init = {i.name: i for i in g.initializer}
    nodes, done = [], set()
    for node in g.node:
        name = node.input[1] if node.op_type in ("Conv", "Gemm") else None
        if name in init and name not in done and np.prod(init[name].dims) >= min_size:
            # Conv weights lead with the output channel; so does a Gemm weight with transB=1
            assert node.op_type == "Conv" or any(a.name == "transB" and a.i == 1 for a in node.attribute)
            w = numpy_helper.to_array(init[name])
            scale = np.abs(w.reshape(len(w), -1)).max(1) / 127.0
            scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
            q = np.round(w / scale.reshape(-1, *[1] * (w.ndim - 1))).astype(np.int8)
            g.initializer.remove(init[name])
            g.initializer.extend([numpy_helper.from_array(q, name + "_q"), numpy_helper.from_array(scale, name + "_s"),
                                  numpy_helper.from_array(np.zeros(len(w), np.int8), name + "_z")])
            nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_s", name + "_z"], [name], axis=0))
            done.add(name)
        nodes.append(node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    onnx.save(int8_weights(onnx.load(sys.argv[1])), sys.argv[2])
