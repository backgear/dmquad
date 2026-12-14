"""Dump a trained net's weights, batch norms folded, for the TFLite builder.

python scripts/tfl_weights.py dense|patch CKPT OUT.npz

Runs in the torch venv.  scripts/tfl_build.py (the TensorFlow venv) rebuilds the net in
Keras from this file.  Keys: "<module path>/W|b|stride|groups" for each conv (BN folded
into W and b), "<path>/W|b" for each Linear.  Torch conv weights are (out, in/groups, kh, kw).
"""
import sys
from pathlib import Path

import numpy as np
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def dump(net, out):
    d, seen = {}, set()
    for name, m in net.named_modules():
        kids = list(m.children())
        if isinstance(m, nn.Sequential) and len(kids) == 3 and isinstance(kids[0], nn.Conv2d) and isinstance(kids[1], nn.BatchNorm2d):
            c = fuse_conv_bn_eval(kids[0].eval(), kids[1].eval())      # a cbr block
            seen.update({id(kids[0]), id(c)})
            d[f"{name}/W"], d[f"{name}/b"] = c.weight.detach().numpy(), c.bias.detach().numpy()
            d[f"{name}/stride"], d[f"{name}/groups"] = np.array(c.stride[0]), np.array(c.groups)
        elif isinstance(m, nn.Conv2d) and id(m) not in seen and name in ("heat", "reg"):
            d[f"{name}/W"], d[f"{name}/b"] = m.weight.detach().numpy(), m.bias.detach().numpy()
            d[f"{name}/stride"], d[f"{name}/groups"] = np.array(1), np.array(1)
        elif isinstance(m, nn.Linear):
            d[f"{name}/W"], d[f"{name}/b"] = m.weight.detach().numpy(), m.bias.detach().numpy()
    np.savez(out, **d)
    return d


if __name__ == "__main__":
    kind, ck, out = sys.argv[1:4]
    if kind == "dense":
        from dmnn import eval as E
        net = E.load_net(ck, "cpu").eval()
    else:
        from dmnn import patch as PT
        net = PT.load_patch(ck, "cpu").eval()
    d = dump(net, out)
    print(f"{kind}: {len({k.split('/')[0] for k in d})} layers, {sum(v.size for v in d.values())} numbers -> {out}")
