"""Export the trained nets to ONNX for dmquad (the torch-free runtime).

python scripts/export_onnx.py SET DENSE.pt PATCH.pt [FINE.pt]      -> dmquad/models/SET/

Writes dense.onnx, patch.onnx, fine.onnx and model.json.  The numbers the runtime needs to read the
outputs (stride, corner scale, patch geometry) go into model.json: cv2.dnn cannot read ONNX metadata.
The patch nets' weights are stored as int8 (scripts/quantize_onnx.py); --float keeps them float.

  dense   in  image  N x 1 x H x W  float, gray / 255; H and W multiples of 32
          out heat   N x 1 x H/4 x W/4  logits
              reg    N x 10 x H/4 x W/4  8 corner offsets (/ corner_scale px), 2 centre offsets (cells)
  patch,  in  patch  N x 1 x P x P  float, gray / 255
  fine    out out    N x 14  cos4t, sin4t, log(side/S), 8 corner residuals, 2 centre offsets, score logit
"""
import json
import sys
from pathlib import Path

import onnx
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dmnn import data as D, eval as E, patch as PT
from quantize_onnx import int8_weights

keep_float = "--float" in sys.argv
argv = [v for v in sys.argv[1:] if v != "--float"]
name, dense_ck, patch_ck = argv[:3]
fine_ck = argv[3] if len(argv) > 3 else None
out = ROOT / "dmquad" / "models" / name
out.mkdir(parents=True, exist_ok=True)
kw = dict(opset_version=17, dynamo=False)

net = E.load_net(dense_ck, "cpu").eval()
assert net.in_ch == 1 and net.head_kind == "corner", "the runtime expects a gray corner-head net"
torch.onnx.export(net, torch.zeros(1, 1, 320, 320), out / "dense.onnx", input_names=["image"], output_names=["heat", "reg"],
                  dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}, "heat": {0: "n", 2: "gh", 3: "gw"}, "reg": {0: "n", 2: "gh", 3: "gw"}}, **kw)
# no licence is written here: it depends on what the checkpoints were trained on
meta = {"stride": D.STRIDE, "corner_scale": D.CSCALE, "sources": {"dense": str(dense_ck)}}
for stage, ck in (("patch", patch_ck), ("fine", fine_ck)):
    if ck is None:
        (out / f"{stage}.onnx").unlink(missing_ok=True)
        continue
    p = PT.load_patch(ck, "cpu")
    torch.onnx.export(p, torch.zeros(1, 1, p.p, p.p), out / f"{stage}.onnx", input_names=["patch"], output_names=["out"],
                      dynamic_axes={"patch": {0: "n"}, "out": {0: "n"}}, **kw)
    if not keep_float:
        onnx.save(int8_weights(onnx.load(out / f"{stage}.onnx")), out / f"{stage}.onnx")
    meta[stage] = {"size": p.p, "side": p.side}
    meta["sources"][stage] = str(ck)
meta["sources"] = {k: "/".join(Path(v).parts[-3:]) for k, v in meta["sources"].items()}
(out / "model.json").write_text(json.dumps(meta, indent=1))
for f in sorted(out.glob("*.onnx")):
    print(f"{f.relative_to(ROOT)}  {f.stat().st_size / 1024:.0f} KB")
