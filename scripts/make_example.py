"""Draw the README's example: a label seen at a slant, the quad dmquad finds, the code dewarped.

python scripts/make_example.py [OUT.jpg]        (default docs/example.jpg)

The scene is rendered here, so the picture can be published and made again.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import dmquad

TEXT = "PART-0042 LOT 7"
rng = np.random.default_rng(3)

# the label, face on
code = np.array(zxingcpp.create_barcode(TEXT, zxingcpp.BarcodeFormat.DataMatrix).to_image(scale=14, add_quiet_zones=False))
s = code.shape[0]
label = np.full((s + 120, s + 520), 236, np.uint8)
label[60:60 + s, 50:50 + s] = np.where(code < 128, 25, 236)
for text, y, size, thick in (("WIDGET, BRASS", 100, 1.2, 3), ("qty 25   bin C-14", 160, 0.9, 2), (TEXT, 215, 0.9, 2)):
    cv2.putText(label, text, (s + 90, y), cv2.FONT_HERSHEY_SIMPLEX, size, 30, thick, cv2.LINE_AA)
for i, x in enumerate(np.cumsum(rng.integers(4, 12, 44))):
    cv2.rectangle(label, (int(s + 90 + x), 245), (int(s + 90 + x) + 2 + 3 * (i % 3 == 0), s + 85), 30, -1)

# seen from low and to one side
W, H = 960, 640
h, w = label.shape
quad = np.float32([[250, 170], [800, 265], [715, 510], [95, 345]])
M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), quad)
grain = cv2.resize(rng.random((H // 8, W // 8)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
scene = (95 + 45 * grain).astype(np.uint8)
cv2.warpPerspective(label, M, (W, H), dst=scene, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_TRANSPARENT)
light = np.linspace(1.08, 0.72, W, dtype=np.float32)[None, :]
scene = cv2.GaussianBlur(scene.astype(np.float32) * light, (0, 0), 0.8) + rng.normal(0, 3, (H, W))
photo = cv2.cvtColor(np.clip(scene, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

codes = dmquad.Locator()(photo)
assert codes, "no code found"                       # best first; weak finds off the label are ignored here
crop, _ = dmquad.rectify(photo, codes[0].corners, size=240, margin=0.12)
assert [r.text for r in zxingcpp.read_barcodes(crop)] == [TEXT], "the dewarped crop does not decode"

shown = photo.copy()
cv2.polylines(shown, [np.round(codes[0].corners).astype(np.int32)], True, (0, 200, 0), 3, cv2.LINE_AA)
for p in codes[0].corners:
    cv2.circle(shown, (int(round(p[0])), int(round(p[1]))), 6, (0, 140, 255), -1, cv2.LINE_AA)
panel = np.full((H, crop.shape[1] + 80, 3), 255, np.uint8)
y = (H - crop.shape[0]) // 2
panel[y:y + crop.shape[0], 40:40 + crop.shape[1]] = crop
cv2.putText(panel, "rectify(photo, corners)", (40, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "example.jpg"
cv2.imwrite(str(out), np.hstack([shown, panel]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out, f"{out.stat().st_size // 1024} KB", np.round(codes[0].corners).astype(int).tolist())
