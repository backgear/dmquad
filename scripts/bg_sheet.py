"""Contact sheet of generated frames, to look at before generating a set.  python scripts/bg_sheet.py OUT.png"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dmnn import synth

t = time.time()
cells = [synth.make_frame(s)[0] for s in range(24)]
print(f"{(time.time() - t) / 24 * 1000:.0f} ms/frame")
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, 24, 6)])[..., ::-1])
