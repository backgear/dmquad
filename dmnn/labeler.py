"""Local web tool for hand-labelling code corners on the eval photos.

    python -m dmnn.labeler EVAL_DIR [--port 8765]

Serves EVAL_DIR/photos/* and a one-page editor on 127.0.0.1.  Labels live in
EVAL_DIR/labels.json, keyed by photo name, in native photo pixels, so every
crop's expected result can be derived by geometry (see PLAN.md, Eval).  The
previous file is kept as labels.json.bak on every save.

Corner order is fixed by the code's own frame: click the corners of the
canonical upright symbol, where the solid L runs along the LEFT and BOTTOM
edges: 1 = top-left, 2 = top-right, 3 = bottom-right, 4 = bottom-left (the
L's vertex).  The code may be rotated or skewed in the photo; "left" and
"bottom" mean the L's edges, not the screen's.
"""
import argparse
import json
import os
import re
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HTML = Path(__file__).with_name("labeler.html")
PHOTO_RE = re.compile(r"^[\w.\-]+\.(jpg|jpeg|png)$", re.I)


def make_handler(eval_dir: Path):
    photos = eval_dir / "photos"
    labels = eval_dir / "labels.json"

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/photos":
                names = sorted(p.name for p in photos.iterdir() if PHOTO_RE.match(p.name))
                self._send(200, json.dumps(names))
            elif path == "/api/crops":
                f = eval_dir / "crops.json"
                self._send(200, f.read_bytes() if f.exists() else "{}")
            elif path == "/api/labels":
                self._send(200, labels.read_bytes() if labels.exists() else "{}")
            elif path.startswith("/photos/"):
                name = path[len("/photos/"):]
                if not PHOTO_RE.match(name) or not (photos / name).is_file():
                    return self._send(404, "{}")
                ctype = "image/png" if name.lower().endswith("png") else "image/jpeg"
                self._send(200, (photos / name).read_bytes(), ctype)
            else:
                self._send(404, "{}")

        def do_POST(self):
            if self.path != "/api/labels":
                return self._send(404, "{}")
            n = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(n))
                assert isinstance(data, dict)
            except Exception:
                return self._send(400, '{"error": "bad json"}')
            if labels.exists():
                (eval_dir / "labels.json.bak").write_bytes(labels.read_bytes())
            fd, tmp = tempfile.mkstemp(dir=eval_dir, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, labels)       # atomic: never a half-written file
            self._send(200, '{"ok": true}')

        def log_message(self, *a):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.eval_dir))
    print(f"labeler: http://127.0.0.1:{a.port}/  (labels: {a.eval_dir}/labels.json)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
