#!/usr/bin/env python3
"""Static server for the DiceTracker demo.

Sends COOP/COEP/CORP so the page is cross-origin isolated (SharedArrayBuffer -> multi-threaded
onnxruntime-web WASM), with correct MIME types and no caching of the model/JS while iterating.

    python3 web/serve.py [port]        # http://127.0.0.1:8791/
"""
import json
import sys
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TELEMETRY = ROOT / "telemetry" / "telemetry.jsonl"


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".mjs": "text/javascript",
                      ".js": "text/javascript", ".onnx": "application/octet-stream", ".glb": "model/gltf-binary",
                      ".json": "application/json"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *a):
        pass

    def do_POST(self):
        """Telemetry sink: the demo posts a small JSON status every few seconds.  Appended as JSON lines to
        web/telemetry/telemetry.jsonl with a server timestamp.  No IP address is stored; body and file size are capped."""
        if not self.path.split("?")[0].endswith("/telemetry"):
            self.send_error(404); return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 8192:
                raise ValueError("size")
            rec = json.loads(self.rfile.read(n))
            if not isinstance(rec, dict):
                raise ValueError("shape")
            rec["t"] = round(time.time(), 1)
            TELEMETRY.parent.mkdir(exist_ok=True)
            if not TELEMETRY.exists() or TELEMETRY.stat().st_size < 50_000_000:
                with open(TELEMETRY, "a") as f:
                    f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            self.send_response(204)
        except Exception:
            self.send_response(400)
        self.end_headers()

    def do_GET(self):
        if "/telemetry" in self.path:      # the log itself is not served
            self.send_error(404); return
        super().do_GET()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8791
    srv = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(ROOT)))
    print(f"serving {ROOT} on http://127.0.0.1:{port}/", flush=True)
    srv.serve_forever()
