"""Local interactive viewer for multilabel results. Only live prediction needs ML packages."""

import argparse
import csv
import json
import os
from scripts.seed_results import snapshot
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


LOCK = threading.Lock()
ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
MIMES = {".html":"text/html", ".css":"text/css", ".js":"text/javascript",
         ".mjs":"text/javascript", ".json":"application/json", ".woff2":"font/woff2",
         ".glb":"model/gltf-binary", ".bin":"application/octet-stream",
         ".png":"image/png", ".svg":"image/svg+xml", ".txt":"text/plain"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, data, status=200, mime="application/json"):
        raw = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; "
                         "style-src 'self' 'unsafe-inline'; connect-src 'self' blob:; img-src 'self' data: blob:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(raw)

    def local_request(self):
        host = self.headers.get("Host", "")
        port = self.server.server_port
        return host in (f"127.0.0.1:{port}", f"localhost:{port}") and (
            self.headers.get("Origin") in (None, "http://" + host))

    def do_GET(self):
        if not self.local_request():
            return self.respond({}, 403)
        path = self.path.partition("?")[0]
        if path in ("/api/results", "/results"):
            try:
                data = snapshot(self.server.results)
            except (ValueError, OSError, csv.Error):
                return self.respond({"error":"Periksa tabel agregat pada folder hasil."},503)
            private = Path(os.environ.get("MILKTEA_PRIVATE", ROOT/"private"))
            def checkpoint(base):
                try:
                    return int((base/"checkpoint/index.txt").read_text())
                except (OSError, ValueError):
                    return 0
            winner = checkpoint(private)
            settings = ["winner"] if 1 <= winner <= 11 else []
            if settings and checkpoint(private/"unweighted") == 11:
                settings.extend(["semantic", "calibrated"])
            if settings and (winner == 11 or checkpoint(private/"proposed") == 11):
                settings.extend(["weighted", "adjusted"])
            if settings and (private/"space_j"/"checkpoint"/"head.safetensors").is_file():
                settings.append("augmented")
            return self.respond(dict(data, source="local", local=bool(settings), winner=winner, settings=settings))
        if path == "/":
            path = "/index.html"
        target = self.server.allowed.get(path)
        if target is None or not target.is_file():
            return self.respond({},404)
        return self.respond(target.read_bytes(),mime=MIMES[target.suffix])

    def do_POST(self):
        if not self.local_request():
            return self.respond({}, 403)
        if self.path != "/predict":
            return self.respond({}, 404)
        if self.headers.get_content_type() != "application/json":
            return self.respond({}, 415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32768:
                return self.respond({"error": "Panjang permintaan tidak sesuai."}, 413)
            payload = json.loads(self.rfile.read(size))
            review = payload.get("text")
            if not isinstance(review, str) or not 1 <= len(review.strip()) <= 3000:
                raise ValueError
        except (ValueError, AttributeError, RecursionError):
            return self.respond({"error": "Masukkan satu ulasan sepanjang 1–3.000 karakter."}, 400)
        try:
            with LOCK:
                from predict import predict
                output = predict(review.strip(),payload.get('setting','winner'))
                answer = {"model": str(output["model"]),
                          "predictions": {str(k): str(v) for k, v in output["predictions"].items()}}
        except Exception as exc:
            return self.respond({"error": f"Prediksi belum tersedia ({type(exc).__name__}). "
                                         'Periksa dependensi sesuai README dan jalankan python run.py --csv "lokasi.csv" --refit '
                                         "dengan lokasi berkas anotasi untuk menyiapkan model. "
                                         "Perbandingan hasil tetap dapat digunakan."}, 503)
        self.respond(answer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--port", type=int, default=8892)
    parser.add_argument("--open",action="store_true")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.results = args.results.resolve()
        server.allowed = {"/"+p.relative_to(SITE).as_posix():p for p in SITE.rglob("*")
                          if p.is_file() and p.suffix in MIMES and p.resolve().is_relative_to(SITE)}
        if args.open:
            import webbrowser
            webbrowser.open(f'http://127.0.0.1:{server.server_port}/')
        print(f"Buka http://127.0.0.1:{server.server_port}/ dalam peramban lokal.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
