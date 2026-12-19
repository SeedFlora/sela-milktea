"""Server lokal Dashboard Sela v2 (IndoBERT P2 + AspectGate, 4 aspek inti)."""
import argparse, json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

ROOT = Path(__file__).resolve().parents[1]
SITE = Path(__file__).resolve().parent / 'site'
sys.path.insert(0, str(ROOT / 'code'))

MIMES = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.mjs': 'text/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.woff2': 'font/woff2',
    '.glb': 'model/gltf-binary',
    '.png': 'image/png',
    '.svg': 'image/svg+xml',
    '.txt': 'text/plain; charset=utf-8',
}

LOCK = threading.Lock()
_ENGINE = None


def load_engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    import torch
    from transformers import AutoTokenizer, AutoModel
    from common import clean, ASP, LAB, RES
    from run_ft import AspectGate, encode, PATH
    ckpt_file = RES / 'checkpoint_v2' / 'aspectgate_v2.pt'
    if not ckpt_file.is_file():
        raise FileNotFoundError(str(ckpt_file))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(ckpt_file, map_location=dev, weights_only=True)
    tok = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    enc = AutoModel.from_pretrained(PATH, local_files_only=True).to(dev)
    head = AspectGate(ckpt['hidden_size']).to(dev)
    enc.load_state_dict(ckpt['encoder'])
    head.load_state_dict(ckpt['head'])
    enc.eval(); head.eval()

    def predict_one(text: str):
        with torch.inference_mode():
            inp = encode(tok, [clean(text)], True)
            inp = {k: v.to(dev) for k, v in inp.items()}
            g = inp.pop('groups')
            pred = head(enc(**inp).last_hidden_state, inp['attention_mask'], groups=g)[0].cpu().tolist()
        return {a: LAB[int(v)] for a, v in zip(ASP, pred)}

    _ENGINE = predict_one
    return _ENGINE


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, data, status=200, mime='application/json; charset=utf-8'):
        raw = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = self.path.partition('?')[0]
        if path == '/health':
            return self.respond({'ok': True, 'model': 'IndoBERT P2 + AspectGate'})
        if path in ('/api/results', '/results'):
            return self.respond((SITE / 'aggregate_v2.json').read_bytes())
        target = self.server.allowed.get('/index.html' if path == '/' else path)
        if target is None or not target.is_file():
            return self.respond({'error': 'Not found'}, 404)
        self.respond(target.read_bytes(), mime=MIMES[target.suffix])

    def do_POST(self):
        if self.path != '/predict':
            return self.respond({'error': 'Not found'}, 404)
        try:
            size = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(size))
            text = str(body.get('text', '')).strip()
            if not 1 <= len(text) <= 3000:
                raise ValueError
        except Exception:
            return self.respond({'error': 'Masukkan satu ulasan sepanjang 1–3.000 karakter.'}, 400)
        try:
            with LOCK:
                fn = load_engine()
                preds = fn(text)
        except FileNotFoundError:
            return self.respond({
                'error': 'Bobot lokal AspectGate belum disiapkan. Jalankan python v2/code/refit_and_export_dashboard.py terlebih dahulu. Grafik perbandingan 11 model tetap dapat digunakan.'
            }, 503)
        except Exception as exc:
            return self.respond({'error': f'Gagal menjalankan inferensi lokal ({type(exc).__name__}).'}, 503)
        self.respond({'model': 'IndoBERT P2 + AspectGate', 'predictions': preds})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8897)
    args = parser.parse_args()
    allowed = {'/' + p.relative_to(SITE).as_posix(): p.resolve()
               for p in SITE.rglob('*') if p.is_file() and p.suffix in MIMES}
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.allowed = allowed
        print(f'Sela v2 aktif di http://{args.host}:{args.port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
