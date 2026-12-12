"""Train and use the eleven main Sela models on a local machine."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
MODELS = Path(os.environ.get('SELA_MODELS', ROOT / 'private' / 'models')).resolve()
os.environ.setdefault('HF_HOME', str(ROOT / 'private' / 'hf'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
# M11 is the paper's main configuration E, independent of ablation flags.
os.environ.update(ABLATE_BASE='0', NO_BALANCE='0')

from dataset import ASPECTS, LABELS
from models import NAMES, fit, infer

IDS = [name.split()[0] for name in NAMES]


def identify(code):
    if not isinstance(code, str) or code.upper() not in IDS:
        raise ValueError('Pilih model M01 hingga M11.')
    return IDS.index(code.upper()) + 1


def supported(i):
    return i <= 5 or all(importlib.util.find_spec(dep) for dep in
                         ('torch', 'transformers', 'safetensors', 'sentencepiece'))


def checkpoint(i):
    return MODELS / IDS[i - 1]


def ready(i):
    root = checkpoint(i)
    index = root / 'index.txt'
    if not index.is_file() or index.read_text().strip() != str(i):
        return False
    if i <= 9:
        return (root / 'model.joblib').is_file()
    return (root / 'encoder' / 'config.json').is_file() and (root / 'head.safetensors').is_file()


def catalog():
    return [dict(id=IDS[i-1], model=name, trained=ready(i), supported=supported(i))
            for i, name in enumerate(NAMES, 1)]


def train(choice, csv):
    csv = Path(csv).resolve()
    if not csv.is_file():
        raise ValueError('CSV tidak ditemukan. Periksa lokasi berkas dan opsi --csv.')
    selected = {'all': range(1, 12), 'classic': range(1, 6)}.get(choice.lower())
    if selected is None:
        selected = [identify(choice)]
    if not all(map(supported, selected)):
        raise ValueError('M06–M11 memerlukan layanan full atau dependensi lengkap requirements.txt.')
    with csv.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    MODELS.mkdir(parents=True, exist_ok=True)
    for i in selected:
        target = checkpoint(i)
        if target.exists():
            stamp = target / 'input.sha256'
            if ready(i) and stamp.is_file() and stamp.read_text().strip() == digest:
                print(f'{target.name} sudah tersedia untuk CSV ini.', flush=True)
                continue
            raise ValueError(f'{target.name} berbeda atau tidak lengkap. Pilih folder SELA_MODELS baru.')
        with tempfile.TemporaryDirectory(dir=MODELS, prefix='.train-') as stage:
            subprocess.run([sys.executable, str(ROOT / 'worker.py'), '--idx', str(i),
                            '--refit', '--csv', str(csv), '--private', stage], check=True)
            saved = Path(stage) / 'checkpoint'
            (saved / 'input.sha256').write_text(digest, encoding='ascii')
            saved.rename(target)
        print(f'{target.name} siap.', flush=True)


def load_checkpoint(i):
    """Load a trusted local refit. M06–M09 reuse their pinned base encoders."""
    if not supported(i):
        raise ValueError('Jalankan layanan full untuk model Transformer.')
    if not ready(i):
        raise ValueError(f'Latih {IDS[i-1]} dahulu dengan perintah train.')
    root = checkpoint(i)
    if i >= 6:
        import torch
        torch.set_num_threads(4)
    if i < 10:
        import joblib
        pair = None
        if i >= 6:
            from net import load
            pair = load(i)
        return joblib.load(root / 'model.joblib'), pair
    from net import DEVICE, head
    from transformers import AutoModel, AutoTokenizer
    from safetensors.torch import load_file
    tokenizer = AutoTokenizer.from_pretrained(root / 'encoder', local_files_only=True)
    encoder = AutoModel.from_pretrained(root / 'encoder', local_files_only=True).to(DEVICE)
    model = head(i, encoder)
    model.load_state_dict(load_file(root / 'head.safetensors'))
    return (None, model), (tokenizer, encoder)


def classify(i, fitted, pair, text):
    labels = infer(i, fitted, pair, [text])[0]
    return dict(model=NAMES[i-1], predictions={a: LABELS[v] for a, v in zip(ASPECTS, labels)})


_active = {}
_lock = Lock()


def predict(code, text):
    i = identify(code)
    if not isinstance(text, str) or not text.strip() or len(text) > 3000:
        raise ValueError('Masukkan ulasan sepanjang 1–3.000 karakter.')
    with _lock:
        if i not in _active:
            # Release the old encoder before allocating the next one.
            _active.clear()
            _active[i] = load_checkpoint(i)
        return classify(i, *_active[i], text.strip())


def demo():
    """In-memory plumbing check, with no research records or saved model."""
    import numpy as np
    samples = [('teh harum', 'teh hambar'), ('harga murah', 'harga mahal'),
               ('pelayanan cepat', 'pelayanan lambat'), ('tempat nyaman', 'tempat kotor'),
               ('parkir luas', 'parkir sempit'), ('kemasan rapi', 'kemasan bocor')]
    texts, labels = [], []
    for j, phrases in enumerate(samples):
        for k, phrase in enumerate(phrases, 1):
            for suffix in ('sekali', 'banget', 'hari ini'):
                texts.append(f'{phrase} {suffix}')
                row = [0] * len(ASPECTS)
                row[j] = k
                labels.append(row)
    fitted = fit(2, texts, np.array(labels), None, 42)
    return dict(kind='demo', data='sintetis', **classify(2, fitted, None, 'teh harum'))


class Handler(BaseHTTPRequestHandler):
    """Local interface only. No file browsing, CORS, training, or request logging."""

    def log_message(self, *args):
        pass

    def reply(self, status, data):
        html = isinstance(data, bytes)
        body = data if html else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', ('text/html' if html else 'application/json') + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy',
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # The user stopped a comparison while the model was running.

    def local(self):
        host = self.headers.get('Host', '').lower()
        port = self.server.server_port
        return host in (f'127.0.0.1:{port}', f'localhost:{port}') and (
            self.headers.get('Origin', 'http://' + host) == 'http://' + host)

    def do_GET(self):
        if not self.local():
            return self.reply(403, dict(error='Akses lokal saja.'))
        path = urlsplit(self.path).path
        if path == '/':
            return self.reply(200, (ROOT / 'local.html').read_bytes())
        if path == '/models':
            return self.reply(200, dict(models=catalog()))
        self.reply(404, dict(error='Alamat tidak ditemukan.'))

    def do_POST(self):
        if not self.local():
            return self.reply(403, dict(error='Akses lokal saja.'))
        if self.path != '/predict':
            return self.reply(404, dict(error='Alamat tidak ditemukan.'))
        if self.headers.get_content_type() != 'application/json':
            return self.reply(415, dict(error='Gunakan application/json.'))
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 40000:
                return self.reply(413, dict(error='Panjang permintaan tidak sesuai.'))
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError
        except (ValueError, RecursionError):
            return self.reply(400, dict(error='Format JSON tidak sesuai.'))
        try:
            result = predict(request.get('model'), request.get('text'))
        except ValueError as exc:
            return self.reply(400, dict(error=str(exc)))
        except Exception:
            return self.reply(500, dict(error='Gagal memuat atau menjalankan model. Cek berkas dan cache.'))
        self.reply(200, result)


def main():
    parser = argparse.ArgumentParser(description='Klasifikasi enam aspek ulasan teh susu.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='Lihat 11 model dan status pelatihannya.')
    commands.add_parser('demo', help='Coba M02 dengan data sintetis.')
    fit_cmd = commands.add_parser('train', help='Latih satu model, classic (M01–M05), atau all.')
    fit_cmd.add_argument('model')
    fit_cmd.add_argument('--csv', required=True)
    predict_cmd = commands.add_parser('predict', help='Prediksi satu ulasan.')
    predict_cmd.add_argument('model')
    predict_cmd.add_argument('text')
    serve = commands.add_parser('serve', help='Buka antarmuka lokal dan API.')
    serve.add_argument('--host', choices=('127.0.0.1', '0.0.0.0'), default='127.0.0.1')
    serve.add_argument('--port', type=int, default=8893)
    args = parser.parse_args()
    try:
        if args.command == 'list':
            for item in catalog():
                status = 'siap' if item['trained'] else 'perlu dilatih'
                print(f"{item['model']:36s} {status if item['supported'] else 'perlu layanan full'}")
        elif args.command == 'train':
            train(args.model, args.csv)
        elif args.command == 'serve':
            with ThreadingHTTPServer((args.host, args.port), Handler) as http:
                print(f'Buka http://127.0.0.1:{http.server_port}/', flush=True)
                http.serve_forever()
        else:
            result = demo() if args.command == 'demo' else predict(args.model, args.text)
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
