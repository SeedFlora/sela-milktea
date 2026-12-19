"""Menyiapkan aset visual (font, gambar gelas, dan bundel ECharts/Three.js)
untuk Dashboard Web Sela v2 dengan verifikasi SHA-256."""
from hashlib import sha256
from pathlib import Path
import shutil, subprocess
from urllib.request import urlopen

SITE = Path(__file__).resolve().parent / 'site'
ASSETS = SITE / 'assets'
REPO_ROOT = Path(__file__).resolve().parents[2]
HOST = 'https://sela-aspectgate.vercel.app/assets/'

EXPECTED = {
    'dm-sans-latin-wght-normal.woff2': '9fea608a947e67020c33cad9a6fe3d60c54119dfb8cff87768a8117a15ed7543',
    'fraunces-latin-wght-normal.woff2': '7f9d191d999336d3b9790afa72e1358e50a13b06d4f289341e92a311967a80f9',
    'sela.glb': 'da599ea2d5a8fb258e837f145a66f194604414474851a0d81a272d4caba76dea',
    'sela.png': 'c1156549a04d4c1a037acd0e28127cf254b53b9eb4bf6739b9f98a1c85c4e672',
}


def patch_chart_js(target: Path):
    if not target.is_file():
        return
    txt = target.read_text(encoding='utf-8')
    txt = (txt.replace('min:.6,max:.8,interval:.05', 'min:.78,max:.97,interval:.05')
              .replace('min:s?.25:0', 'min:s?.1:0')
              .replace('micro-F1  ', 'F1-Score  '))
    target.write_text(txt, encoding='utf-8')


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, digest in EXPECTED.items():
        target = ASSETS / name
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(HOST + name, timeout=30) as resp:
            data = resp.read(4 * 1024 * 1024)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'SHA-256 tidak cocok untuk {name}')
        target.write_bytes(data)
        print('Unduh & verifikasi:', name)

    # Bangun atau salin bundel chart.js dan scene.js jika belum tersedia
    if not (ASSETS / 'chart.js').is_file() or not (ASSETS / 'scene.js').is_file():
        client_dir = REPO_ROOT / 'client'
        root_assets = REPO_ROOT / 'site' / 'assets'
        if client_dir.is_dir() and shutil.which('npm'):
            subprocess.run(['npm', 'ci', '--prefix', str(client_dir)], check=True)
            subprocess.run(['npm', 'run', 'build', '--prefix', str(client_dir)], check=True)
        for js_name in ('chart.js', 'scene.js'):
            if not (ASSETS / js_name).is_file() and (root_assets / js_name).is_file():
                shutil.copy2(root_assets / js_name, ASSETS / js_name)

    patch_chart_js(ASSETS / 'chart.js')
    print('Aset visual Dashboard Sela v2 siap di', ASSETS)


if __name__ == '__main__':
    main()
