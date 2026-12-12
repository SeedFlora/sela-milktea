"""Restore the dashboard's visual assets only. Uses the standard library."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ASSETS = Path(__file__).resolve().parents[1] / 'site' / 'assets'
HOST = 'https://sela-aspectgate.vercel.app/assets/'
EXPECTED = {
    'dm-sans-latin-wght-normal.woff2': '9fea608a947e67020c33cad9a6fe3d60c54119dfb8cff87768a8117a15ed7543',
    'fraunces-latin-wght-normal.woff2': '7f9d191d999336d3b9790afa72e1358e50a13b06d4f289341e92a311967a80f9',
    'sela.glb': 'da599ea2d5a8fb258e837f145a66f194604414474851a0d81a272d4caba76dea',
    'sela.png': 'c1156549a04d4c1a037acd0e28127cf254b53b9eb4bf6739b9f98a1c85c4e672',
}

def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, digest in EXPECTED.items():
        target = ASSETS / name
        if target.exists():
            if sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Existing custom asset preserved: {name}')
            continue
        with urlopen(HOST+name, timeout=30) as response:
            data = response.read(4*1024*1024)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'Unexpected asset content: {name}')
        target.write_bytes(data)
        print('Verified', name)

if __name__=='__main__':
    main()
