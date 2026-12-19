"""Data sederhana: majority vote 2 dari 3, tanpa netral/campuran, empat aspek inti."""
import os, re, sys, unicodedata, json
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
CSV = os.environ.get('SELA_CSV', '/data/data_anotasi_gabungan.csv')
RES = Path(os.environ.get('SELA_RESULTS', str(ROOT / 'results')))
MODELS = Path(os.environ.get('SELA_MODELS_CACHE', '/app/hf_models'))
ASP = ['rasa_produk', 'harga_nilai', 'pelayanan', 'tempat_suasana']
LAB = ['TIDAK_DISEBUT', 'POSITIF', 'NEGATIF']
NAMES = ['M01 TF-IDF + LR', 'M02 TF-IDF + SVM', 'M03 TF-IDF + Ridge', 'M04 TF-IDF + CNB',
         'M05 TF-IDF + Extra Trees', 'M06 mBERT + LR', 'M07 XLM-R + LR',
         'M08 IndoBERTweet + LR', 'M09 IndoBERT P2 + LR', 'M10 IndoBERT P2 FT',
         'M11 IndoBERT P2 + AspectGate']
ENC = {6: 'bert-base-multilingual-cased', 7: 'xlm-roberta-base',
       8: 'indobertweet-base-uncased', 9: 'indobert-base-p2'}


def clean(s):
    s = unicodedata.normalize('NFKC', str(s))
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    return re.sub(r'\s+', ' ', s.casefold()).strip()


def majority(v):
    c = Counter(x for x in v if x)
    return next((k for k, n in c.items() if n >= 2), '')


def prepare():
    raw = pd.read_csv(CSV, keep_default_na=False, encoding='utf-8-sig')
    ids = [c[len('scope_'):] for c in raw.columns if c.startswith('scope_')]
    stats = {'total': len(raw)}
    sc = raw[[f'scope_{i}' for i in ids]].values
    ok = np.isin(sc, ['product_confirmed', 'shop_context_only']).sum(1) >= 2
    stats['in_scope'] = int(ok.sum())
    d = raw[ok][['review_id', 'teks_ulasan_asli']].reset_index(drop=True)
    votes = {a: raw.loc[ok, [f'{a}_{i}' for i in ids]].values for a in ASP}
    for a in ASP:
        d[a] = [majority(r) for r in votes[a]]
    # banyak aspek yang tidak bulat (bukan 3 suara sama)
    d['split'] = [sum(len({x for x in votes[a][k] if x}) > 1 or sum(1 for x in votes[a][k] if x) < 3
                      for a in ASP) for k in range(len(d))]
    d['teks'] = d.teks_ulasan_asli.map(clean)
    full = d[ASP].isin(LAB).all(axis=1) & (d.teks != '')
    stats['suara_lengkap_tanpa_netral'] = int(full.sum())
    d = d[full].copy()
    d['key'] = d.teks.map(lambda s: ' '.join(re.findall(r'\w+', s)) or s)
    d = d.drop_duplicates('key').reset_index(drop=True)
    stats['setelah_duplikat'] = len(d)
    # label minoritas: pasangan aspek-sentimen dengan kurang dari 20 ulasan dibuang
    removed = {}
    while True:
        rare = np.zeros(len(d), bool)
        for a in ASP:
            for lab in LAB[1:]:
                n = int((d[a] == lab).sum())
                if 0 < n < 20:
                    rare |= (d[a] == lab).to_numpy()
                    removed[f'{a}:{lab}'] = n
        if not rare.any():
            break
        d = d[~rare].reset_index(drop=True)
    stats['label_minoritas_dibuang'] = removed
    stats['akhir'] = len(d)
    for a in ASP:
        d[a] = d[a].map(LAB.index)
    y = d[ASP].to_numpy()
    tag = np.column_stack([(y == 1), (y == 2), (y > 0).any(1)]).astype(int)
    d['fold'] = 0
    kf = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (_, te) in enumerate(kf.split(np.zeros(len(y)), tag), 1):
        d.loc[te, 'fold'] = k
    stats['label'] = {a: {LAB[c]: int((y[:, j] == c).sum()) for c in range(3)} for j, a in enumerate(ASP)}
    return d, stats


def f1(y, p):
    tp = ((y == p) & (y > 0)).sum()
    return float(2 * tp / max(1, (p > 0).sum() + (y > 0).sum()))


if __name__ == '__main__':
    d, s = prepare()
    RES.mkdir(parents=True, exist_ok=True)
    (RES / 'data_stats.json').write_text(json.dumps(s, indent=1), encoding='utf8')
    d.drop(columns=['teks_ulasan_asli', 'teks', 'key']).to_csv(RES / 'folds_meta.csv', index=False)
    print(json.dumps(s, indent=1))
    print(d.groupby('fold').size().to_dict())

