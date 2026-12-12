"""Consensus labels, partial-label masks and iterative multilabel cross-validation."""
from collections import Counter
import re
import unicodedata
import numpy as np
import pandas as pd

ASPECTS = ['rasa_produk', 'harga_nilai', 'pelayanan', 'tempat_suasana',
           'akses_fasilitas', 'kemasan_pengiriman']
LABELS = ['TIDAK_DISEBUT', 'POSITIF', 'NEGATIF', 'NETRAL', 'CAMPURAN']
SCOPE = ['product_confirmed','shop_context_only','out_of_scope','uncertain']

def majority(x):
    votes = Counter(v for v in x if v)
    return next((v for v, n in votes.items() if n >= 2), '')

def normalize(s):
    s = unicodedata.normalize('NFKC', s).casefold()
    return ' '.join(re.findall(r'\w+',s)) or ' '.join(s.split())

def read_raw(path):
    raw = pd.read_csv(path, keep_default_na=False, encoding='utf-8-sig')
    ids = [c[len('scope_'):] for c in raw.columns if c.startswith('scope_')]
    if len(ids) != 3 or not raw.review_id.is_unique or (raw.review_id == '').any():
        raise ValueError('Require three annotators and unique review IDs.')
    if not set(raw.fase) <= {'PILOT', 'UTAMA'}:
        raise ValueError('Unrecognized phase')
    votes = np.stack([raw[[f'{a}_{i}' for i in ids]].values for a in ['scope']+ASPECTS],axis=1)
    if not set(votes[:,0].flat) <= set(SCOPE+['']) or not set(votes[:,1:].flat) <= set(LABELS+['']):
        raise ValueError('Unrecognized label')
    return raw, votes

def prepare(path):
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    raw,votes = read_raw(path)
    data = raw[['review_id','fase','teks_ulasan_asli']].copy()
    data['scope'] = [majority(v) for v in votes[:,0]]
    # An annotation marked uncertain or out of scope cannot cast an aspect vote.
    valid = np.isin(votes[:,0],SCOPE[:2])
    for j,a in enumerate(ASPECTS):
        data[a] = [LABELS.index(label) if (label:=majority(row)) else -1
                   for row in np.where(valid,votes[:,j+1],'')]
    data['key'] = data.teks_ulasan_asli.map(normalize)
    data['status'] = 'used'
    data.loc[~data.scope.isin(SCOPE[:2]),'status'] = 'scope'
    data.loc[data.fase=='PILOT','status'] = 'pilot'
    data.loc[(data.status=='used') & ((data[ASPECTS]<0).all(axis=1) | (data.key=='')),'status'] = 'empty'
    used = data.status=='used'
    data.loc[used & data.loc[used,'key'].duplicated(keep='first').reindex(data.index,fill_value=False),'status']='duplicate'
    out = data.loc[data.status=='used'].copy().reset_index(drop=True)
    y = out[ASPECTS].to_numpy()
    binary = np.column_stack([((y[:,:,None]==np.arange(1,5)).reshape(len(y),24)), y>0, y<0,
                              out.scope.eq(SCOPE[0]).values]).astype(int)
    folds = MultilabelStratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    out['fold'] = 0
    for k,(_,test) in enumerate(folds.split(np.zeros(len(y)), binary),1):
        out.loc[test,'fold']=k
    assert out.key.is_unique and (out.fold>0).all()
    return out, data
