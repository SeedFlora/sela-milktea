"""M01-M09: TF-IDF dan frozen encoder, dengan metode penanganan ketimpangan."""
import os, sys, time, gc
from pathlib import Path
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import compute_sample_weight
from common import prepare, f1, ASP, NAMES, ENC, MODELS, RES

VARIANTS = ['none', 'weight', 'ros', 'smote']


def resample(X, y, mode, seed):
    rng = np.random.default_rng(seed)
    cnt = {c: int((y == c).sum()) for c in np.unique(y)}
    top = max(cnt.values())
    keep = [np.arange(len(y))]
    new_x, new_y = [], []
    for c, n in cnt.items():
        if n >= top:
            continue
        idx = np.where(y == c)[0]
        need = top - n
        if mode == 'ros':
            keep.append(rng.choice(idx, need))
        elif n >= 2:  # SMOTE
            k = min(5, n - 1)
            Xm = X[idx]
            nn = NearestNeighbors(n_neighbors=k + 1, metric='euclidean').fit(Xm)
            nb = nn.kneighbors(Xm, return_distance=False)[:, 1:]
            a = rng.integers(n, size=need)
            b = nb[a, rng.integers(k, size=need)]
            u = rng.random(need)
            if sparse.issparse(Xm):
                new_x.append(Xm[a] + sparse.diags(u) @ (Xm[b] - Xm[a]))
            else:
                new_x.append(Xm[a] + u[:, None] * (Xm[b] - Xm[a]))
            new_y.append(np.full(need, c))
        else:
            keep.append(rng.choice(idx, need))
    idx = np.concatenate(keep)
    Xo, yo = X[idx], y[idx]
    if new_x:
        Xo = sparse.vstack([Xo] + new_x).tocsr() if sparse.issparse(Xo) else np.vstack([Xo] + new_x)
        yo = np.concatenate([yo] + new_y)
    return Xo, yo


def make(i, w, seed):
    cw = 'balanced' if w else None
    if i == 1: return LogisticRegression(C=4, max_iter=600, class_weight=cw)
    if i == 2: return LinearSVC(C=1, class_weight=cw, random_state=seed)
    if i == 3: return RidgeClassifier(alpha=1, class_weight=cw)
    if i == 4: return ComplementNB(alpha=.3)
    if i == 5: return ExtraTreesClassifier(n_estimators=80, random_state=seed, n_jobs=4, class_weight=cw)
    return LogisticRegression(C=.02, max_iter=600, class_weight=cw)


def fit_aspects(i, variant, X, y, seed):
    out = []
    for j in range(y.shape[1]):
        t = y[:, j]
        Xt, tt = (X, t)
        if variant in ('ros', 'smote') and len(np.unique(t)) > 1:
            Xt, tt = resample(X, t, variant, seed + j)
        m = make(i, variant == 'weight', seed)
        if i == 4 and variant == 'weight':
            m.fit(Xt, tt, sample_weight=compute_sample_weight('balanced', tt))
        else:
            m.fit(Xt, tt)
        out.append(m)
    return out


def vectorizer():
    kw = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    return FeatureUnion([('w', TfidfVectorizer(**kw)),
                         ('c', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                                               min_df=2, sublinear_tf=True))])


def embeddings(i, texts):
    import torch
    from transformers import AutoTokenizer, AutoModel
    path = str(MODELS / ENC[i])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    enc = AutoModel.from_pretrained(path, local_files_only=True).to('cuda').eval()
    out = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for s in range(0, len(texts), 32):
            b = tok(list(texts[s:s + 32]), padding=True, truncation=True, max_length=128, return_tensors='pt').to('cuda')
            h = enc(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    del enc
    gc.collect(); torch.cuda.empty_cache()
    return np.vstack(out), sec / len(texts)


def main():
    d, _ = prepare()
    texts = d.teks.to_numpy()
    y = d[ASP].to_numpy()
    folds = d.fold.to_numpy()
    rows = []
    for i in range(1, 10):
        name = NAMES[i - 1]
        emb, per_row = (None, 0.)
        if i >= 6:
            emb, per_row = embeddings(i, texts)
        for variant in VARIANTS:
            pred = np.zeros_like(y)
            for k in range(1, 6):
                tr, te = folds != k, folds == k
                seed = 42 + k
                t0 = time.perf_counter()
                if i <= 5:
                    vec = vectorizer()
                    Xtr = vec.fit_transform(texts[tr])
                else:
                    sc = StandardScaler()
                    Xtr = sc.fit_transform(emb[tr])
                ms = fit_aspects(i, variant, Xtr, y[tr], seed)
                fit_s = time.perf_counter() - t0 + per_row * tr.sum()
                run = []
                for _ in range(3):
                    t1 = time.perf_counter()
                    Xte = vec.transform(texts[te]) if i <= 5 else sc.transform(emb[te])
                    p = np.column_stack([m.predict(Xte) for m in ms])
                    run.append((time.perf_counter() - t1) * 1000 / te.sum() + per_row * 1000)
                pred[te] = p
                rows.append(dict(model=name, variant=variant, fold=k, f1=f1(y[te], p),
                                 fit_s=fit_s, infer_ms=float(np.median(run))))
            np.save(RES / f'pred_{i:02}_{variant}.npy', pred)
            print(name, variant, 'F1=%.4f' % f1(y, pred), flush=True)
            pd.DataFrame(rows).to_csv(RES / 'runs_classic.csv', index=False)


if __name__ == '__main__':
    main()
