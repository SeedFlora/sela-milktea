import numpy as np, pandas as pd, json
from common import prepare, ASP, LAB, NAMES, RES

d, stats = prepare()
y = d[ASP].to_numpy()
runs = pd.concat([pd.read_csv(RES / 'runs_classic.csv'), pd.read_csv(RES / 'runs_ft.csv')])
g = runs.groupby(['model', 'variant']).agg(f1=('f1', 'mean'), sd=('f1', 'std'),
                                           fit_s=('fit_s', 'mean'), infer_ms=('infer_ms', 'mean')).reset_index()
g.to_csv(RES / 'ringkasan_model_variant.csv', index=False)
num = lambda v, k=4: f'{v:.{k}f}'.replace('.', ',')
names = {'none': 'Tanpa', 'weight': 'Bobot', 'ros': 'Oversampling', 'smote': 'SMOTE', 'adjust': 'Koreksi logit'}
order = ['none', 'weight', 'ros', 'smote', 'adjust']

best = g.loc[g.groupby('model').f1.idxmax()].set_index('model').loc[NAMES].reset_index()
best.to_csv(RES / 'model_terbaik.csv', index=False)
print(best.round(4).to_string(index=False))
overall = best.loc[best.f1.idxmax()]
print('PEMENANG', overall.model, overall.variant, round(overall.f1, 4))

rows = []
for _, r in best.iterrows():
    rows.append(' & '.join([r.model, names[r.variant], num(r.f1), num(r.sd), num(r.fit_s, 2), num(r.infer_ms, 3)]) + r'\\')
(RES / 'tab_model.tex').write_text('\n'.join(rows) + '\n', encoding='utf8')

rows = []
for m in NAMES:
    cells = []
    sub = g[g.model == m].set_index('variant')
    top = sub.f1.max()
    for v in order:
        if v in sub.index:
            s = num(sub.f1[v])
            cells.append(r'\textbf{' + s + '}' if sub.f1[v] == top else s)
        else:
            cells.append('--')
    rows.append(' & '.join([m] + cells) + r'\\')
(RES / 'tab_ketimpangan.tex').write_text('\n'.join(rows) + '\n', encoding='utf8')
avg = g.groupby('variant').f1.mean()
print('rata-rata per metode:\n', avg.round(4).to_string())

# analisis error pada model terbaik
tag = {'none': 'none', 'weight': 'weight', 'ros': 'ros', 'smote': 'smote', 'adjust': 'adjust'}
idx = NAMES.index(overall.model) + 1
p = np.load(RES / f'pred_{idx:02}_{overall.variant}.npy')
miss = (y > 0) & (p == 0)
false = (y == 0) & (p > 0)
wrong = (y > 0) & (p > 0) & (p != y)
tot = miss.sum() + false.sum() + wrong.sum()
print('error', dict(terlewat=int(miss.sum()), salah_deteksi=int(false.sum()), salah_polaritas=int(wrong.sum())), 'dari', int((y > 0).sum()), 'label')
err_rev = (miss | false | wrong).any(1)
split = d.split.to_numpy()
tabs = []
for name, mk in [('Semua anotator sepakat penuh (3 suara sama) pada keempat aspek', split == 0),
                 ('Ada aspek dengan hanya 2 dari 3 suara sama', split > 0)]:
    tabs.append((name, int(mk.sum()), int(err_rev[mk].sum()), float(err_rev[mk].mean())))
    print(tabs[-1])
# per aspek
asp_rows = []
for j, a in enumerate(ASP):
    asp_rows.append((a, int((y[:, j] > 0).sum()), int(miss[:, j].sum()), int(false[:, j].sum()), int(wrong[:, j].sum())))
print(asp_rows)
nam = {'rasa_produk': 'Rasa dan produk', 'harga_nilai': 'Harga dan nilai', 'pelayanan': 'Pelayanan', 'tempat_suasana': 'Tempat dan suasana'}
(RES / 'tab_error_aspek.tex').write_text('\n'.join(
    ' & '.join([nam[a], str(n), str(m), str(f), str(w)]) + r'\\' for a, n, m, f, w in asp_rows) + '\n', encoding='utf8')
(RES / 'tab_error_anotasi.tex').write_text('\n'.join(
    ' & '.join([n, f'{t:,}'.replace(',', '.'), str(e), num(r * 100, 1) + r'\%']) + r'\\' for n, t, e, r in tabs) + '\n', encoding='utf8')
# kasus (privat)
cases = d[err_rev].copy()
cases['gold'] = [' '.join(f'{a[:5]}={LAB[v][:3]}' for a, v in zip(ASP, r)) for r in y[err_rev]]
cases['pred'] = [' '.join(f'{a[:5]}={LAB[v][:3]}' for a, v in zip(ASP, r)) for r in p[err_rev]]
cases[['split', 'teks', 'gold', 'pred']].to_csv(RES / 'kasus_error_privat.csv', index=False)
json.dump(dict(winner=overall.model, variant=overall.variant, f1=float(overall.f1), tabs=tabs, asp=asp_rows,
               miss=int(miss.sum()), false=int(false.sum()), wrong=int(wrong.sum()),
               labels=int((y > 0).sum()), avg=avg.to_dict()), open(RES / 'analisis.json', 'w'), indent=1)
