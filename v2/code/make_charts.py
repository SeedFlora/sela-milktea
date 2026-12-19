import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
from common import prepare, ASP, NAMES, ROOT, RES

PIC = Path(os.environ.get('SELA_CHARTS', str(RES / 'charts')))
PIC.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#222222',
    'axes.linewidth': 0.85,
    'font.size': 10,
})

DISPLAY = {
    'M01 TF-IDF + LR': 'TF-IDF + Logistic Regression',
    'M02 TF-IDF + SVM': 'TF-IDF + Linear SVM',
    'M03 TF-IDF + Ridge': 'TF-IDF + Ridge Classifier',
    'M04 TF-IDF + CNB': 'TF-IDF + Complement NB',
    'M05 TF-IDF + Extra Trees': 'TF-IDF + Extra Trees',
    'M06 mBERT + LR': 'mBERT + Logistic Regression',
    'M07 XLM-R + LR': 'XLM-R + Logistic Regression',
    'M08 IndoBERTweet + LR': 'IndoBERTweet + Logistic Regression',
    'M09 IndoBERT P2 + LR': 'IndoBERT P2 + Logistic Regression',
    'M10 IndoBERT P2 FT': 'Standard IndoBERT',
    'M11 IndoBERT P2 + AspectGate': 'IndoBERT P2 + AspectGate',
}

SHORT_DISPLAY = {
    'M01 TF-IDF + LR': 'TF-IDF + LR',
    'M02 TF-IDF + SVM': 'TF-IDF + Linear SVM',
    'M03 TF-IDF + Ridge': 'TF-IDF + Ridge',
    'M04 TF-IDF + CNB': 'TF-IDF + CNB',
    'M05 TF-IDF + Extra Trees': 'TF-IDF + Extra Trees',
    'M06 mBERT + LR': 'mBERT + LR',
    'M07 XLM-R + LR': 'XLM-R + LR',
    'M08 IndoBERTweet + LR': 'IndoBERTweet + LR',
    'M09 IndoBERT P2 + LR': 'IndoBERT P2 + LR',
    'M10 IndoBERT P2 FT': 'Standard IndoBERT',
    'M11 IndoBERT P2 + AspectGate': 'IndoBERT P2 + AspectGate',
}

fmt_id = lambda v, k=2: f'{v:.{k}f}'.replace('.', ',')
fmt_int = lambda n: f'{int(n):,}'.replace(',', '.')

d, stats = prepare()
runs = pd.concat([pd.read_csv(RES / 'runs_classic.csv'), pd.read_csv(RES / 'runs_ft.csv')])
best = pd.read_csv(RES / 'model_terbaik.csv').set_index('model').loc[NAMES].reset_index()
g = pd.read_csv(RES / 'ringkasan_model_variant.csv')

# 1. eda_distribusi_label.pdf
fig, ax = plt.subplots(figsize=(6.5, 3.6))
asp_labels = ['Rasa &\nproduk', 'Harga &\nnilai', 'Pelayanan', 'Tempat &\nsuasana']
x = np.arange(len(ASP))
w = 0.25
c_none = [stats['label'][a]['TIDAK_DISEBUT'] for a in ASP]
c_pos = [stats['label'][a]['POSITIF'] for a in ASP]
c_neg = [stats['label'][a]['NEGATIF'] for a in ASP]

b1 = ax.bar(x - w, c_none, w, label='Tidak disebut', color='#94a3b8')
b2 = ax.bar(x, c_pos, w, label='Positif', color='#116a5b')
b3 = ax.bar(x + w, c_neg, w, label='Negatif', color='#a84b17')

for bars in (b1, b2, b3):
    for b in bars:
        h = int(b.get_height())
        ax.text(b.get_x() + b.get_width() / 2, h + 16, fmt_int(h),
                ha='center', va='bottom', fontsize=8.3, color='#1e293b')

ax.set_xticks(x)
ax.set_xticklabels(asp_labels, fontsize=9.5)
ax.set_ylabel('Jumlah ulasan', fontsize=9.8)
ax.set_ylim(0, 1230)
ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: fmt_int(val)))
ax.yaxis.grid(True, color='#e2e8f0', linewidth=0.7)
ax.set_axisbelow(True)
ax.legend(ncol=3, frameon=False, loc='upper right', fontsize=9.2)
fig.tight_layout()
fig.savefig(PIC / 'eda_distribusi_label.pdf')
plt.close(fig)

# 2. eda_panjang.pdf
fig, ax = plt.subplots(figsize=(6.4, 3.3))
wc = d.teks.str.split().map(len)
wc_clip = wc[wc <= 100]
bins = np.arange(1, 102, 4)
ax.hist(wc_clip, bins=bins, color='#184a6c', edgecolor='white', linewidth=0.7)
ax.axvline(float(wc.median()), color='#a84b17', linestyle='--', linewidth=1.4,
           label=f'Median = {int(wc.median())} kata')
ax.axvline(float(wc.mean()), color='#116a5b', linestyle=':', linewidth=1.5,
           label=f'Rata-rata = {fmt_id(wc.mean(), 1)} kata')
ax.set_xlabel('Jumlah kata per ulasan (ulasan hingga 100 kata)', fontsize=9.5)
ax.set_ylabel('Jumlah ulasan', fontsize=9.5)
ax.yaxis.grid(True, color='#e2e8f0', linewidth=0.7)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper right', fontsize=9.2)
fig.tight_layout()
fig.savefig(PIC / 'eda_panjang.pdf')
plt.close(fig)

# 3. perbandingan_f1.pdf
fig, ax = plt.subplots(figsize=(6.8, 4.35))
y_pos = np.arange(len(best))
colors = []
for m in best['model']:
    if m.startswith(('M01', 'M02', 'M03', 'M04', 'M05')):
        colors.append('#184a6c')
    elif m.startswith(('M06', 'M07', 'M08', 'M09')):
        colors.append('#6c7a89')
    elif m.startswith('M10'):
        colors.append('#116a5b')
    else:
        colors.append('#a84b17')

bars = ax.barh(y_pos, best['f1'], height=0.64, color=colors)
ax.invert_yaxis()
ax.set_yticks(y_pos)
ylab = ax.set_yticklabels([DISPLAY[m] for m in best['model']], fontsize=9.2)
for t in ylab:
    t.set_fontstyle('italic')

for b, val in zip(bars, best['f1']):
    ax.text(val + 0.0028, b.get_y() + b.get_height() / 2, fmt_id(val, 4),
            va='center', ha='left', fontsize=8.5, color='#111111')

ax.set_xlim(0.75, 1.005)
ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: fmt_id(val, 2)))
ax.xaxis.grid(True, color='#e2e8f0', linewidth=0.7)
ax.set_axisbelow(True)
ax.set_xlabel(r'$\mathit{F1\ Score}$ (rata-rata lima $\mathit{fold}$ data uji)', fontsize=9.5)
fig.tight_layout()
fig.savefig(PIC / 'perbandingan_f1.pdf')
plt.close(fig)

# 4. perbandingan_fold.pdf
fig, ax = plt.subplots(figsize=(6.5, 3.6))
top4 = [
    ('M01 TF-IDF + LR', 'weight', '#60768b', 'o', '--'),
    ('M02 TF-IDF + SVM', 'weight', '#184a6c', 's', '--'),
    ('M10 IndoBERT P2 FT', 'adjust', '#116a5b', '^', '-'),
    ('M11 IndoBERT P2 + AspectGate', 'ros', '#a84b17', 'D', '-'),
]
folds = [1, 2, 3, 4, 5]
for m, v, col, mk, ls in top4:
    sub = runs[(runs.model == m) & (runs.variant == v)].sort_values('fold')
    ax.plot(folds, sub['f1'], marker=mk, linestyle=ls, color=col, linewidth=1.5,
            markersize=5.2, label=DISPLAY[m])

ax.set_xticks(folds)
xt = ax.set_xticklabels([f'Fold {k}' for k in folds], fontsize=9.3)
for t in xt:
    t.set_fontstyle('italic')
ax.set_ylabel('F1 Score', fontsize=9.6, fontstyle='italic')
ax.set_ylim(0.895, 0.968)
ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: fmt_id(val, 2)))
ax.grid(True, color='#e2e8f0', linewidth=0.7)
ax.set_axisbelow(True)
leg = ax.legend(ncol=2, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.02),
                fontsize=8.8, prop={'style': 'italic', 'size': 8.8})
fig.tight_layout()
fig.savefig(PIC / 'perbandingan_fold.pdf')
plt.close(fig)

# 5. perbandingan_ketimpangan.pdf
fig, ax = plt.subplots(figsize=(6.6, 3.65))
rep_models = ['M01 TF-IDF + LR', 'M02 TF-IDF + SVM', 'M05 TF-IDF + Extra Trees', 'M11 IndoBERT P2 + AspectGate']
rep_labels = ['TF-IDF + LR', 'TF-IDF + Linear SVM', 'TF-IDF + Extra Trees', 'IndoBERT P2 + AspectGate']
variants = [
    ('none', 'Tanpa', '#94a3b8'),
    ('weight', r'$\mathit{Class\ Weighting}$', '#184a6c'),
    ('ros', r'$\mathit{Random\ Oversampling}$', '#116a5b'),
    ('smote', r'$\mathit{SMOTE}$', '#a84b17'),
    ('adjust', r'Koreksi $\mathit{logit}$', '#6d4c93'),
]
xg = np.arange(len(rep_models))
bw = 0.165
for idx_m, m in enumerate(rep_models):
    sub = g[g.model == m].set_index('variant')
    avail = [(v, lbl, col) for v, lbl, col in variants if v in sub.index]
    offs = (np.arange(len(avail)) - (len(avail) - 1) / 2) * bw
    for off, (v, lbl, col) in zip(offs, avail):
        ax.bar(idx_m + off, sub.loc[v, 'f1'], bw * 0.94, color=col,
               label=lbl if idx_m == 0 or (v == 'adjust' and idx_m == 3) else '_nolegend_')

# Ensure clean ordered legend
handles_map = {}
for h, l in zip(*ax.get_legend_handles_labels()):
    handles_map[l] = h
ordered_labels = [lbl for _, lbl, _ in variants if lbl in handles_map]
ax.legend([handles_map[l] for l in ordered_labels], ordered_labels,
          ncol=3, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.02), fontsize=8.6)

ax.set_xticks(xg)
xt = ax.set_xticklabels(rep_labels, fontsize=9.1)
for t in xt:
    t.set_fontstyle('italic')
ax.set_ylabel('F1 Score', fontsize=9.6, fontstyle='italic')
ax.set_ylim(0.88, 0.965)
ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: fmt_id(val, 2)))
ax.yaxis.grid(True, color='#e2e8f0', linewidth=0.7)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(PIC / 'perbandingan_ketimpangan.pdf')
plt.close(fig)

# 6. waktu_vs_f1.pdf (zero overlaps + italicized method names + Indonesian commas)
fig, ax = plt.subplots(figsize=(6.8, 4.1))
offsets = {
    'M01 TF-IDF + LR':              (14, 15,  'left',  True),
    'M02 TF-IDF + SVM':             (8, -14,  'left',  True),
    'M03 TF-IDF + Ridge':           (10, -7,  'left',  False),
    'M04 TF-IDF + CNB':             (10, -3,  'left',  False),
    'M05 TF-IDF + Extra Trees':     (12, 8,   'left',  True),
    'M06 mBERT + LR':               (-9, -3,  'right', False),
    'M07 XLM-R + LR':               (-16, -13,'right', True),
    'M08 IndoBERTweet + LR':        (9, -5,   'left',  False),
    'M09 IndoBERT P2 + LR':         (-16, 11, 'right', True),
    'M10 IndoBERT P2 FT':           (-10, -3, 'right', False),
    'M11 IndoBERT P2 + AspectGate': (-10, 5,  'right', False),
}
for _, r in best.iterrows():
    m = r['model']
    if m.startswith(('M01', 'M02', 'M03', 'M04', 'M05')):
        col = '#184a6c'
    elif m.startswith(('M06', 'M07', 'M08', 'M09')):
        col = '#6c7a89'
    elif m.startswith('M10'):
        col = '#116a5b'
    else:
        col = '#a84b17'
    ax.scatter(r['infer_ms'], r['f1'], s=46, color=col, zorder=4)
    dx, dy, ha, arrow = offsets[m]
    ax.annotate(
        SHORT_DISPLAY[m],
        xy=(r['infer_ms'], r['f1']),
        xytext=(dx, dy),
        textcoords='offset points',
        ha=ha, va='center',
        fontsize=8.3, fontstyle='italic', color='#1e293b',
        arrowprops=dict(arrowstyle='-', color='#94a3b8', lw=0.7, shrinkA=0, shrinkB=4) if arrow else None,
    )

ax.set_xlim(-0.08, 3.25)
ax.set_ylim(0.79, 0.968)
ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: fmt_id(val, 1)))
ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: fmt_id(val, 2)))
ax.grid(True, color='#e2e8f0', linewidth=0.7)
ax.set_axisbelow(True)
ax.set_xlabel('Waktu prediksi per ulasan (milidetik)', fontsize=9.5)
ax.set_ylabel('F1 Score', fontsize=9.6, fontstyle='italic')
fig.tight_layout()
fig.savefig(PIC / 'waktu_vs_f1.pdf')
plt.close(fig)

# 7. error_anotasi.pdf
fig, ax = plt.subplots(figsize=(5.6, 3.3))
cats = ['Sepakat penuh\n(3 dari 3 sama, n = 376)', 'Beda pendapat\n(ada 2 dari 3 sama, n = 755)']
vals = [17 / 376 * 100, 119 / 755 * 100]
cnts = [17, 119]
bs = ax.bar([0, 1], vals, width=0.46, color=['#116a5b', '#a84b17'])
for b, v, c in zip(bs, vals, cnts):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.55,
            f'{fmt_id(v, 1)}%\n({c} ulasan)', ha='center', va='bottom', fontsize=8.8)
ax.set_xticks([0, 1])
ax.set_xticklabels(cats, fontsize=9.2)
ax.set_ylabel('Persentase ulasan salah (%)', fontsize=9.5)
ax.set_ylim(0, 21.0)
ax.set_yticks([0, 5, 10, 15, 20])
ax.yaxis.grid(True, color='#e2e8f0', linewidth=0.7)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(PIC / 'error_anotasi.pdf')
plt.close(fig)

print('OK: 7 charts regenerated in', PIC)
