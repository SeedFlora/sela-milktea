"""Refit model pemenang (IndoBERT P2 + AspectGate, Random Oversampling) pada 1.131 ulasan
untuk demonstrasi lokal Dashboard Sela v2, serta ekspor statistik agregat v2 ke JSON."""
import os, json, math, time, random
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np, pandas as pd, torch
from torch import nn
from transformers import AutoTokenizer, AutoModel
from common import prepare, clean, f1, ASP, LAB, NAMES, MODELS, ROOT, RES
from run_ft import AspectGate, encode, batches, PATH, DEV, BATCH, EPOCHS

CKPT = RES / 'checkpoint_v2'
SITE = ROOT / 'dashboard' / 'site'

PRETTY = {
    'M01 TF-IDF + LR': 'Logistic Regression',
    'M02 TF-IDF + SVM': 'Linear SVM',
    'M03 TF-IDF + Ridge': 'Ridge Classifier',
    'M04 TF-IDF + CNB': 'Complement Naive Bayes',
    'M05 TF-IDF + Extra Trees': 'Extra Trees',
    'M06 mBERT + LR': 'mBERT + LR',
    'M07 XLM-R + LR': 'XLM-R + LR',
    'M08 IndoBERTweet + LR': 'IndoBERTweet + LR',
    'M09 IndoBERT P2 + LR': 'IndoBERT P2 + LR',
    'M10 IndoBERT P2 FT': 'Standard IndoBERT',
    'M11 IndoBERT P2 + AspectGate': 'AspectGate',
}

VAR_LABEL = {
    'none': 'Tanpa penanganan',
    'weight': 'Class Weighting',
    'ros': 'Random Oversampling',
    'smote': 'SMOTE',
    'adjust': 'Koreksi logit',
}


def refit_winner(d):
    CKPT.mkdir(parents=True, exist_ok=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    tr_text = list(d.teks.to_numpy())
    tr_y = d[ASP].to_numpy().copy()
    # Random oversampling (identik dengan run_ft.py: ulasan negatif digandakan 3x tambahan)
    neg = np.where((tr_y == 2).any(1))[0]
    extra = np.tile(neg, 3)
    tr_text += [tr_text[i] for i in extra]
    tr_y = np.vstack([tr_y, tr_y[extra]])

    tok = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    enc = AutoModel.from_pretrained(PATH, local_files_only=True).to(DEV)
    head = AspectGate(enc.config.hidden_size).to(DEV)
    Y = torch.as_tensor(tr_y, dtype=torch.long, device=DEV)
    head.prepare(Y, False)
    data = encode(tok, tr_text, True)

    opt = torch.optim.AdamW([
        {'params': enc.parameters(), 'lr': 3e-5},
        {'params': head.parameters(), 'lr': 8e-4},
    ], weight_decay=.01)
    steps = EPOCHS * math.ceil(len(tr_text) / BATCH)
    warm = max(1, round(.1 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, (steps - s) / (steps - warm + 1)))
    scaler = torch.amp.GradScaler(DEV)

    t0 = time.perf_counter()
    enc.train(); head.train()
    for _ in range(EPOCHS):
        for b, inp in batches(data, len(tr_text), True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV, dtype=torch.float16):
                g = inp.pop('groups', None)
                loss = head(enc(**inp).last_hidden_state, inp['attention_mask'], Y[b.to(DEV)], g)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0)
            before = scaler.get_scale()
            scaler.step(opt); scaler.update()
            if scaler.get_scale() >= before:
                sch.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    enc.eval(); head.eval()

    torch.save({
        'encoder': enc.state_dict(),
        'head': head.state_dict(),
        'hidden_size': enc.config.hidden_size,
    }, CKPT / 'aspectgate_v2.pt')

    # Uji 5 kalimat rekaan untuk verifikasi konsistensi
    samples = [
        'Teh susu enak, harganya murah tapi kasirnya kurang ramah dan antreannya lama.',
        'Tempatnya nyaman dan bersih banget buat nongkrong, teh susunya juga mantap.',
        'Pelayanan kasir cepat dan ramah, harga terjangkau.',
        'Antreannya lama sekali dan pesanan saya salah dibuat.',
        'Rasa bobanya kenyal dan manisnya pas, tempat duduk adem.',
    ]
    demo_out = []
    with torch.inference_mode():
        inp = encode(tok, [clean(s) for s in samples], True)
        inp = {k: v.to(DEV) for k, v in inp.items()}
        g = inp.pop('groups')
        preds = head(enc(**inp).last_hidden_state, inp['attention_mask'], groups=g).cpu().numpy()
        for s, row in zip(samples, preds):
            pred_map = {a: LAB[int(v)] for a, v in zip(ASP, row)}
            demo_out.append({'text': s, 'predictions': pred_map})
            print('DEMO:', s, '->', pred_map)

    meta = {'fit_seconds': round(dt, 2), 'n_reviews': int(len(d)), 'samples': demo_out}
    (CKPT / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf8')
    print(f'Refit AspectGate selesai dalam {dt:.2f}s -> {CKPT}')


def export_aggregate(d):
    SITE.mkdir(parents=True, exist_ok=True)
    y = d[ASP].to_numpy()
    folds_arr = d.fold.to_numpy()
    runs = pd.concat([pd.read_csv(RES / 'runs_classic.csv'), pd.read_csv(RES / 'runs_ft.csv')])
    best_df = pd.read_csv(RES / 'model_terbaik.csv').set_index('model').loc[NAMES].reset_index()
    var_df = pd.read_csv(RES / 'ringkasan_model_variant.csv')
    ana = json.loads((RES / 'analisis.json').read_text(encoding='utf8'))

    summary = []
    folds_out = []
    aspects_out = []
    classes_out = []
    imbalance_out = []

    for idx_m, r in best_df.iterrows():
        m_code = r['model']
        m_name = PRETTY[m_code]
        v = r['variant']
        mid = idx_m + 1
        p = np.load(RES / f'pred_{mid:02}_{v}.npy')
        tp = int(((y == p) & (y > 0)).sum())
        fp = int((p > 0).sum() - tp)
        fn = int((y > 0).sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1_pool = 2 * tp / max(1, 2 * tp + fp + fn)
        exact = float((y == p).all(1).mean())

        summary.append({
            'model': m_name,
            'variant': VAR_LABEL[v],
            'f1': float(r['f1']),
            'f1_pool': float(f1_pool),
            'sd': float(r['sd']),
            'precision': float(prec),
            'recall': float(rec),
            'exact': exact,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'fit_s': float(r['fit_s']),
            'infer_ms': float(r['infer_ms']),
            'n': int(len(d)),
            'cells': int(y.size),
            'active_labels': int((y > 0).sum()),
        })

        sub_runs = runs[(runs.model == m_code) & (runs.variant == v)].sort_values('fold')
        for _, fr in sub_runs.iterrows():
            k = int(fr['fold'])
            mk = folds_arr == k
            folds_out.append({
                'model': m_name,
                'fold': k,
                'f1': float(fr['f1']),
                'n_test': int(mk.sum()),
            })

        for j, a in enumerate(ASP):
            yj, pj = y[:, j], p[:, j]
            tp_a = int(((yj == pj) & (yj > 0)).sum())
            fp_a = int((pj > 0).sum() - tp_a)
            fn_a = int((yj > 0).sum() - tp_a)
            f1_a = float(2 * tp_a / max(1, (pj > 0).sum() + (yj > 0).sum()))
            tp_det = int(((yj > 0) & (pj > 0)).sum())
            f1_det = float(2 * tp_det / max(1, int((pj > 0).sum()) + int((yj > 0).sum())))
            miss_a = int(((yj > 0) & (pj == 0)).sum())
            spur_a = int(((yj == 0) & (pj > 0)).sum())
            wrong_a = int(((yj > 0) & (pj > 0) & (yj != pj)).sum())
            aspects_out.append({
                'model': m_name,
                'aspect': a,
                'support': int((yj > 0).sum()),
                'f1_pair': f1_a,
                'f1_aspect': f1_det,
                'missed': miss_a,
                'spurious': spur_a,
                'wrong_polarity': wrong_a,
            })
            for c_idx in (1, 2):
                lbl = LAB[c_idx]
                sup_c = int((yj == c_idx).sum())
                pred_c = int((pj == c_idx).sum())
                tp_c = int(((yj == c_idx) & (pj == c_idx)).sum())
                f1_c = float(2 * tp_c / max(1, sup_c + pred_c)) if (sup_c + pred_c) > 0 else 0.0
                classes_out.append({
                    'model': m_name,
                    'aspect': a,
                    'label': lbl,
                    'support': sup_c,
                    'predicted': pred_c,
                    'tp': tp_c,
                    'f1': f1_c,
                })

    for m_code in NAMES:
        m_name = PRETTY[m_code]
        sub = var_df[var_df.model == m_code].set_index('variant')
        row_imb = {'model': m_name}
        for vk in ('none', 'weight', 'ros', 'smote', 'adjust'):
            row_imb[vk] = float(sub.loc[vk, 'f1']) if vk in sub.index else None
        imbalance_out.append(row_imb)

    payload = {
        'source': 'local',
        'winner': 'AspectGate',
        'summary': summary,
        'folds': folds_out,
        'aspects': aspects_out,
        'classes': classes_out,
        'imbalance': imbalance_out,
        'annotator_error': [
            {'group': 'Sepakat penuh (3/3 sama)', 'reviews': 376, 'error_reviews': 17, 'error_pct': 17 / 376 * 100},
            {'group': 'Beda pendapat (ada 2/3 sama)', 'reviews': 755, 'error_reviews': 119, 'error_pct': 119 / 755 * 100},
        ],
        'winner_errors': {'missed': ana['miss'], 'spurious': ana['false'], 'wrong_polarity': ana['wrong']},
    }
    (SITE / 'aggregate_v2.json').write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf8')
    print('Exported aggregate_v2.json')


if __name__ == '__main__':
    d, _ = prepare()
    if not (CKPT / 'aspectgate_v2.pt').is_file():
        refit_winner(d)
    export_aggregate(d)
