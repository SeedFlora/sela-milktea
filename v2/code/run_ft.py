"""M10 (IndoBERT fine-tuning) dan M11 (IndoBERT + AspectGate)."""
import os, sys, math, time, random, gc
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModel
from common import prepare, f1, ASP, NAMES, MODELS, RES

DEV = 'cuda'
LEN, BATCH, EPOCHS = 128, 24, 5
PROMPTS = ['rasa kualitas produk', 'harga nilai promo', 'pelayanan pesanan antrean', 'tempat suasana']
PATH = str(MODELS / 'indobert-base-p2')
NA = len(ASP)


def meanpool(h, m):
    w = m.unsqueeze(-1).float()
    return (h * w).sum(1) / w.sum(1).clamp(min=1)


def encode(tok, texts, anchored):
    if not anchored:
        return tok(list(texts), padding=True, truncation=True, max_length=LEN, return_tensors='pt')
    suf, grp = [], []
    for i, ph in enumerate(PROMPTS, 1):
        ids = tok.encode(ph, add_special_tokens=False)
        suf += ids + [tok.sep_token_id]
        grp += [i] * len(ids) + [-1]
    raw = tok(list(texts), truncation=True, max_length=LEN)['input_ids']
    m = max(map(len, raw)) + len(suf)
    rows = []
    for ids in raw:
        n = len(ids); pad = m - n - len(suf)
        rows.append([ids + suf + [tok.pad_token_id] * pad, [1] * (n + len(suf)) + [0] * pad,
                     [0] * n + [1] * len(suf) + [0] * pad, [0] * n + grp + [-1] * pad])
    return dict(zip(['input_ids', 'attention_mask', 'token_type_ids', 'groups'],
                    torch.tensor(rows, dtype=torch.long).unbind(1)))


class Flat(nn.Module):
    anchored = False

    def __init__(self, d):
        super().__init__()
        self.head = nn.Sequential(nn.Dropout(.15), nn.Linear(d, NA * 3))
        self.register_buffer('cw', torch.ones(3))
        self.register_buffer('prior', torch.ones(3) / 3)
        self.weighted = False
        self.adjust = False

    def prepare(self, y, weighted):
        n = torch.bincount(y.flatten(), minlength=3).float().clamp(min=1)
        self.prior.copy_(n / n.sum())
        self.weighted = weighted
        if weighted:
            self.cw.copy_((n.sum() / (3 * n)).sqrt())

    def forward(self, h, mask, y=None, groups=None):
        z = self.head(meanpool(h, mask)).reshape(-1, NA, 3)
        if y is None:
            if self.adjust:
                z = z - .5 * torch.log(self.prior)
            return z.argmax(-1)
        return F.cross_entropy(z.flatten(0, 1), y.flatten(), weight=self.cw if self.weighted else None)


class AspectGate(nn.Module):
    anchored = True

    def __init__(self, d, hidden=192):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.q = nn.Parameter(torch.randn(NA, hidden) * .2)
        self.anchor = nn.Linear(d, hidden)
        self.gate = nn.Linear(3 * hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(.15)
        self.present = nn.Linear(hidden, 1)
        self.polarity = nn.Linear(hidden, 2)
        self.bias = nn.Parameter(torch.zeros(NA, 3))
        self.register_buffer('pw', torch.ones(NA))
        self.register_buffer('vw', torch.ones(2))
        self.register_buffer('prior', torch.ones(2) / 2)
        self.weighted = False
        self.adjust = False

    def prepare(self, y, weighted):
        pos = (y > 0).float()
        n1 = pos.sum(0).clamp(min=1); n0 = (1 - pos).sum(0).clamp(min=1)
        c = torch.stack([(y == 1).sum(), (y == 2).sum()]).float().clamp(min=1)
        self.prior.copy_(c / c.sum())
        self.weighted = weighted
        if weighted:
            self.pw.copy_((n0 / n1).sqrt().clamp(1, 3))
            self.vw.copy_((c.max() / c).sqrt().clamp(max=3))

    def forward(self, h, mask, y=None, groups=None):
        v = self.proj(h)
        q = self.q.unsqueeze(0).expand(len(v), -1, -1)
        w = (groups[:, None, :] == torch.arange(1, NA + 1, device=h.device)[None, :, None]).float()
        q = q + self.anchor((w / w.sum(-1, keepdim=True).clamp(min=1)) @ h)
        mk = (groups == 0).long()
        att = (q @ v.transpose(1, 2)) / math.sqrt(v.shape[-1])
        att = att.masked_fill(mk[:, None, :] == 0, float('-inf')).softmax(-1)
        local = att @ v
        glob = meanpool(v, mk).unsqueeze(1).expand_as(local)
        g = self.gate(torch.cat([local, glob, q], -1)).sigmoid()
        x = self.drop(self.norm(g * local + (1 - g) * glob + q))
        a = self.present(x).squeeze(-1) + self.bias[:, 0]
        z = self.polarity(x) + self.bias[:, 1:]
        if y is None:
            if self.adjust:
                z = z - .5 * torch.log(self.prior)
            return (a >= 0).long() * (1 + z.argmax(-1))
        pos = y > 0
        wt = torch.where(pos, self.pw, torch.ones_like(self.pw)) if self.weighted else torch.ones_like(a)
        pres = (F.binary_cross_entropy_with_logits(a, pos.float(), reduction='none') * wt).mean()
        pol = F.cross_entropy(z[pos], y[pos] - 1, weight=self.vw if self.weighted else None) if pos.any() else z.sum() * 0
        return pres + .6 * pol


def batches(tok, n, shuffle):
    ix = torch.randperm(n) if shuffle else torch.arange(n)
    for b in ix.split(BATCH):
        size = int(tok['attention_mask'][b].sum(1).max())
        yield b, {k: v[b, :size].to(DEV) for k, v in tok.items()}


def run_fold(model_id, variant, tr_text, tr_y, te_text, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tr_text, tr_y = list(tr_text), np.array(tr_y)
    if variant == 'ros':  # ulasan yang memuat label negatif digandakan tiga kali tambahan
        neg = np.where((tr_y == 2).any(1))[0]
        extra = np.tile(neg, 3)
        tr_text += [tr_text[i] for i in extra]
        tr_y = np.vstack([tr_y, tr_y[extra]])
    tok = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    enc = AutoModel.from_pretrained(PATH, local_files_only=True).to(DEV)
    head = (Flat if model_id == 10 else AspectGate)(enc.config.hidden_size).to(DEV)
    Y = torch.as_tensor(tr_y, dtype=torch.long, device=DEV)
    head.prepare(Y, variant == 'weight')
    data = encode(tok, tr_text, head.anchored)
    opt = torch.optim.AdamW([{'params': enc.parameters(), 'lr': 3e-5},
                             {'params': head.parameters(), 'lr': 8e-4}], weight_decay=.01)
    steps = EPOCHS * math.ceil(len(tr_text) / BATCH)
    warm = max(1, round(.1 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, (steps - s) / (steps - warm + 1)))
    scaler = torch.amp.GradScaler(DEV)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    enc.train(); head.train()
    for _ in range(EPOCHS):
        for b, inp in batches(data, len(tr_text), True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV, dtype=torch.float16):
                g = inp.pop('groups', None)
                loss = head(enc(**inp).last_hidden_state, inp['attention_mask'], Y[b.to(DEV)], g)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.)
            before = scaler.get_scale(); scaler.step(opt); scaler.update()
            if scaler.get_scale() >= before:
                sch.step()
    torch.cuda.synchronize(); fit_s = time.perf_counter() - t0
    enc.eval(); head.eval()
    test = encode(tok, te_text, head.anchored)

    def predict():
        out = []
        with torch.inference_mode():
            for b, inp in batches(test, len(te_text), False):
                g = inp.pop('groups', None)
                out.append(head(enc(**inp).last_hidden_state, inp['attention_mask'], groups=g).cpu().numpy())
        return np.vstack(out)
    predict()
    runs = []
    for _ in range(3):
        torch.cuda.synchronize(); t1 = time.perf_counter()
        p = predict()
        torch.cuda.synchronize(); runs.append((time.perf_counter() - t1) * 1000 / len(te_text))
    head.adjust = True
    p_adj = predict()
    del enc, head, opt
    gc.collect(); torch.cuda.empty_cache()
    return p, p_adj, fit_s, float(np.median(runs))


def main():
    d, _ = prepare()
    texts = d.teks.to_numpy(); y = d[ASP].to_numpy(); folds = d.fold.to_numpy()
    rows = []
    for mid in (10, 11):
        for variant in ('none', 'weight', 'ros'):
            pred = np.zeros_like(y); adj = np.zeros_like(y)
            for k in range(1, 6):
                tr, te = folds != k, folds == k
                p, pa, fit_s, inf = run_fold(mid, variant, texts[tr], y[tr], texts[te], 42 + k)
                pred[te] = p; adj[te] = pa
                for v, q in ((variant, p),) + ((('adjust', pa),) if variant == 'none' else ()):
                    rows.append(dict(model=NAMES[mid - 1], variant=v, fold=k, f1=f1(y[te], q),
                                     fit_s=fit_s, infer_ms=inf))
                print(NAMES[mid - 1], variant, k, 'F1=%.4f' % f1(y[te], p), 'fit %.1fs' % fit_s, flush=True)
            np.save(RES / f'pred_{mid:02}_{variant}.npy', pred)
            if variant == 'none':
                np.save(RES / f'pred_{mid:02}_adjust.npy', adj)
            pd.DataFrame(rows).to_csv(RES / 'runs_ft.csv', index=False)


if __name__ == '__main__':
    main()
