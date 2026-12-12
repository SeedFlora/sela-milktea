"""Two fine-tuned architectures and four fixed Transformer feature extractors."""
import math
import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModel
from transformers.utils import logging
logging.set_verbosity_error()

ENC = {6:'bert-base-multilingual-cased', 7:'xlm-roberta-base',
       8:'indolem/indobertweet-base-uncased', 9:'indobenchmark/indobert-base-p2'}
REV = {6:'3f076fdb1ab68d5b2880cb87a0886f315b8146f8',
       7:'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089',
       8:'32e28c05b47e33b6675d2670a1745c50a65e987a',
       9:'94b4e0a82081fa57f227fcc2024d1ea89b57ac1f'}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
LENGTH, BATCH, EPOCHS = 128, 24, 5

def load(idx):
    i = min(idx,9)
    t = AutoTokenizer.from_pretrained(ENC[i],revision=REV[i])
    m = AutoModel.from_pretrained(ENC[i],revision=REV[i])
    return t,m.to(DEVICE)

PROMPTS = ['rasa kualitas produk', 'harga nilai promo', 'pelayanan pesanan antrean',
           'tempat suasana', 'akses fasilitas parkir', 'kemasan pengiriman']

def encode(t,texts,anchored=False):
    if not anchored:
        return t(list(texts),padding=True,truncation=True,max_length=LENGTH,return_tensors='pt')
    suffix, groups = [], []
    for i,phrase in enumerate(PROMPTS,1):
        ids = t.encode(phrase,add_special_tokens=False)
        suffix.extend(ids+[t.sep_token_id])
        groups.extend([i]*len(ids)+[-1])
    raw = t(list(texts),truncation=True,max_length=LENGTH)['input_ids']
    m = max(map(len,raw))+len(suffix)
    rows = []
    for ids in raw:
        n = len(ids)
        pad = m-n-len(suffix)
        rows.append([ids+suffix+[t.pad_token_id]*pad,
                     [1]*(n+len(suffix))+[0]*pad,
                     [0]*n+[1]*len(suffix)+[0]*pad,
                     [0]*n+groups+[-1]*pad])
    return dict(zip(['input_ids','attention_mask','token_type_ids','groups'],
                    torch.tensor(rows,dtype=torch.long).unbind(1)))

def chunks(tok, shuffled=False):
    n = len(tok['input_ids'])
    indices = torch.randperm(n) if shuffled else torch.arange(n)
    for ix in indices.split(BATCH):
        size = int(tok['attention_mask'][ix].sum(1).max())
        yield ix, {k:v[ix,:size].to(DEVICE) for k,v in tok.items()}

def meanpool(h,mask):
    w = mask.unsqueeze(-1).float()
    return (h*w).sum(1) / w.sum(1).clamp(min=1)

@torch.inference_mode()
def features(pair,texts):
    tokenizer, encoder = pair
    encoder.eval()
    x = []
    for _,inp in chunks(encode(tokenizer,texts)):
        h = encoder(**inp).last_hidden_state
        x.append(meanpool(h,inp['attention_mask']).cpu().numpy())
    return np.vstack(x)

class Flat(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.head = nn.Sequential(nn.Dropout(.15),nn.Linear(d,30))

    def forward(self,h,mask,y=None,groups=None):
        z = self.head(meanpool(h,mask)).reshape(-1,6,5)
        if y is None:
            return z.argmax(-1)
        return F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-1)

class AspectGate(nn.Module):
    """Query attention, local/global gate and factorized aspect state distribution."""
    def __init__(self,d,hidden=192,anchored=True):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d,hidden),nn.GELU(),nn.LayerNorm(hidden))
        self.q = nn.Parameter(torch.randn(6,hidden)*.2)
        self.gate = nn.Linear(3*hidden,hidden)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(.15)
        self.present = nn.Linear(hidden,1)
        self.polarity = nn.Linear(hidden,4)
        self.bias = nn.Parameter(torch.zeros(6,5))
        self.anchored = anchored
        if anchored:
            self.anchor = nn.Linear(d,hidden)
        self.register_buffer('offset',torch.zeros(4))
        self.register_buffer('pos_weight',torch.ones(6))
        self.register_buffer('pol_weight',torch.ones(4))
        self.balanced = anchored and os.getenv('NO_BALANCE')!='1'
        self.adjust = anchored

    def set_training_priors(self,labels):
        """Count observed training cells only. No balancing at the review level."""
        count = torch.bincount(labels[labels>0],minlength=5)[1:].float()
        self.offset.copy_(.35*torch.log((count+1)/(count.sum()+4)))
        if self.balanced:
            def effective(n):
                return (1.-.999**n.float().clamp(min=1))/.001
            n0 = effective((labels==0).sum(0))
            n1 = effective((labels>0).sum(0))
            self.pos_weight.copy_((n0/n1).sqrt().clamp(1,3))
            e = effective(count)
            self.pol_weight.copy_((e.max()/e).pow(.35).clamp(max=3))

    def components(self,h,mask,groups=None):
        v = self.proj(h)
        q = self.q.unsqueeze(0).expand(len(v),-1,-1)
        if self.anchored:
            w = (groups[:,None,:]==torch.arange(1,7,device=h.device)[None,:,None]).float()
            anchors = (w/w.sum(-1,keepdim=True).clamp(min=1)) @ h
            q = q+self.anchor(anchors)
            mask = (groups==0).long()
        att = (q @ v.transpose(1,2))/math.sqrt(v.shape[-1])
        att = att.masked_fill(mask[:,None,:]==0,float('-inf')).softmax(-1)
        local = att @ v
        glob = meanpool(v,mask).unsqueeze(1).expand_as(local)
        g = self.gate(torch.cat([local,glob,q],dim=-1)).sigmoid()
        fused = self.drop(self.norm(g*local+(1-g)*glob+q))
        a = self.present(fused).squeeze(-1)+self.bias[:,0]
        z = self.polarity(fused)+self.bias[:,1:]
        return a,z,fused

    def forward(self,h,mask,y=None,groups=None):
        a,z,_ = self.components(h,mask,groups)
        if y is None:
            if self.adjust:
                z = z-self.offset
            return (a>=0).long()*(1+z.argmax(-1))
        valid, pos = y>=0, y>0
        if self.balanced:
            weights = torch.where(pos,self.pos_weight,1.)*valid
            error = F.binary_cross_entropy_with_logits(a,pos.float(),reduction='none')
            presence = (error*weights).sum()/weights.sum().clamp(min=1)
            polarity = F.cross_entropy(z[pos],y[pos]-1,weight=self.pol_weight) if pos.any() else z.sum()*0
        else:
            presence = F.binary_cross_entropy_with_logits(a[valid],pos[valid].float())
            polarity = F.cross_entropy(z[pos],y[pos]-1) if pos.any() else z.sum()*0
        return presence + .6*polarity

def head(idx, encoder):
    d = encoder.config.hidden_size
    if idx==10:
        return Flat(d).to(DEVICE)
    return AspectGate(d,anchored=os.getenv('ABLATE_BASE')!='1').to(DEVICE)

def finetune(idx,pair,texts,labels,model=None):
    tokenizer, encoder = pair
    if model is None:
        model = head(idx,encoder)
    encoder.train()
    model.train()
    tok = encode(tokenizer,texts,getattr(model,'anchored',False))
    labels = torch.as_tensor(labels,dtype=torch.long,device=DEVICE)
    if getattr(model,'anchored',False):
        model.set_training_priors(labels)
    opt = torch.optim.AdamW([{'params':encoder.parameters(),'lr':3e-5},
                             {'params':model.parameters(),'lr':8e-4}],weight_decay=.01)
    steps = EPOCHS*math.ceil(len(texts)/BATCH)
    warm = max(1,round(.1*steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(opt,lambda s:
                       min((s+1)/warm,(steps-s)/(steps-warm+1)))
    scaler = torch.amp.GradScaler(DEVICE,enabled=DEVICE=='cuda')
    for epoch in range(EPOCHS):
        for ix,inp in chunks(tok,True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE,enabled=DEVICE=='cuda',dtype=torch.float16):
                groups = inp.pop('groups',None)
                h = encoder(**inp).last_hidden_state
                loss = model(h,inp['attention_mask'],labels[ix],groups=groups)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters())+list(model.parameters()),1.)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()>=before:
                schedule.step()
    opt.zero_grad(set_to_none=True)
    return model

@torch.inference_mode()
def predict_net(pair,model,texts):
    tokenizer,encoder = pair
    encoder.eval()
    model.eval()
    out = []
    for _,inp in chunks(encode(tokenizer,texts,getattr(model,'anchored',False))):
        groups = inp.pop('groups',None)
        h = encoder(**inp).last_hidden_state
        out.append(model(h,inp['attention_mask'],groups=groups).cpu().numpy())
    return np.vstack(out)
