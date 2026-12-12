"""Exploratory AspectGate training. Reuses the locked outer folds. No test label in fitting."""
import argparse, gc, hashlib, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from dataset import prepare,ASPECTS
from net import AspectGate,DEVICE,encode,chunks,load,finetune

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'private'/'extensions'

def contrast(x,y,temp=.12):
    # The same polarity across aspects is a positive, double weight within one aspect.
    row,a=torch.where(y>0)
    target=y[row,a]
    x=F.normalize(x[row,a].float(),dim=-1)
    sim=(x@x.T)/temp
    diag=torch.eye(len(x),device=x.device,dtype=torch.bool)
    pos=(target[:,None]==target[None,:]) & ~diag
    w=pos.float()*(1.+(a[:,None]==a[None,:]).float())
    p=F.log_softmax(sim.masked_fill(diag,-1e4),dim=1)
    den=w.sum(1)
    return -(p*w).sum(1).div(den.clamp(min=1)).sum()/(den>0).sum().clamp(min=1)

def asymmetric(a,y):
    # Shift and downweight only the abundant 'not mentioned' state.
    a=a.float()
    neg=(a.sigmoid()-.03).clamp(0,1.-1e-6)
    l=torch.where(y>0,F.softplus(-a),-neg.square()*torch.log1p(-neg))
    return (l*(y>=0)).sum()/(y>=0).sum().clamp(min=1)

class Extended(AspectGate):
    def __init__(self,d,con,asl):
        super().__init__(d,anchored=True)
        self.balanced=False
        self.con,self.asl=con,asl

    def forward(self,h,mask,y=None,groups=None):
        a,z,x=self.components(h,mask,groups)
        if y is None:
            return (a>=0).long()*(1+(z-self.offset).argmax(-1))
        valid,positive=y>=0,y>0
        if self.asl:
            presence=asymmetric(a,y)
        else:
            presence=F.binary_cross_entropy_with_logits(a[valid],positive[valid].float())
        polarity=F.cross_entropy(z[positive],y[positive]-1) if positive.any() else z.sum()*0.
        loss=presence+.6*polarity
        if self.con:
            with torch.autocast(DEVICE,enabled=False):
                loss=loss+.08*contrast(x,y)
        return loss

@torch.inference_mode()
def extract(pair,model,texts):
    tokenizer,encoder=pair
    encoder.eval()
    model.eval()
    outs=[]
    for _,inp in chunks(encode(tokenizer,texts,True)):
        groups=inp.pop('groups')
        h=encoder(**inp).last_hidden_state
        a,z,x=model.components(h,inp['attention_mask'],groups)
        outs.append((a.cpu(),z.cpu(),F.normalize(x,dim=-1).cpu()))
    return tuple(torch.cat(part) for part in zip(*outs))

def prototypes(x,y):
    # Shrink sparse aspect/polarity centroids towards a shared polarity centroid.
    w=(torch.as_tensor(y)[:,:,None]==torch.arange(1,5)).float()
    local=torch.einsum('nad,nac->acd',x,w)
    shared=local.sum(0)/w.sum((0,1)).clamp(min=1)[:,None]
    return F.normalize(local+5.*shared[None],dim=-1)

def inner(y,train,k):
    yy=y[train]
    tags=np.column_stack([(yy[:,:,None]==np.arange(1,5)).reshape(len(yy),-1),yy>0,yy<0])
    cv=MultilabelStratifiedKFold(n_splits=4,shuffle=True,random_state=800+k)
    it,iv=next(cv.split(np.zeros(len(yy)),tags.astype(int)))
    return train[it],train[iv]

def run(csv,conditions):
    torch.set_num_threads(4)
    df,_=prepare(csv)
    x=df.teks_ulasan_asli.to_numpy()
    y=df[ASPECTS].to_numpy()
    folds=df.fold.to_numpy()
    OUT.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256(Path(csv).read_bytes()).hexdigest()
    for spec in conditions:
        assert spec in ['F','G','J','FG','FI','CI','C','L'],spec
        for k in range(1,6):
            file=OUT/f'{spec}{k}.npz'
            if file.exists():
                with np.load(file) as old:
                    assert old['sha'].item()==fingerprint
                print('reuse',spec,k,flush=True)
                continue
            train,test=np.where(folds!=k)[0],np.where(folds==k)[0]
            if spec.endswith('I'):
                train,test=inner(y,train,k)
                assert np.all(folds[test]!=k)
            assert not np.intersect1d(train,test).size and (folds[train]!=k).all()
            tx,ty=x[train],y[train].copy()
            nplus=0
            if spec=='J':
                from augment import augment
                tx,ty=augment(tx,ty,42+k)
                nplus=len(tx)-len(train)
            if spec=='L':
                from review_data import fill_training
                ty,nplus=fill_training(df.review_id.to_numpy()[train],ty)
            pair=load(11)
            np.random.seed(42+k)
            torch.manual_seed(42+k)
            head=Extended(pair[1].config.hidden_size,spec in ['F','FI','J','FG','L'],spec in ['G','FG']).to(DEVICE)
            start=time.perf_counter()
            model=finetune(11,pair,tx,ty,model=head)
            if DEVICE=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            _,_,x0=extract(pair,model,x[train])
            centers=prototypes(x0,ty[:len(train)])
            a,z,xt=extract(pair,model,x[test])
            cosine=torch.einsum('nad,acd->nac',xt,centers)
            offset=model.offset.cpu().detach().numpy()
            np.savez_compressed(file,sha=fingerprint,train=train,test=test,a=a.numpy(),z=z.numpy(),
                cos=cosine.numpy(),offset=offset,seconds=elapsed,extra=nplus)
            print(spec,k,'train',len(train),'extra',nplus,'eval',len(test),'fit %.2fs, total %.2fs'%(elapsed,time.perf_counter()-start),flush=True)
            del pair,model,head,xt,x0
            gc.collect()
            if DEVICE=='cuda':torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--csv',required=True)
    p.add_argument('conditions',nargs='+')
    opt=p.parse_args()
    run(opt.csv,opt.conditions)
