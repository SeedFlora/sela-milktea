"""Exploratory variants only. Scores never replace the locked 11 systems."""
from pathlib import Path
import argparse,hashlib
import numpy as np
import pandas as pd
from scipy.special import softmax, expit
from dataset import prepare, ASPECTS,LABELS
from evaluate import pairs,score

ROOT=Path(__file__).resolve().parent
PR=ROOT/'private'
OUT=PR/'extensions'
DEST=ROOT/'results'

def get_run(code,k,sha,train,test):
    with np.load(OUT/f'{code}{k}.npz',allow_pickle=False) as item:
        z=dict(item)
    assert z['sha'].item()==sha
    assert np.size(np.intersect1d(z['train'],z['test']))==0
    if code=='FI':
        assert np.array_equal(np.sort(np.r_[z['train'],z['test']]),train)
    else:
        assert np.array_equal(z['train'],train) and np.array_equal(z['test'],test)
    for key in ('a','z','offset','cos'):
        assert np.isfinite(z[key]).all()
    return z

def logits(r,prototype=False):
    return r['z']-r['offset']+(.35*r['cos']/.12 if prototype else 0)

def conditional(a,z):
    return (a>=0)*(1+z.argmax(-1))

def joint(r):
    return expit(r['a'])[:,:,None]*softmax(logits(r),axis=-1)

def calibrate(y,p):
    ticks=np.arange(2,16)/20
    threshold=np.full((6,4),.35)
    n=np.zeros((6,4),int)
    for j,c in np.ndindex(6,4):
        ok=y[:,j]>=0
        truth=y[ok,j]==1+c
        n[j,c]=support=truth.sum()
        if support<3:continue
        pos=p[ok,j,c,None]>=ticks
        f=2*(pos&truth[:,None]).sum(0)/(support+pos.sum(0))
        best=min(range(len(ticks)),key=lambda i:(-f[i],abs(i-5),i))
        threshold[j,c]=(.35*12+support*ticks[best])/(support+12)
    return threshold,n

def apply_threshold(p,t):
    ratio=p/t
    return (ratio.max(-1)>=1)*(1+ratio.argmax(-1))

def status(y,p):
    g,r=pairs(y,p)
    b=g&r
    return np.stack([2*b,g.astype(int)+r],axis=-1).reshape(len(y),24,2)

def macro_ci(y,p,ref):
    # Paired resampling of reviews, not cells. Zero if no support and no calls.
    blocks=np.concatenate([status(y,m).reshape(len(y),-1) for m in (ref,p)],axis=1).astype(float)
    rng=np.random.default_rng(42)
    delta=[]
    for _ in range(50):
        counts=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=100)
        draws=(counts@blocks).reshape(-1,2,24,2)
        means=(draws[...,0]/np.maximum(1,draws[...,1])).mean(-1)
        delta.extend(means[:,1]-means[:,0])
    return np.percentile(delta,[2.5,97.5])

def analyze(path,partial=False):
    data,_=prepare(path)
    sha=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    y=data[ASPECTS].to_numpy()
    fold=data.fold.to_numpy()
    preds={'C':np.load(PR/'unweighted'/'m11.npy'),'E':np.load(PR/'m11.npy')}
    runs=['F','G','FI','J','L']
    if partial:runs=[name for name in runs if (OUT/(name+'5.npz')).exists()]
    thresholds,rows,stats,groups=[],[],[],[]
    for k in range(1,6):
        tr,te=np.where(fold!=k)[0],np.where(fold==k)[0]
        records={c:get_run(c,k,sha,tr,te) for c in runs}
        computed={c:conditional(v['a'],logits(v)) for c,v in records.items() if c!='FI'}
        f=records['F']
        computed['H']=conditional(f['a'],logits(f,True))
        if 'FI' in records:
            inner=records['FI']
            t,n=calibrate(y[inner['test']],joint(inner))
            for j,c in np.ndindex(6,4):
                thresholds.append(dict(fold=k,aspect=ASPECTS[j],label=LABELS[1+c],
                    inner_n=int(n[j,c]),threshold=t[j,c],fallback=int(n[j,c]<3)))
            computed['I']=apply_threshold(joint(f),t)
        if 'J' in records and 'G' in records:
            blend=[records[q] for q in ('F','G','J')]
            computed['K']=conditional(np.mean([r['a'] for r in blend],0),np.mean([logits(r) for r in blend],0))
        for name,p in computed.items():
            preds.setdefault(name,np.full(y.shape,-1))[te]=p
            rows.append(dict(stage=name,fold=k,extra=int(records[name]['extra']) if name in records else 0,
                         **score(y[te],p)))
    for stage,p in sorted(preds.items()):
        assert p.shape==y.shape and np.isin(p,range(5)).all()
        g,r=pairs(y,p)
        b=(g&r).sum(0)
        actual,calls=g.sum(0),r.sum(0)
        per=2*b/np.maximum(1,actual+calls)
        rare=actual<20
        s=score(y,p)
        assert np.isclose(per.mean(),s['f1_macro']) and s['n_pairs']==24
        for label,mask in [('lt20',rare),('ge20',~rare)]:
            groups.append(dict(stage=stage,group=label,types=int(mask.sum()),gold=actual[mask].sum(),
                calls=calls[mask].sum(),tp=b[mask].sum(),fp=(calls-b)[mask].sum(),fn=(actual-b)[mask].sum(),
                macro=per[mask].mean(),micro=2*b[mask].sum()/(actual+calls)[mask].sum()))
        lo,hi=macro_ci(y,p,preds['C'])
        stats.append(dict(stage=stage,**s,rare_macro=per[rare].mean(),mixed_tp=b[:,-1].sum(),
            mixed_fp=(calls-b)[:,-1].sum(),d_macro_C=s['f1_macro']-score(y,preds['C'])['f1_macro'],
            low_C=lo,high_C=hi))
    table=pd.DataFrame(stats)
    print(table[['stage','f1_micro','f1_macro','f1_aspect','rare_macro','mixed_tp','mixed_fp','d_macro_C','low_C','high_C']].round(5).to_string(index=False))
    if not partial:
        assert len(thresholds)==120 and len(rows)==35 and len(stats)==9
        for name,rs in [('extensions',stats),('extension_folds',rows),('thresholds',thresholds),('support_groups',groups)]:
            pd.DataFrame(rs).to_csv(DEST/(name+'.csv'),index=False)
        fields=['stage','f1_micro','f1_macro','f1_aspect','rare_macro','mixed_tp','mixed_fp','d_macro_C','low_C','high_C']
        table[fields].to_json(ROOT/'site'/'extensions.json',orient='records')
        print('threshold defaults',sum(row['fallback'] for row in thresholds))
        print(pd.DataFrame(groups).query("stage=='E'").to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',required=True)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    analyze(args.csv,args.partial)
