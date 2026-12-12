"""Scoring with missing cells, paired review bootstrap and resource sensitivity."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from dataset import read_raw,prepare,ASPECTS,LABELS,SCOPE
from models import NAMES

def ratio(x,y):
    return x/y if y else 0.

def pairs(y,p):
    a = np.arange(1,5)
    gold = y[:,:,None]==a
    pred = (p[:,:,None]==a)&(y[:,:,None]>=0)
    return gold,pred

def counts(y,p):
    hits = (y==p)&(y>0)
    return np.stack([hits.sum(1),((p>0)&(y>=0)).sum(1),(y>0).sum(1)],axis=1)

def F(t):
    return 2*t[...,0]/np.maximum(1,t[...,1]+t[...,2])

def score(y,p):
    g,r = pairs(y,p)
    ok = y>=0
    pos = y>0
    detected = (p>0)&ok
    t = counts(y,p).sum(0)
    both = (g&r).sum(0)
    actual = g.sum(0)
    support = actual>0
    complete = ok.all(1)
    macro = (2*both/np.maximum(1,actual+r.sum(0)))[support]
    return dict(n=len(y),cells=ok.sum(),tp=t[0],fp=t[1]-t[0],fn=t[2]-t[0],
                p_micro=ratio(t[0],t[1]),r_micro=ratio(t[0],t[2]),f1_micro=F(t),
                f1_macro=macro.mean() if len(macro) else np.nan,n_pairs=support.sum(),
                f1_aspect=ratio(2*(pos&detected).sum(),pos.sum()+detected.sum()),
                n_exact=complete.sum(),exact=(y[complete]==p[complete]).all(1).mean() if complete.any() else np.nan,
                hamming=ratio((g^r).sum(),4*ok.sum()),
                accuracy=ratio(((p==y)&ok).sum(),ok.sum()))

def reliability(votes,categories,rng):
    n = np.stack([(votes==k).sum(1) for k in categories],axis=1)
    n = n[n.sum(1)>=2]
    sizes = n.sum(1)
    unequal = (sizes**2-(n**2).sum(1))/(sizes-1)
    def alpha(ix):
        marg = n[ix].sum(axis=-2)
        total = marg.sum(-1)
        expected = total**2 - (marg**2).sum(-1)
        return 1-unequal[ix].sum(-1)*(total-1)/np.where(expected,expected,np.nan)
    boot = np.concatenate([alpha(rng.integers(len(n),size=(50,len(n)))) for _ in range(40)])
    lo,hi = np.nanpercentile(boot,[2.5,97.5])
    return dict(n=len(n),n_three=(sizes==3).sum(),unanimous=(n.max(1)==3).sum(),
                alpha=alpha(np.arange(len(n))),low=lo,high=hi)

def audit(path,dest):
    raw,votes = read_raw(path)
    rng = np.random.default_rng(42)
    rows=[]
    for phase in ['UTAMA','PILOT']:
        v = votes[raw.fase==phase]
        rows.append(dict(phase=phase,aspect='scope',task='nominal',**reliability(v[:,0],SCOPE,rng)))
        for j,name in enumerate(ASPECTS):
            raw_cells = v[:,j+1]
            flags = np.where(raw_cells=='','',np.where(raw_cells==LABELS[0],'0','1'))
            for kind,u,c in [('state',raw_cells,LABELS),('presence',flags,['0','1'])]:
                rows.append(dict(phase=phase,aspect=name,task=kind,**reliability(u,c,rng)))
    pd.DataFrame(rows).to_csv(dest/'agreement.csv',index=False)

def bootstrap(y,preds):
    # Same sample of reviews for every model at each draw.
    cube = np.stack([counts(y,p) for p in preds],axis=1)
    rng = np.random.default_rng(42)
    draws = np.concatenate([F(cube[rng.integers(len(y),size=(50,len(y)))].sum(axis=1)) for _ in range(100)])
    observed = F(cube.sum(0))
    result=[]
    for j,name in enumerate(NAMES):
        low,high=np.percentile(draws[:,j],[2.5,97.5])
        l,h=np.percentile(draws[:,-1]-draws[:,j],[2.5,97.5])
        result.append(dict(model=name,low=low,high=high,delta_M11=observed[-1]-observed[j],
                           delta_low=l,delta_high=h))
    return pd.DataFrame(result)

def summarize(csv,private='private',results='results'):
    dest = Path(results)
    dest.mkdir(exist_ok=True,parents=True)
    data,all_rows = prepare(csv)
    y = data[ASPECTS].to_numpy()
    predlist=[]
    main,sub,aspects,folds,classes=[],[],[],[],[]
    for i,name in enumerate(NAMES,1):
        p = np.load(Path(private)/f'm{i:02}.npy',allow_pickle=False)
        assert p.shape==y.shape and np.isin(p,np.arange(5)).all()
        predlist.append(p)
        times = pd.read_csv(Path(private)/f'm{i:02}.csv')
        assert set(times.fold)==set(range(1,6)) and set(times.model)=={name}
        for row in times.to_dict('records'):
            take = data.fold.values==row['fold']
            folds.append({**row,**score(y[take],p[take])})
        main.append(dict(model=name,**score(y,p),fit_s=times.fit_s.mean(),
                         infer_ms=times.infer_ms.mean(),ram_mib=times.ram_mib.max(),
                         gpu_mib=times.gpu_mib.max()))
        for scope,take in [(s,data.scope.values==s) for s in SCOPE[:2]]+[
                ('all_six_valid',(y>=0).all(1)),('multi',(y>0).sum(1)>=2)]:
            sub.append(dict(model=name,scope=scope,**score(y[take],p[take])))
        for j,a in enumerate(ASPECTS):
            m = score(y[:,[j]],p[:,[j]])
            aspects.append(dict(model=name,aspect=a,support=int((y[:,j]>0).sum()),
                                f1_aspect=m['f1_aspect'],f1_pair=m['f1_micro'],
                                missed=int(((y[:,j]>0)&(p[:,j]==0)).sum()),
                                spurious=int(((y[:,j]==0)&(p[:,j]>0)).sum()),
                                wrong_polarity=int(((y[:,j]>0)&(p[:,j]>0)&(p[:,j]!=y[:,j])).sum())))
            for c,label in enumerate(LABELS):
                gold = y[:,j]==c
                pred = (p[:,j]==c)&(y[:,j]>=0)
                tp=(gold&pred).sum()
                classes.append(dict(model=name,aspect=a,label=label,support=gold.sum(),
                                    predicted=pred.sum(),tp=tp,f1=ratio(2*tp,gold.sum()+pred.sum())))
    summary = pd.DataFrame(main)
    eff=0.
    for cost in [summary.fit_s,summary.infer_ms,summary.ram_mib+summary.gpu_mib]:
        z=np.log1p(cost)
        eff+=(z.max()-z)/max(z.max()-z.min(),1.e-12)/3
    for w,s in [(.5,'cbi_50'),(.7,'cbi'),(.9,'cbi_90')]:
        summary[s]=w*summary.f1_micro+(1-w)*eff
    for f,rows in [('summary',summary),('subsets',sub),('aspects',aspects),('folds',folds),
                   ('classes',classes),('bootstrap',bootstrap(y,predlist))]:
        pd.DataFrame(rows).to_csv(dest/(f+'.csv'),index=False)
    variants = [np.load(Path(private)/'base'/'m11.npy'),
                np.load(Path(private)/'unweighted'/'no_adjust.npy'),
                np.load(Path(private)/'unweighted'/'m11.npy'),
                np.load(Path(private)/'no_adjust.npy'),predlist[-1]]
    stages = ['learned_queries','semantic_queries','semantic_queries_adjusted',
              'balanced','balanced_adjusted']
    controls = [0,0,1,1,3]
    rng = np.random.default_rng(42)
    block = np.stack([counts(y,p) for p in variants],axis=1)
    draws = np.concatenate([F(block[rng.integers(len(y),size=(50,len(y)))].sum(axis=1)) for _ in range(100)])
    rows=[]
    for j,(stage,p) in enumerate(zip(stages,variants)):
        stats = score(y,p)
        lo,hi = np.percentile(draws[:,j]-draws[:,controls[j]],[2.5,97.5])
        rows.append(dict(stage=stage,control=stages[controls[j]],**stats,step_low=lo,step_high=hi,
                         **{f'recall_{LABELS[c]}':ratio(((p==c)&(y==c)).sum(),(y==c).sum())
                            for c in range(1,5)}))
    pd.DataFrame(rows).to_csv(dest/'ablation.csv',index=False)
    from diagnostics import diagnostics
    diagnostics(y,variants,predlist[9],dest)
    audit(csv,dest)
    all_rows.drop(columns=['teks_ulasan_asli','key']).merge(
        data[['review_id','fold']],how='left').to_csv(Path(private)/'audit.csv',index=False)
    print(summary[['model','f1_micro','f1_macro','f1_aspect','cbi']].round(4).to_string(index=False))
    return 1+int(summary.f1_micro.argmax())
