"""Descriptive diagnostics for minority pairs and the pre-specified reference condition."""
import numpy as np
import pandas as pd
from dataset import LABELS
from evaluate import pairs

def diagnostics(y,variants,reference,dest):
    rng = np.random.default_rng(42)
    models = {'M10':reference,**dict(zip('ABCDE',variants))}
    rows = []
    for name,p in models.items():
        for k in range(1,5):
            predicted = ((p==k)&(y>=0)).sum()
            actual = (y==k).sum()
            hit = ((y==k)&(p==k)).sum()
            rows.append(dict(stage=name,label=LABELS[k],support=actual,predicted=predicted,
                             tp=hit,fp=predicted-hit,fn=actual-hit,
                             precision=hit/max(1,predicted),recall=hit/max(1,actual),
                             f1=2*hit/max(1,predicted+actual)))
    pd.DataFrame(rows).to_csv(dest/'polarity.csv',index=False)
    # Fixed label set from pooled evaluation. Rare classes missing in a draw get F1 zero.
    cube = []
    for p in models.values():
        g,r = pairs(y,p)
        cube.append(np.stack([g&r,g,r],axis=-1))
    cube = np.stack(cube,axis=1).astype(np.float32).reshape(len(y),-1)
    micro,macro=[],[]
    for _ in range(50):
        weights=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=100)
        m=(weights.astype(np.float32)@cube).reshape(100,len(models),24,3)
        micro.append(2*m[:,:, :,0].sum(-1)/np.maximum(1,m[:,:,:,1:].sum((-1,-2))))
        macro.append((2*m[:,:,:,0]/np.maximum(1,m[:,:,:,1:].sum(-1))).mean(2))
    differences=[]
    for metric,draws in [('micro',np.vstack(micro)),('macro24',np.vstack(macro))]:
        for left,right in [('E','M10'),('D','M10'),('D','B'),('E','C'),('E','D'),('B','A')]:
            d=draws[:,list(models).index(left)]-draws[:,list(models).index(right)]
            lo,hi=np.percentile(d,[2.5,97.5])
            differences.append(dict(metric=metric,left=left,right=right,lower=lo,upper=hi))
    pd.DataFrame(differences).to_csv(dest/'sensitivity.csv',index=False)
