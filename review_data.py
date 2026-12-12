"""Validate private, provisional review suggestions. Never overwrite majority labels."""
from pathlib import Path
import csv
import numpy as np
from dataset import ASPECTS,LABELS,SCOPE,prepare,read_raw

ROOT=Path(__file__).resolve().parent
DEFAULT=ROOT/'private'/'review.csv'

def read_suggestions(path=DEFAULT):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def validate(source,suggestions):
    data,_=prepare(source)
    raw,votes=read_raw(source)
    byid={v:i for i,v in enumerate(raw.review_id)}
    missing={(r.review_id,a) for _,r in data.iterrows() for a in ASPECTS if r[a]==-1}
    seen=set()
    for r in suggestions:
        key=(r['review_id'],r['aspect'])
        if key in seen or key not in missing:raise ValueError('Review key issue')
        seen.add(key)
        i=byid[key[0]]
        a=ASPECTS.index(key[1])+1
        if r['proposed'] not in LABELS+['REVIEW'] or r['confidence'] not in ['low','medium','high']:
            raise ValueError('Unknown suggestion')
        if r['evidence'] not in raw.teks_ulasan_asli.iloc[i]:
            raise ValueError('Evidence not found')
        if not r['reason'].strip():raise ValueError('No justification')
        valid=np.isin(votes[i,0],SCOPE[:2])
        v=np.where(valid,votes[i,a],'')
        for j,state in enumerate(v):r['vote'+str(j+1)]=state
        # Freeze one strict rule before running the sensitivity check.
        r['candidate']=int(r['confidence']=='high' and r['proposed'] in LABELS
                           and r['proposed'] in v
                           and (r['proposed']==LABELS[0] or bool(r['evidence'].strip())))
    if seen!=missing:raise ValueError('Incomplete review')
    return suggestions

def fill_training(ids,y,path=DEFAULT):
    keep={s:i for i,s in enumerate(ids)}
    out=y.copy()
    for row in read_suggestions(path):
        if row['review_id'] not in keep or row['candidate']!='1':continue
        i=keep[row['review_id']]
        j=ASPECTS.index(row['aspect'])
        assert out[i,j]==-1
        out[i,j]=LABELS.index(row['proposed'])
    assert np.array_equal(out[y>=0],y[y>=0])
    return out,int((y!=out).sum())

if __name__=='__main__':
    import argparse
    from collections import Counter
    p=argparse.ArgumentParser()
    p.add_argument('--csv',required=True)
    p.add_argument('proposals',nargs='+')
    args=p.parse_args()
    rows=validate(args.csv,[r for path in args.proposals for r in read_suggestions(path)])
    DEFAULT.parent.mkdir(exist_ok=True,parents=True)
    with DEFAULT.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),Counter(r['proposed'] for r in rows),Counter(r['confidence'] for r in rows))
    print('eligible',Counter(r['proposed'] for r in rows if r['candidate']))
