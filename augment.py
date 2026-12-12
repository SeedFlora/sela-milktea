"""Small, deterministic and conservative training-only spelling augmentation."""
import re
from collections import Counter
import numpy as np
from dataset import normalize

# Do not add or remove aspect or polarity phrases. Only one equivalent
# connective, spelling or colloquial marker changes per synthetic review.
FORMS=[
 ('tidak','nggak','gak','ga','gk','enggak','ngga'),
 ('banget','bgt','bangett'),('tetapi','tapi','tp'),
 ('yang','yg'),('sudah','udah','sdh'),('juga','jg'),
 ('saya','aku'),('dengan','dgn'),('kalau','kalo','kl'),
 ('bisa','bs'),('karena','karna','krn'),('saja','aja'),
 ('terima kasih','makasih','terimakasih'),
 ('di sini','disini'),('di sana','disana'),('teh susu','milk tea','milktea'),
 ('boba','bobba'),('antre','antri'),('antrean','antrian'),('kafe','cafe'),
 ('tempatnya','tempat nya'),('harganya','harga nya'),('rasanya','rasa nya'),
 ('minumannya','minuman nya'),('pelayanannya','pelayanan nya'),
 ('makanannya','makanan nya'),('parkirnya','parkir nya'),('gelasnya','gelas nya'),
 ('kemasannya','kemasan nya'),('kemasan','packaging'),('wifi','wi-fi'),
 ('cepat','cepet'),('ramah','ramahh'),('enak','enakk'),
 ('mantap','mantappp'),('nyaman','nyamann'),('parah','parahh'),('lama','lamaa'),
 ('mahal','mahall'),('murah','murahh'),('pake','pakai'),
 ('memang','emang'),('cuma','hanya'),
 ('pesan','pesen'),('langsung','lgsg')
]
ALTS={w:[v for v in words if v!=w] for words in FORMS for w in words if len(set(words))>1}
TOKEN=re.compile(r'(?<!\w)(?:'+'|'.join(map(re.escape,sorted(ALTS,key=len,reverse=True)))+r')(?!\w)',re.I)

def augment(texts,y,seed):
    rng=np.random.default_rng(seed)
    freq=Counter((a,int(s)) for row in y for a,s in enumerate(row) if s>0)
    seen={normalize(v) for v in texts}
    new_x,new_y=[],[]
    for text,row in zip(texts,y):
        rare=[a for a,s in enumerate(row) if s>0 and freq[a,int(s)]<=32]
        if not rare:continue
        choices=list(TOKEN.finditer(text))
        rng.shuffle(choices)
        for item in choices:
            alt=rng.choice(ALTS[item.group().lower()])
            new=text[:item.start()]+alt+text[item.end():]
            key=normalize(new)
            if key in seen:continue
            seen.add(key)
            new_x.append(new)
            # Only rare observed positions are supervised in augmented reviews.
            target=np.full(6,-1,dtype=int)
            target[rare]=row[rare]
            new_y.append(target)
            break
    if not new_x:return texts.copy(),y.copy()
    return np.concatenate([texts,np.array(new_x,dtype=object)]),np.vstack((y,new_y))
