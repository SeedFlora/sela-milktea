"""Export the refitted lexical baseline, discarding the plaintext feature names."""
import sys
from pathlib import Path
import json, struct, base64, io
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dataset import ASPECTS, LABELS, prepare
from models import fit,infer

def key(s):
    # Two 32-bit fingerprints, not an encryption or anonymisation guarantee.
    a,b=2166136261,5381
    for x in s:
        a=((a^ord(x))*16777619)&0xffffffff
        b=(b*33+ord(x))&0xffffffff
    return a,b

def export(csv):
    data,_=prepare(csv)
    x=data.teks_ulasan_asli.to_numpy()
    y=data[ASPECTS].to_numpy()
    pre,models=fit(2,x,y,None,42)
    matrix=np.vstack([m.coef_ for m in models]).astype('<f4').T
    assert matrix.shape[1]==30 and all(list(m.classes_)==list(range(5)) for m in models)
    vocab=[]
    idfs=[]
    sizes=[]
    for name,vec in pre.transformer_list:
        keys=[key(s) for s in vec.get_feature_names_out()]
        assert len(set(keys))==len(keys)
        sizes.append(len(keys))
        vocab+=keys
        idfs.extend(vec.idf_)
    out=ROOT/'site'/'assets'
    out.mkdir(parents=True,exist_ok=True)
    with io.BytesIO() as f:
        f.write(struct.pack('<II',*sizes))
        f.write(np.concatenate([m.intercept_ for m in models]).astype('<f4').tobytes())
        f.write(np.asarray(vocab,dtype='<u4').tobytes())
        f.write(np.asarray(idfs,dtype='<f4').tobytes())
        f.write(matrix.copy(order='C').tobytes())
        body=base64.b64encode(f.getvalue()).decode('ascii')
        (out/'svm.json').write_text(json.dumps([body[i:i+4096] for i in range(0,len(body),4096)],indent=1),encoding='utf-8')
    tests=['Teh susu harum tapi petugas tidak ramah','Kemasannya bocor, harga lumayan mahal.',
           'Alangkah nyamannya tempat ini!', 'terlalu manis','Esnya enak dan harga pas','Enak 😃']
    print('features',sizes,'test',infer(2,(pre,models),None,tests).tolist())
    (ROOT/'private').mkdir(exist_ok=True)
    predictions=infer(2,(pre,models),None,x)
    np.save(ROOT/'private'/'svm_refit.npy',predictions)
    if '--check' in sys.argv:
        import subprocess
        payload=json.dumps([x.tolist(),predictions.tolist()]).encode()
        subprocess.run(['node',str(ROOT/'scripts'/'check_svm.mjs')],input=payload,check=True)
if __name__=='__main__':
    export(sys.argv[1])
