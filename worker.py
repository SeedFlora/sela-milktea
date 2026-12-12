"""One process per condition. No text or individual labels in aggregate outputs."""
import time, gc, threading
from pathlib import Path
from argparse import ArgumentParser
import os
import numpy as np
import pandas as pd
import psutil
from dataset import prepare, ASPECTS
from models import NAMES, fit, infer

def run(idx,csv,private,refit=False):
    data,_ = prepare(csv)
    private = Path(private)
    private.mkdir(exist_ok=True,parents=True)
    x = data.teks_ulasan_asli.to_numpy()
    y = data[ASPECTS].to_numpy()
    model_name = NAMES[idx-1]
    print(model_name,'refit' if refit else 'CV',flush=True)
    if idx==11:
        print('base',os.getenv('ABLATE_BASE')=='1','unweighted',os.getenv('NO_BALANCE')=='1',flush=True)
    if idx>=6:
        import torch
        from net import load, DEVICE
        torch.set_num_threads(4)
    gpu = idx>=6 and DEVICE=='cuda'
    def sync():
        if gpu:
            torch.cuda.synchronize()
    process = psutil.Process()
    def sample():
        while not stop.wait(.02):
            peak[0] = max(peak[0],process.memory_info().rss)
    times = []
    pred = np.full_like(y,-1)
    plain = pred.copy()
    for k in ([0] if refit else range(1,6)):
        train = data.fold.to_numpy()!=k
        pair = None
        if gpu:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        stop = threading.Event()
        peak = [process.memory_info().rss]
        thread = threading.Thread(target=sample,daemon=True)
        thread.start()
        if idx>=6:
            pair = load(idx)
            # Warm up the encoder. No task labels or test texts are used.
            from net import features
            features(pair,['teh susu'])
        sync()
        start = time.perf_counter()
        fitted = fit(idx,x[train],y[train],pair,42+k)
        sync()
        elapsed = time.perf_counter()-start
        if refit:
            import joblib
            root = private/'checkpoint'
            root.mkdir(exist_ok=True)
            if idx>=10:
                from safetensors.torch import save_file
                pair[1].save_pretrained(root/'encoder')
                pair[0].save_pretrained(root/'encoder')
                save_file(fitted[1].state_dict(),root/'head.safetensors')
            else:
                joblib.dump(fitted,root/'model.joblib',compress=3)
            (root/'index.txt').write_text(str(idx))
            stop.set()
            print('refit saved',root,flush=True)
            return
        test = x[~train]
        infer(idx,fitted,pair,test[:8])
        sync()
        runs = []
        for _ in range(3):
            start = time.perf_counter()
            p = infer(idx,fitted,pair,test)
            sync()
            runs.append((time.perf_counter()-start)*1000/len(test))
        pred[~train] = p
        if idx==11 and fitted[1].anchored:
            fitted[1].adjust=False
            plain[~train] = infer(idx,fitted,pair,test)
            fitted[1].adjust=True
        stop.set()
        thread.join()
        row = dict(model=model_name,fold=k,n_train=sum(train),n_test=len(test),fit_s=elapsed,
                   infer_ms=np.median(runs),ram_mib=peak[0]/2**20,
                   gpu_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else 0)
        print(k,'fit %.3f s, test %.3f ms/row'%(elapsed,row['infer_ms']),flush=True)
        times.append(row)
        del pair,fitted
        gc.collect()
    assert (pred>=0).all() and (pred<5).all()
    np.save(private/f'm{idx:02}.npy',pred)
    if (plain>=0).all():
        np.save(private/'no_adjust.npy',plain)
    pd.DataFrame(times).to_csv(private/f'm{idx:02}.csv',index=False)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--csv',required=True)
    p.add_argument('--private',default='private')
    p.add_argument('--idx',type=int,required=True,choices=range(1,12))
    p.add_argument('--refit',action='store_true')
    run(**vars(p.parse_args()))
