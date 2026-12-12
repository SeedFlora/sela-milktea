"""Reproduce all five folds per condition, aggregate them, optionally refit the winner."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import csv
import hashlib

ROOT = Path(__file__).resolve().parent

def run_worker(args,i,ablation='',refit=False):
    env = dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='4',
               TOKENIZERS_PARALLELISM='false',ABLATE_BASE=str(int(ablation=='base')),
               NO_BALANCE=str(int(ablation=='unweighted')))
    private = args.private/ablation
    cmd = [sys.executable,str(ROOT/'worker.py'),'--csv',str(args.csv),
           '--private',str(private),'--idx',str(i)]
    if refit:
        cmd.append('--refit')
    subprocess.run(cmd,env=env,check=True)

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--csv',type=Path,required=True)
    cli.add_argument('--private',type=Path,default=ROOT/'private')
    cli.add_argument('--results',type=Path,default=ROOT/'results')
    cli.add_argument('--refit',action='store_true',help='Refit highest micro-F1 from an existing summary only')
    cli.add_argument('--aggregate',action='store_true',help='Use existing predictions and timings')
    args=cli.parse_args()
    args.private.mkdir(parents=True,exist_ok=True)
    fingerprint = args.private/'input.sha256'
    sha = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    if fingerprint.exists() and fingerprint.read_text().strip()!=sha:
        cli.error('Different input. Use an empty --private directory and a separate --results directory.')
    fingerprint.write_text(sha)
    if args.refit:
        with (args.results/'summary.csv').open(encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        if len(rows)!=11:
            cli.error('Run the complete benchmark first.')
        idx = int(max(rows,key=lambda row:float(row['f1_micro']))['model'][1:3])
        run_worker(args,idx,refit=True)
        if idx!=11:
            run_worker(args,11,ablation='proposed',refit=True)
        run_worker(args,11,ablation='unweighted',refit=True)
        return
    if not args.aggregate:
        run_worker(args,11,ablation='base')
        for i in [10,9,8,7,6,1,2,3,4,5,11]:
            run_worker(args,i)
        run_worker(args,11,ablation='unweighted')
    from evaluate import summarize
    summarize(args.csv,args.private,args.results)

if __name__=='__main__':
    main()
