"""DATA304 offline runs. Only validation labels may be scored here."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json, hashlib, os, time, sys
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
EXP=ROOT/'exports'
D=ROOT/'cache'
R=ROOT/'runs'
V4=BASE/'select_v4';V5=BASE/'oof_v5';V1=BASE/'rerank_v1'
def guard():
    # Portable, offline inference. No research jobs are scheduled by this package.
    assert os.environ.get('HF_HUB_OFFLINE')=='1' and os.environ.get('TRANSFORMERS_OFFLINE')=='1'
    if (ROOT/'STOP').exists():raise InterruptedError('Stopped by operator')
def get(p):return json.loads(p.read_text())
def save(p,data):
    tmp=p.with_suffix('.'+str(os.getpid())+'.part')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,p)
def persist(p,a):
    assert not p.exists()
    tmp=p.with_suffix('.'+str(os.getpid())+'.part')
    with tmp.open('wb') as f:np.save(f,a)
    os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def meta(k):
    assert k in ('valid','train')
    return dict(np.load(BASE/'finetune_v1/cache'/f'{k}.npz'))
def stage():
    x=dict(np.load(V4/'cache/valid_stage.npz'))
    a=x['lam'];b=x['cand']
    assert a.shape==(2000,200) and np.array_equal(np.sort(a,1),np.sort(b,1))
    check(a)
    return x
def check(a):
    assert a.min()>=0 and a.max()<50000 and np.issubdtype(a.dtype,np.integer)
    assert (np.diff(np.sort(a,axis=1),axis=1)>0).all()
def r10(pred,y):
    check(pred)
    assert len(pred)==len(y) and pred.shape[1]>=10
    return int((pred[:,:10]==y[:,None]).any(1).sum())
