"""Frozen-model validation audit. Change the other unlabelled queries, never the candidates."""
from pathlib import Path
import numpy as np

CHANNELS=(0,34,36,58,53,75,110,119)
# 166 base features, 61 from CE, then 8 translation scores and their z-scores.
PEER=slice(166+61+16,166+61+16+24)

def groups(n,size,seed):
    order=np.random.default_rng(seed).permutation(n)
    assert 0<size<=n
    if size==1:
        # Single-query inference always has zero other occurrences.
        return
    if n%size==0:
        for sub in order.reshape(-1,size):
            yield sub,sub
    else:
        # Keep exactly 'size' queries per bank including each scored query.
        # Reuse a small subset as unlabelled context only in the final bank.
        for j in range(0,n,size):
            rows=order[j:j+size]
            yield rows,order[min(j,n-size):min(j,n-size)+size]

def features(ids,raw,size,seed):
    n,k=ids.shape
    assert 0<size<=n and raw.shape==(n,k,len(CHANNELS))
    assert ids.min()>=0 and (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    x=raw.astype('float64')
    z=((x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(.0001)).clip(-5,5)
    out=np.empty((n,k,len(CHANNELS),3),'float32')
    if size==1:
        out[...,0]=z
        out[...,1]=z
        out[...,2]=0
    else:
        seen=np.zeros(n,np.int32)
        for rows,bank in groups(n,size,seed):
            assert len(np.unique(bank))==size and np.isin(rows,bank).all()
            seen[rows]+=1
            ptr=ids[bank].ravel()
            idx=ids[rows]
            counts=np.bincount(ptr)[idx]-1
            for c in range(len(CHANNELS)):
                own=z[rows,:,c]
                v=z[bank,:,c].ravel()
                total=np.bincount(ptr,weights=v)[idx]-own
                mass=np.bincount(ptr,weights=np.exp(1.5*v))[idx]-np.exp(1.5*own)
                penalty=np.log((mass.clip(0)+3.)/(counts+3.))/1.5
                out[rows,:,c,0]=own-total/(counts+3.)
                out[rows,:,c,1]=own-penalty
                out[rows,:,c,2]=penalty
        assert np.all(seen==1)
    assert np.isfinite(out).all()
    return out.reshape(n,k,-1)

def audit(x,cand,score_top,baseline,truth,guard):
    assert x.shape==(2000,200,324)
    raw=x[:,:,CHANNELS]
    # Fail closed if the stored column order, floating-point inputs or method change.
    ref=features(cand,raw,2000,0)
    assert np.allclose(ref,x[:,:,PEER],rtol=1.e-6,atol=1.e-6)
    original=x[:,:,PEER].copy()
    base=(baseline==truth[:,None]).any(1)
    results=[]
    try:
        for size in (1986,1985,1000,500,1):
            for seed in ([617,868,1041] if size>1 else [617]):
                guard()
                x[:,:,PEER]=features(cand,raw,size,seed)
                top=score_top()
                assert top.shape==baseline.shape==(2000,10)
                assert (np.diff(np.sort(top,axis=1),axis=1)>0).all()
                kept=(baseline[:,:,None]==top[:,None,:]).any(2).sum(1)
                hit=(top==truth[:,None]).any(1)
                results.append(dict(size=size,seed=seed,hits=int(hit.sum()),
                    gained=int((hit & ~base).sum()),lost=int((base & ~hit).sum()),
                    changed_sets=int((kept<10).sum()),retained=float(kept.mean())))
                print('frozen peer audit',results[-1],flush=True)
    finally:
        x[:,:,PEER]=original
    assert np.array_equal(score_top(),baseline)
    return dict(source=Path(__file__).name,baseline=int(base.sum()),runs=results)

def test():
    rng=np.random.default_rng(101)
    n,k=24,7
    ids=np.stack([rng.choice(25,k,replace=False) for _ in range(n)])
    raw=rng.normal(size=(n,k,len(CHANNELS))).astype('float32')
    raw[0,:,2]=0
    x=raw.astype('float64')
    z=((x-x.mean(1,keepdims=True))/np.maximum(1.e-4,x.std(1,keepdims=True))).clip(-5,5)
    for size in (1,2,6,11,19,23,24):
        actual=features(ids,raw,size,57)
        banks=list(groups(n,size,57)) if size>1 else [([j],[j]) for j in range(n)]
        assert sorted(i for rows,_ in banks for i in rows)==list(range(n))
        for rows,bank in banks:
            for i in rows:
                for j,item in enumerate(ids[i]):
                    mask=(ids==item)&np.isin(np.arange(n),bank)[:,None]
                    mask[i]=False
                    v=z[mask]
                    avg=v.sum(0)/(len(v)+3.)
                    lse=np.log((np.exp(1.5*v).sum(0)+3.)/(len(v)+3.))/1.5
                    target=np.stack((z[i,j]-avg,z[i,j]-lse,lse),axis=-1).ravel()
                    assert np.allclose(actual[i,j],target,atol=1.e-6)
    perm=rng.permutation(n)
    rev=features(ids[perm,::-1],raw[perm,::-1],n,91)
    assert np.allclose(rev,actual[perm,::-1],atol=1.e-6)
    print('peer feature and self-exclusion checks PASS',n*k*7,'pairs')

if __name__=='__main__':test()
