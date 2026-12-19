"""Training-only views. Work with verified local token caches, never export text."""
from pathlib import Path
import hashlib,json
import numpy as np
from dataio import split,F,C,E,LEX,read,write
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
def stream_data():
    lengths=np.load(LEX/'lengths.npy')
    stream=np.fromfile(LEX/'ids.bin',np.int32)
    offsets=np.r_[0,lengths.cumsum()]
    assert (stream[offsets[:-1]]==101).all() and (stream[offsets[1:]-1]==102).all()
    return lengths,stream,offsets
def pack(qrows,data,width=192,seed=None):
    lengths,stream,offsets=data
    rng=np.random.default_rng(seed)
    ids=np.zeros((len(qrows),width),np.int32)
    lens=np.empty(len(qrows),np.int32)
    counts=[]
    for ii,idx in enumerate(qrows):
        rows=70000+5*idx+np.arange(5)
        if seed is not None:
            n=rng.choice([3,4,5],p=[.15,.25,.60])
            rows=rng.permutation(rows)[:n]
        counts.append(len(rows))
        avail=width-1-len(rows)
        shares={}
        for k,r in enumerate(sorted(rows,key=lambda r:lengths[r])):
            take=min(int(lengths[r])-2,avail//(len(rows)-k))
            shares[r]=take
            avail-=take
        p=1; ids[ii,0]=101
        for r in rows:
            n=shares[r]
            a=offsets[r]+1
            if seed is not None and rng.random()<.65:
                a+=rng.integers(0,int(lengths[r])-1-n)
            ids[ii,p:p+n]=stream[a:a+n]
            p+=n
            ids[ii,p]=102;p+=1
        lens[ii]=p
    assert (ids[np.arange(len(ids)),lens-1]==102).all()
    return ids,lens,np.bincount(counts,minlength=6).tolist()
def run():
    t=split('train')
    data=stream_data()
    a,b,_=pack(t['idx'],data)
    assert np.array_equal(a,np.load(F/'cache/mlm_ids.npy')[50000+t['idx']])
    assert np.array_equal(b,np.load(F/'cache/mlm_len.npy')[50000+t['idx']])
    h=np.load(C/'groups.npy')
    assert hashlib.sha256(h.tobytes()).hexdigest()==read(E/'sampling.json')['groups_sha']
    assert np.all(h[:,:,0]==t['target']) and not (h[:,:,1:]==t['target'][None,:,None]).any()
    stats=[]
    for e in (1,2):
        x,l,c=pack(t['idx'],data,seed=3304+e)
        np.savez(CACHE/f'aug{e}.npz',x=x,l=l)
        stats.append(dict(epoch=e,review_counts=c,changed=int(np.sum(np.any(a!=x,axis=1)))))
    n=data[0][70000:].reshape(-1,5)[t['idx']].sum(1)-4
    out=dict(train=len(n),over192=int((n>192).sum()),median_tokens=int(np.median(n)),views=stats)
    write(ROOT/'exports/views.json',out)
    print(out)
if __name__=='__main__':run()
