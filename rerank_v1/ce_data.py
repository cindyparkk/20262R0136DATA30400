"""Pack NomicBERT input pairs up to 512 tokens. No evaluation labels for training."""
from dataio import *
import sys
def build():
    # Nomic and BERT-MLM have byte-identical tokenizers, checked by the encoder loader.
    wd=LEX
    stream=np.fromfile(wd/'ids.bin',np.int32)
    lengths=np.load(wd/'lengths.npy')
    offsets=np.r_[0,lengths.cumsum()]
    assert (stream[offsets[:-1]]==101).all() and (stream[offsets[1:]-1]==102).all()
    # Each review gets a fair share of the 250 body tokens. Final [SEP] closes the product.
    q=np.zeros((20000,256),np.int32)
    d=np.zeros((50000,256),np.int32)
    qlen=np.zeros(20000,np.int32)
    dlen=np.zeros(50000,np.int32)
    for i in range(len(q)):
        q[i,0]=101
        rows=range(70000+5*i,70000+5*i+5)
        left=250
        take={}
        for j,r in enumerate(sorted(rows,key=lambda r:lengths[r])):
            take[r]=min(int(lengths[r])-2,left//(5-j))
            left-=take[r]
        p=1
        for r in rows:
            n=take[r]
            q[i,p:p+n]=stream[offsets[r]+1:offsets[r]+1+n]
            q[i,p+n]=102
            p+=n+1
        qlen[i]=p
    for i in range(len(d)):
        n=min(255,lengths[i]-2)
        d[i,:n]=stream[offsets[i]+1:offsets[i]+1+n]
        d[i,n]=102
        dlen[i]=n+1
    assert (q[:,0]==101).all() and (q[np.arange(len(q)),qlen-1]==102).all()
    assert (d[np.arange(len(d)),dlen-1]==102).all() and max(qlen)+max(dlen)==512
    np.savez(C/'input.npz',q=q,d=d,qlen=qlen,dlen=dlen)
    print('CE input mean lengths',qlen.mean(),dlen.mean(),flush=True)

def samples():
    train=split('train')
    folds=np.load(C/'folds.npy')
    candidates=np.zeros((16000,200),np.int32)
    for f in range(4):
        candidates[folds==f]=np.load(C/f'fold{f}_cand.npy')
    check(candidates)
    rng=np.random.default_rng(641)
    y=train['target']
    groups=np.empty((3,16000,8),np.int32)
    groups[:,:,0]=y
    for i,(positive,row) in enumerate(zip(y,candidates)):
        for start,stop,a,b in [(0,10,1,4),(10,50,4,6),(50,200,6,8)]:
            block=row[start:stop]
            eligible=block[block!=positive]
            order=rng.permutation(eligible)
            groups[:,i,a:b]=order[:3*(b-a)].reshape(3,b-a)
    # The most difficult band has nine or more negatives, enough for three different triples.
    assert not np.any(groups[:,:,1:]==y[None,:,None])
    assert (np.diff(np.sort(groups,axis=2),axis=2)>0).all()
    assert (np.diff(np.sort(groups[:,:,1:].transpose(1,0,2).reshape(len(y),-1),axis=1),axis=1)>0).all()
    np.save(C/'groups.npy',groups)
    stats=dict(queries=16000,epochs=3,unique_negatives_per_query=21,positive_not_retrieved=int((candidates!=y[:,None]).all(1).sum()),
               hits=hits(candidates,y),groups_sha=hashlib.sha256(groups.tobytes()).hexdigest())
    write(E/'sampling.json',stats)
    print('OOF',stats,flush=True)

def device_data():
    import torch
    raw=dict(np.load(C/'input.npz'))
    return {k:torch.as_tensor(x,device='cuda',dtype=torch.long) for k,x in raw.items()}

def pack(data,qi,di,width=512):
    import torch
    q,d=data['q'][qi],data['d'][di]
    a,b=data['qlen'][qi,None],data['dlen'][di,None]
    ix=torch.arange(width,device=q.device)[None,:]
    # Remove inner padding before the product to keep RoPE positions contiguous.
    x=torch.where(ix<a,q.gather(1,ix.expand(len(q),-1).clamp_max(255)),
                  d.gather(1,(ix-a).clamp(0,255)))
    mask=ix<(a+b)
    return x.masked_fill(~mask,0),mask

if __name__=='__main__':
    if 'build' in sys.argv: build()
    if 'samples' in sys.argv: samples()
