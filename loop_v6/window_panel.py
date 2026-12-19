"""Prepare balanced partitions of a fixed candidate panel for key-window scoring."""
from safe import *
from window_audit import check_prefix
from key_windows import Blocks

def assign(q,d,candidates,world):
    assert len(q)==len(candidates)
    n=candidates.size
    rows=np.arange(len(q),dtype=np.int32)
    ql=(q!=0).sum(1)
    dl=(d[:,1:]!=0).sum(1)
    length=ql[:,None]+dl[candidates]
    o=np.argsort(-length.ravel(),kind='stable')
    assert n%world==0 and np.array_equal(np.sort(o),np.arange(n))
    which=rows[o//candidates.shape[1]]
    return o,which,candidates.ravel()[o],length.ravel()[o]

def build(blocks,q,d,candidates,world,live,mode=3):
    assert mode in (1,2,3)
    order,qi,di,length=assign(q,d,candidates,world)
    panel=np.empty((len(order),577),np.int32)
    changed=np.empty(len(order),bool)
    for j in range(0,len(order),1024):
        if live:guard()
        u,v=qi[j:j+1024],di[j:j+1024]
        front,base=blocks.make(u,v,0)
        check_prefix(blocks,front,base,u,v,q,d)
        x,lens=blocks.make(u,v,mode)
        assert np.array_equal(lens,base) and np.array_equal(lens.sum(1),length[j:j+len(u)])
        diff=front!=x
        left=np.arange(576)[None,:]<base[:,0:1]
        if mode==2:assert not diff[~left].any()
        if mode==1:assert not diff[left].any()
        changed[j:j+len(u)]=diff.any(1)
        panel[j:j+len(u),:576]=x
        panel[j:j+len(u),576]=lens[:,0]
    assert length.min()>=7 and length.max()<=575
    mask=np.empty_like(changed)
    mask[order]=changed
    return panel,order,length,mask.reshape(candidates.shape)

def reconstruct(parts,order,shape):
    joined=np.stack(parts,axis=1).ravel()
    assert len(joined)==len(order)==np.prod(shape) and np.isfinite(joined).all()
    scores=np.empty_like(joined)
    scores[order]=joined
    return scores.reshape(shape)

def batches(length):
    j=0
    while j<len(length):
        width=((int(length[j])+7)//8)*8
        n=min(6144//width,len(length)-j,128)
        assert np.max(length[j:j+n])<=width<=576 and n>0
        yield j,n,width
        j+=n

def test():
    from key_windows import reference
    rng=np.random.default_rng(8122)
    def fake(n):return rng.integers(105,3050,int(n)).tolist()
    g=[[fake(k) for k in rng.integers(0,1100,5)] for _ in range(32)]
    g[2]=[[]]*5
    g[4]=[fake(10),fake(20),[],[],[]]
    h=[fake(k) for k in rng.integers(0,800,300)]
    h[0]=[]
    w=np.zeros(30528,np.float32)
    w[105:3050]=5*rng.integers(0,100,2945)
    obj=Blocks(g,h,w)
    q=np.array([reference(a,[],w,0)[:384] for a in g],np.int32)
    for i in range(len(q)):q[i,min(384,sum(map(len,g[i]))+6):]=0
    d=np.array([[101]+s[:190]+[102]+[0]*max(0,190-len(s)) for s in h],np.int32)
    ids=np.stack([rng.permutation(len(h))[:200] for _ in g])
    counts=[]
    for mode in (1,2,3):
        x,o,l,c=build(obj,q,d,ids,8,False,mode)
        assert c.any() and not c.all() and np.all((x[:,:576]!=0).sum(1)==l)
        for i in range(0,len(o),67):
            a,b=divmod(o[i],200)
            assert np.array_equal(x[i,:576],reference(g[a],h[ids[a,b]],w,mode))
            assert c[a,b]==(not np.array_equal(x[i,:576],reference(g[a],h[ids[a,b]],w,0)))
        counts.append(int(c.sum()))
    parts=[]
    for i in range(8):
        ll=l[i::8]
        pieces=[o[i::8][j:j+n] for j,n,width in batches(ll)]
        parts.append(np.concatenate(pieces))
    z=reconstruct(parts,o,ids.shape)
    assert np.array_equal(z.ravel(),np.arange(ids.size))
    print('panel split, sorted batching and reconstruction PASS',ids.size,counts)
if __name__=='__main__':test()
