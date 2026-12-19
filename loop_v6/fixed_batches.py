"""Replay the original eight logical partitions on any number of matching GPUs."""
import numpy as np
from window_panel import batches

def schedule(length):
    assert len(length)%8==0 and np.all(length[:-1]>=length[1:])
    assert 7<=length[-1]<=length[0]<=575
    jobs=[]
    for r in range(8):
        for start,n,width in batches(length[r::8]):
            jobs.append((8*start+r,n,width))
    jobs.sort()
    covered=np.zeros(len(length),np.int32)
    for off,n,width in jobs:
        ix=slice(off,off+8*n,8)
        covered[ix]+=1
        assert len(length[ix])==n and length[ix][0]<=width
    assert np.all(covered==1)
    return jobs

def run(model,length,rank,world,make,emit,baseline=None):
    import torch
    from torch import distributed as dist
    from safe import guard
    assert 1<=world<=8 and rank<world
    assert torch.cuda.get_device_name(rank)=='NVIDIA GeForce RTX 2080 Ti'
    jobs=schedule(length)[rank::world]
    partial=torch.zeros((len(length),4),device='cuda')
    captured={}
    def monitor(name):
        def hook(_,args,out):
            assert name not in captured
            captured[name]=out.detach().reshape(-1).float()
        return hook
    model.eval()
    hooks=[model.head[k].register_forward_hook(monitor(k)) for k in ('cls','interaction')]
    progress=0
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for j,(off,n,w) in enumerate(jobs):
            if j%128==0:
                guard()
                if j%512==0:emit('predict',progress,len(length),len(jobs))
            idx=slice(off,off+n*8,8)
            x,m,l=make(idx,w)
            assert x.shape==m.shape==(n,w) and l.shape==(n,1)
            val=model(x,m,l).half().float()
            partial[idx]=torch.stack([val,captured.pop('cls'),captured.pop('interaction'),
                                      torch.ones_like(val)],dim=-1)
            if j==0 and baseline is not None:
                diff=np.abs(val.cpu().numpy()-baseline[idx])
                emit('first_batch',n,float(diff.max()),int((diff>0).sum()))
            progress+=n*world
    for h in hooks:h.remove()
    dist.reduce(partial,0,op=dist.ReduceOp.SUM)
    if rank==0:
        p=partial.cpu().numpy()
        assert np.isfinite(p).all() and (p[:,3]==1).all()
        assert np.array_equal(p[:,0],(p[:,1]+p[:,2]).astype('float16'))
        return p[:,:3]

def test():
    rng=np.random.default_rng(20261216)
    length=np.sort(rng.integers(7,576,size=400000))[::-1]
    reference=[]
    for r in range(8):
        at=0
        local=length[r::8]
        while at<len(local):
            width=(int(local[at])+7)//8*8
            count=min(6144//width,len(local)-at,128)
            reference.append((8*at+r,count,width))
            at+=count
    jobs=schedule(length)
    assert jobs==sorted(reference)
    for world in (1,2,3,4,5,6,7,8):
        pieces=[jobs[r::world] for r in range(world)]
        assert sorted(sum(pieces,[]))==jobs
        assert sum(n for p in pieces for _,n,_ in p)==len(length)
    print('fixed eight-way batches PASS',len(length),len(jobs))
if __name__=='__main__':test()
