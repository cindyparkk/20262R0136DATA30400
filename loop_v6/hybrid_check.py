"""Audit atomic accumulation and create a reproducible validation inference."""
from hybrid import *
from pathlib import Path
import hybrid

def stable(x,importance,scale):
    w=fn.softplus(importance.float())*scale[x]
    blank=w.new_zeros((len(x),len(scale)))
    peak=blank.scatter_reduce(1,x,w,reduce='amax',include_self=True)
    mass=blank.double().scatter_add_(1,x,w.double()).float()
    return fn.normalize(.75*peak+.25*mass,dim=1,eps=1.e-5)

def delta(a,b):
    err=np.abs(a.astype('float32')-b.astype('float32'))
    return [dict(nonzero=int((v!=0).sum()),maximum=float(v.max()),mean=float(v.mean()))
            for v in (err[:,:,0],err[:,:,1])]

@torch.no_grad()
def main():
    guard()
    tag,key=sys.argv[1:]
    replay=key=='verify_stable_hybrid_valid'
    assert tag=='valid' and (replay or key=='stable_hybrid_valid')
    out=EXP/(key+'.json')
    cache=D/'stable_hybrid_valid.npy'
    assert not out.exists() and cache.exists()==replay
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2)
    torch.cuda.set_device(rank);torch.manual_seed(910)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*items):
        if rank==0:print(key,round(time.monotonic()-start,1),*items,flush=True)
    fit,held,ids=parts(tag)
    ref=get(EXP/'hybrid_valid.json')
    assert ref['world']==world==8 and ref['script']==sha(ROOT/'hybrid.py')
    assert [ref[s] for s in ('fit','held','candidates')]==[digest(m) for m in (fit,held,ids)]
    path=R/'hybrid_valid'/'weights.pt'
    assert ref['weights']==sha(path) and ref['cache']==sha(D/'hybrid_valid.npy')
    docs,qs=inputs()
    model=Hybrid(priors(docs)).cuda()
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    stored=torch.load(path,map_location='cpu',weights_only=True)
    assert stored.keys()==params.keys()
    for n,p in params.items():p.copy_(stored[n])
    counter=torch.zeros(3,dtype=torch.long,device='cuda')
    def inspect(x,w,s):
        base=stable(x,w,s)
        if counter_local[0]<12:
            counter_local[0]+=1
            a=lexical(x,w,s)
            b=lexical(x,w,s)
            counter[0]+=(a!=b).sum()
            counter[1]+=(base!=stable(x,w,s)).sum()
            counter[2]+=(a!=base).sum()
        return base
    counter_local=[0]
    hybrid.lexical=inspect
    dp,qp=[torch.as_tensor(a,dtype=torch.long,device='cuda') for a in (docs,qs)]
    emit('encode',len(held))
    de=represent(model,dp,1,rank,world)
    qe=represent(model,qp[held],0,rank,world)
    dist.all_reduce(counter)
    if not rank:
        emit('atomic repeat, stable repeat, changed',counter.tolist())
        assert int(counter[1])==0
        y=meta('valid')['target']
        assert not np.intersect1d(meta('train')['target'][fit],y).size
        guard()
        result,metrics,extra=score(qs[held],docs,qe,de,ids,y)
        old=np.load(D/'hybrid_valid.npy')
        err=delta(result,old)
        emit('difference',err)
        emit('metrics',metrics,extra)
        assert metrics==ref['metrics'] and extra==ref['extra']
        assert err[0]['maximum']==0 and err[1]['maximum']<=.0005
        def top(s):
            return np.argsort(-s.astype('float32').sum(axis=2),axis=1,kind='stable')[:,:10]
        equal=int((top(old)==top(result)).all(1).sum())
        if replay:
            prev=get(EXP/'stable_hybrid_valid.json')
            assert prev['source']==sha(Path(__file__)) and prev['cache']==sha(cache)
            emit('repeat',delta(result,np.load(cache)))
            assert np.array_equal(result,np.load(cache))
        else:
            persist(cache,result)
        assert np.array_equal(result,np.load(cache))
        save(out,dict(source=sha(Path(__file__)),base=sha(EXP/'hybrid_valid.json'),cache=sha(cache),
                      metrics=metrics,extra=extra,repeated=counter.tolist(),difference=err,
                      original_same_top10=equal,equal=replay,n=len(held)))
        emit('DONE',equal,replay)
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':main()
