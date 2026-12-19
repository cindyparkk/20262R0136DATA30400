"""Generate the second CE scores for stacking with the review window selected per product.
Compare each model against its own unmodified input, using the same batch positions.
"""
from safe import *
from relation import Relation,device_data,pack,tune,torch,dist,gpu,split_data
from trial_relation import load
from window_audit import prepare,source
from window_panel import build,assign
from fixed_batches import schedule
from nested import digest,hard
from view_dual import parts
from mlm_fields import inputs
from evaluate import paired
import socket,gc

def sources():
    assert get(EXP/'window_audit.json')['sources']==source()
    return dict(pre=source(),code={n:sha(ROOT/(n+'.py')) for n in ['window_fold','window_panel',
        'fixed_batches','nested','small_ce','mlm_fields','relation','trial_relation','view_dual']},
        prior=sha(EXP/'relation_audit.json'),valid=sha(EXP/'window_review.json'))

def dataset(tag):
    guard()
    assert tag in ('0','1','2','3')
    idx,gold,q,ids=split_data(tag)
    fit,held,cand=parts(tag)
    t=meta('train')
    assert np.array_equal(q,t['idx'][held]) and np.array_equal(ids,cand)
    assert np.array_equal(t['idx'][fit],idx) and np.array_equal(t['target'][fit],gold)
    assert not np.intersect1d(gold,t['target'][held]).size
    original,r=load(tag,ids)
    assert r['negative_sha']==digest(hard(tag))
    a=get(EXP/'relation_audit.json')
    assert a['covered']==16000 and a['src']==sha(ROOT/'relation.py')
    assert stats(ids,original,t['target'][held])[0]==a['results'][int(tag)]['hits']
    return idx,gold,q,held,ids,original,r

def stats(cand,z,y):
    assert np.isfinite(z).all() and z.shape==cand.shape
    p=np.take_along_axis(cand,np.argsort(-z,axis=1,kind='stable')[:,:10],axis=1)
    return r10(p,y),p

def partition(held,ids):
    docs,qs=inputs()
    qs=qs[held]
    order,local,di,length=assign(qs,docs,ids,8)
    jobs=schedule(length)
    assert len(order)==800000 and np.array_equal(di,ids.ravel()[order])
    for r in range(8):
        where=np.concatenate([np.arange(i,i+8*n,8) for i,n,w in jobs if i%8==r])
        assert np.array_equal(where,np.arange(r,len(order),8))
    return docs,qs,order,local,di,length,jobs

@torch.no_grad()
def infer(net,data,q,held,ids,rank,emit):
    net.eval()
    docs,qs,order,local,di,length,jobs=partition(held,ids)
    items=[a for a in jobs if a[0]%8==rank]
    shard=torch.empty((len(order)//8,578),device='cuda',dtype=torch.int32)
    if rank==0:
        blocks,_=prepare(q)
        panel,ix,l,changed=build(blocks,qs,docs,ids,8,True,2)
        assert np.array_equal(ix,order) and np.array_equal(l,length) and 0<changed.sum()<changed.size
        changed_sorted=changed.ravel()[order]
        emit('changed',int(changed.sum()),len(order))
        del blocks
    for start in range(0,len(shard),8192):
        guard()
        sl=slice(start,min(len(shard),start+8192))
        chunks=None
        if not rank:
            chunks=[torch.from_numpy(np.column_stack((panel[i::8][sl],changed_sorted[i::8][sl]))).cuda() for i in range(8)]
        dist.scatter(shard[sl],scatter_list=chunks,src=0)
        del chunks
    if not rank:del panel
    assert torch.equal(shard[:,:576].ne(0).sum(1),gpu(length[rank::8].copy()))
    qi=gpu(q[local[rank::8]])
    prod=gpu(di[rank::8].copy())
    changed_here=shard[:,577].bool().cpu().numpy()
    need=[changed_here[i//8:i//8+n].any() for i,n,_ in items]
    z=torch.full((len(shard),2),float('nan'),device='cuda',dtype=torch.float16)
    emit('ready',len(items),int(sum(need)))
    with torch.autocast('cuda',dtype=torch.float16):
        for j,(off,n,width) in enumerate(items):
            if j%128==0:
                guard()
                if j%512==0:emit('predict',j,len(items))
            s=slice(off//8,off//8+n)
            front,mask,ql=pack(data,qi[s],prod[s],width)
            z[s,0]=net(front,mask,ql).half()
            if need[j]:
                x=shard[s,:width].contiguous().long()
                z[s,1]=net(x,mask,ql).half()
            else:z[s,1]=z[s,0]
    assert torch.isfinite(z).all()
    gathered=[torch.empty_like(z) for _ in range(8)]
    dist.all_gather(gathered,z)
    if not rank:
        raw=np.empty((*ids.shape,2),np.float16)
        raw.reshape(-1,2)[order]=torch.stack(gathered,1).reshape(-1,2).cpu().numpy()
        assert np.array_equal(raw[~changed,0],raw[~changed,1])
        return raw[:,:,0].astype('float32'),raw[:,:,1].astype('float32'),int(changed.sum())

def run():
    guard()
    tag,key=sys.argv[1:]
    path=D/(key+'.npy')
    dest=EXP/(key+'.json')
    assert key=='window_fold_'+tag and not path.exists() and not dest.exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(771)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*s):
        if not rank:print(key,round(time.monotonic()-start,1),*s,flush=True)
    idx,gold,q,held,ids,original,prior=dataset(tag)
    net=Relation().cuda()
    data=device_data()
    emit('ready',len(idx),len(q))
    history,neg=tune(net,data,idx,gold,rank,8,emit,tag)
    assert neg==prior['negative_sha']
    if not rank:
        h=hashlib.sha256()
        for name,p in net.named_parameters():
            if p.requires_grad:
                a=p.detach().cpu().numpy()
                assert np.isfinite(a).all()
                h.update(name.encode());h.update(a.tobytes())
        equal=h.hexdigest()==prior['weights']
        emit('weights_match',equal)
    gc.collect();torch.cuda.empty_cache();dist.barrier()
    pair=infer(net,data,q,held,ids,rank,emit)
    if not rank:
        base,new,changed=pair
        y=meta('train')['target'][held]
        old_hits,o=stats(ids,original,y)
        before,b=stats(ids,base,y)
        hits,a=stats(ids,new,y)
        diff=int((base!=original).sum())
        guard()
        persist(path,new.astype('float16'))
        assert np.array_equal(np.load(path),new)
        info=dict(source=sources(),tag=tag,n=len(q),pairs=ids.size,fit=digest(idx),held=digest(held),
            candidates=digest(ids),negative_sha=neg,prior=prior['sha'],history=history,training=len(idx),
            host=socket.gethostname().split('.')[0],weights=h.hexdigest(),weights_match=equal,
            repeated_diff=diff,changed=changed,old=old_hits,baseline=before,hits=hits,vs_same=paired(a,b,y),
            vs_prior=paired(a,o,y),control=digest(base),sha=sha(path))
        save(dest,info)
        emit('DONE',old_hits,before,hits,diff)
    dist.barrier();dist.destroy_process_group()

def test():
    sources()
    for tag in '0123':
        idx,gold,q,held,ids,z,prior=dataset(tag)
        docs,qs,order,local,di,length,jobs=partition(held,ids)
        if tag=='0':
            blocks,_=prepare(q[:24])
            panel,ix,l,ch=build(blocks,qs[:24],docs,ids[:24],8,True,2)
            assert panel.shape==(4800,577) and 0<ch.sum()<ch.size
            shards=[np.column_stack((panel[i::8],ch.ravel()[ix][i::8])) for i in range(8)]
            assert shards[0].dtype==np.int32
            assert np.array_equal(np.stack(shards,1).reshape(-1,578)[:,577],ch.ravel()[ix])
        print('window_fold passed',tag,len(idx),len(held),ids.size,len(jobs),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
