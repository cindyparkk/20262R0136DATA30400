"""Score the unchanged 400,000 pairs with a freshly restored crossed-query model."""
from safe import *
from reverse_fit import torch,dist,load,MODES
from ce_tax import tensor,inputs
from long_check import prepare,generate,sources
from verify_upper import jobs
from evaluate import paired
import socket

def read(mode):
    assert mode in MODES
    key='queryeval_'+mode
    path=D/(key+'.npy')
    rec=get(EXP/(key+'.json'))
    assert rec['source']==sha(Path(__file__)) and rec['sha']==sha(path)
    assert rec['training']==sha(EXP/('querycross_'+mode+'.json'))
    assert rec['validation']==sha(EXP/'long_both.json') and rec['changes']==get(EXP/'long_both.json')['changes']
    assert rec['order']==sha(ROOT/'verify_upper.py')
    z=np.load(path)
    assert z.shape==(2000,200) and z.dtype==np.float32 and np.isfinite(z).all()
    return z,rec

def scatter(ids,rank,replay,emit):
    guard()
    d=inputs('valid')
    lens=(d[1].cpu().numpy()[:,None]+d[3].cpu().numpy()[ids]).ravel()
    order=np.argsort(-lens,kind='stable')
    sorted_length=lens[order]
    parts=jobs(sorted_length)
    own=[s for s in parts if s[0]%8==rank]
    shard=torch.empty((len(order)//8,640),device='cuda',dtype=torch.int32)
    counts=None
    if not rank:
        data=prepare('valid')
        assert np.array_equal(d[0].cpu().numpy(),data[2]) and np.array_equal(d[2].cpu().numpy(),data[3][:,1:])
        step=512 if replay else 1024
        counts=np.zeros(3,np.int64)
        panel=np.empty((len(order),640),np.int32)
        for i in range(0,len(order),step):
            if i%16384==0:guard()
            ix=order[i:i+step]
            x,ls,*changed=generate(data,ix//200,ids.ravel()[ix],'both')
            assert np.array_equal(ls.sum(1),lens[ix])
            counts+=np.stack(changed,1).sum(0)
            panel[i:i+len(ix)]=x
        counts=counts.tolist()
        assert counts==get(EXP/'long_both.json')['changes']
        emit('changes',counts)
    for i in range(0,len(shard),8192):
        sl=slice(i,min(i+8192,len(shard)))
        blocks=None
        if not rank:blocks=[torch.from_numpy(panel[j::8][sl].copy()).cuda() for j in range(8)]
        dist.scatter(shard[sl],scatter_list=blocks,src=0)
        del blocks
    assert torch.equal(shard.ne(0).sum(1),tensor(sorted_length[rank::8].copy()))
    return order,own,shard,counts

def compare(mode,z):
    ids=stage()['lam']
    y=meta('valid')['target']
    assert not np.intersect1d(y,meta('train')['target']).size
    def top(v):return np.take_along_axis(ids,np.argsort(-v,axis=1,kind='stable')[:,:10],axis=1)
    path=D/'long_both.npy'
    assert sha(path)==get(EXP/'long_both.json')['score']
    ref=top(np.load(path))
    assert r10(ref,y)==get(EXP/'long_both.json')['hits']
    a=top(z)
    info={'original':paired(a,ref,y)}
    for prior in MODES[:MODES.index(mode)]:
        b,cfg=read(prior)
        assert r10(top(b),y)==cfg['hits']
        info[prior]=paired(a,top(b),y)
    return r10(a,y),info

@torch.no_grad()
def run():
    guard()
    mode,run=sys.argv[1:]
    assert mode in MODES
    key='queryeval_'+mode
    replay=run=='verify_'+key
    path=D/(key+'.npy')
    dest=EXP/(run+'.json')
    assert (replay or run==key) and not dest.exists() and path.exists()==replay
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2);torch.cuda.set_device(rank)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    timer=time.monotonic()
    def emit(*a):
        if not rank:print(run,round(time.monotonic()-timer,1),*a,flush=True)
    net,info=load(mode)
    net.cuda().eval()
    ids=stage()['lam']
    order,own,shard,changes=scatter(ids,rank,replay,emit)
    z=torch.full((len(shard),),float('nan'),device='cuda')
    with torch.autocast('cuda',dtype=torch.float16):
        for j,(off,n,width) in enumerate(own):
            if j%128==0:guard()
            if j%512==0:emit('predict',j,len(own))
            s=slice(off//8,off//8+n)
            x=shard[s,:width].contiguous().long()
            z[s]=net(x,x.ne(0))
    assert torch.isfinite(z).all()
    gathered=[torch.empty_like(z) for _ in range(8)]
    dist.all_gather(gathered,z)
    if not rank:
        full=np.empty(ids.shape,np.float32)
        full.ravel()[order]=torch.stack(gathered,1).cpu().numpy().ravel()
        hits,stats=compare(mode,full)
        if not replay:persist(path,full)
        assert np.array_equal(np.load(path),full)
        rec=dict(source=sha(Path(__file__)),training=sha(EXP/('querycross_'+mode+'.json')),
                validation=sha(EXP/'long_both.json'),order=sha(ROOT/'verify_upper.py'),
                changes=changes,score_inputs=sources(),weights=info['value'],sha=sha(path),
                n=len(full),pairs=full.size,hits=hits,comparisons=stats,host=socket.gethostname().split('.')[0])
        if replay:assert rec==read(mode)[1]
        save(dest,rec)
        emit('DONE',hits)
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':run()
