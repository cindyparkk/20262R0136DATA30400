"""Frozen CE intervention: change block selection alone. Evaluate all 400k pairs."""
from safe import *
from relation import torch,dist,Relation,split_data
from trial_relation import load
from evaluate import paired
from mlm_fields import inputs
from window_audit import source,prepare
from window_panel import build,assign
import fixed_batches

@torch.no_grad()
def run():
    guard()
    mode,key=sys.argv[1:]
    code,expected_key={'both':(3,'window_valid'),'review':(2,'window_review'),
                       'product':(1,'window_product')}[mode]
    assert key==expected_key
    dest=EXP/(key+'.json')
    cache=D/(key+'.npy')
    assert not dest.exists() and not cache.exists()
    assert get(EXP/'window_audit.json')['sources']==source()
    rp=get(EXP/'relation_replay.json')
    assert rp['maxdiff']==0 and rp['pairs']==400000
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert 1<=world<=8 and rp['mapping']==sha(ROOT/'fixed_batches.py')
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(771)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*v):
        if rank==0:print(key,round(time.monotonic()-start,1),*v,flush=True)
    _,_,idx,cand=split_data('valid')
    before,info=load('valid',cand)
    assert rp['model']==info['saved']
    docs,qs=inputs()
    qs=qs[16000:]
    assert np.array_equal(idx,meta('valid')['idx'])
    order,_,_,lens=assign(qs,docs,cand,8)
    model=Relation()
    ck=torch.load(R/'relation_valid/weights.pt',map_location='cpu',weights_only=True)
    tr={k:p for k,p in model.named_parameters() if p.requires_grad}
    assert tr.keys()==ck.keys()
    for k,p in tr.items():p.copy_(ck[k])
    model=model.cuda().eval()
    emit('ready',len(idx),cand.size)
    part=torch.empty((cand.size,577),device='cuda',dtype=torch.int32)
    if rank==0:
        obj,_=prepare(idx)
        panel,ix,length,mask_changed=build(obj,qs,docs,cand,8,True,code)
        changed=int(mask_changed.sum())
        assert np.array_equal(order,ix) and np.array_equal(lens,length)
        assert len(panel)==cand.size and 0<changed<cand.size
        part.copy_(torch.from_numpy(panel))
        del panel,obj
        emit('changed',changed)
    dist.broadcast(part,0)
    expected=torch.as_tensor(lens.copy(),device='cuda')
    for j in range(0,cand.size,8192):
        assert torch.equal(part[j:j+8192,:576].ne(0).sum(1),expected[j:j+8192])
    def make(ix,w):
        x=part[ix,:w].contiguous().long()
        qlen=part[ix,576:].contiguous().long()
        mask=torch.arange(w,device='cuda')[None,:]<expected[ix,None]
        return x,mask,qlen
    result=fixed_batches.run(model,lens,rank,world,make,emit)
    if not rank:
        guard()
        y=meta('valid')['target']
        current=np.empty(cand.shape,np.float16)
        current.ravel()[order]=result[:,0]
        def rank10(s):
            return np.take_along_axis(cand,np.argsort(-s,axis=1,kind='stable')[:,:10],axis=1)
        ref=rank10(before)
        cur=rank10(current)
        assert r10(ref,y)==rp['hits']
        assert np.array_equal(current[~mask_changed],before[~mask_changed])
        persist(cache,current)
        assert np.array_equal(current,np.load(cache))
        report=dict(mode=mode,pairs=cand.size,changed=changed,reference=r10(ref,y),hits=r10(cur,y),change=paired(cur,ref,y),
                    sha=sha(cache),checkpoint=info['saved'],source=sha(Path(__file__)),preprocess=source(),
                    panel=sha(ROOT/'window_panel.py'),mapping=sha(ROOT/'fixed_batches.py'),world=world)
        save(dest,report)
        emit('DONE',report['reference'],report['hits'],report['change'])
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':run()
