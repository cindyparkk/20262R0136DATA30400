"""Cross-fit the CE with one near-positive and two lexical negatives, strict nested rank mining."""
from safe import *
from factor import tune,Plain,verify_loop
from relation import torch,dist,infer,device_data,split_data
from near_negative import prepare,digest
from trial_ce_oof import load_block
from trial_relation import load
from evaluate import paired

def plan(tag):
    guard()
    verify_loop()
    assert tag in ('0','1','2','3')
    cfg=get(EXP/'near_audit.json')
    assert cfg['script']==sha(ROOT/'near_negative.py')
    assert cfg['sources']==[sha(ROOT/n) for n in ('small_ce.py','nested.py')]
    idx,gold,query,cand=split_data(tag)
    train=meta('train');f=np.load(V1/'cache/folds.npy')
    held=f==int(tag)
    assert np.array_equal(train['idx'][held],query) and np.array_equal(train['idx'][~held],idx)
    assert (len(idx),len(query))==(12000,4000) and not np.intersect1d(gold,train['target'][held]).size
    return idx,gold,query,cand,cfg['profiles'][tag]

def groups(tag,gold,cfg):
    a,report=prepare(tag)
    assert report==cfg and a.shape==(3,12000,4) and a.dtype==np.int32
    assert (a[:,:,0]==gold[None,:]).all()
    return a

def results(tag,cand,z):
    f=np.load(V1/'cache/folds.npy')
    y=meta('train')['target'][f==int(tag)]
    assert cand.shape==z.shape==(4000,200) and np.isfinite(z).all()
    def top(s):return np.take_along_axis(cand,np.argsort(-s,axis=1,kind='stable')[:,:10],1)
    pred=top(z)
    a=top(load_block(tag,cand))
    b=top(load(tag,cand)[0])
    return dict(hits=r10(pred,y),prior=[r10(a,y),r10(b,y)],vs_cls=paired(pred,a,y),vs_kernel=paired(pred,b,y))

def main():
    guard()
    tag,key=sys.argv[1:]
    assert key=='near_fold'+tag
    dest=EXP/(key+'.json')
    path=D/(key+'.npy')
    assert not dest.exists() and not path.exists()
    rank=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE'])
    assert world==8
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(771)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    begin=time.monotonic()
    def emit(*msg):
        if not rank:print(key,round(time.monotonic()-begin,1),*msg,flush=True)
    idx,gold,query,cand,cfg=plan(tag)
    if not rank:a=torch.as_tensor(groups(tag,gold,cfg),device='cuda')
    else:a=torch.empty((3,12000,4),dtype=torch.int32,device='cuda')
    dist.broadcast(a,0)
    aug=a.cpu().numpy()
    assert digest(aug)==cfg['sha']
    torch.manual_seed(771)
    net=Plain().cuda()
    n=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert n==1585920
    data=device_data()
    emit('ready',n,len(idx),len(query))
    history,negative=tune(net,data,idx,gold,rank,world,emit,aug)
    assert negative==cfg['sha']
    if not rank:
        h=hashlib.sha256()
        for k,p in net.named_parameters():
            if p.requires_grad:
                v=p.detach().cpu()
                assert torch.isfinite(v).all()
                h.update(k.encode());h.update(v.numpy().tobytes())
    dist.barrier()
    z=infer(net,data,query,cand,rank,world,emit)
    if not rank:
        guard()
        metrics=results(tag,cand,z)
        persist(path,z)
        assert np.array_equal(np.load(path),z)
        save(dest,dict(tag=tag,fit=digest(idx),held=digest(query),cand=digest(cand),weights=h.hexdigest(),
              history=history,negative_sha=negative,sha=sha(path),audit=sha(EXP/'near_audit.json'),
              sources={k:sha(ROOT/(k+'.py')) for k in ('near_fold','near_negative','factor','relation','nested')},
              **metrics))
        emit('DONE',metrics['hits'],metrics['prior'])
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    if sys.argv[1:]==['test']:
        for tag in '0123':
            idx,gold,query,cand,cfg=plan(tag)
            groups(tag,gold,cfg)
            m=results(tag,cand,load_block(tag,cand))
            assert m['hits']==m['prior'][0] and m['vs_cls']['won']==m['vs_cls']['lost']==0
        print('four outer folds, inner exclusion, evaluator control PASS')
    else:main()
