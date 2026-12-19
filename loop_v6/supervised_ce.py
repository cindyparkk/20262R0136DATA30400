"""Validation-only initialization from the original train-split task checkpoint."""
from safe import *
from near_ce import plan,verify_loop,Plain,torch,dist,tune,device_data,infer,digest,paired,split_data
from ce_train import CrossEncoder

ORIGIN=V1/'runs/ce/epoch2.pt'

def check_train(idx,y):
    fit=meta('train')
    assert len(y)==16000 and np.array_equal(idx,fit['idx']) and np.array_equal(y,fit['target'])
    assert not np.intersect1d(y,meta('valid')['target']).size
    archive=V1/'cache/groups.npy'
    a=np.load(archive)
    assert a.shape==(3,16000,8) and (a[:,:,0]==y[None,:]).all()
    assert digest(a)==get(V1/'exports/sampling.json')['groups_sha']
    for p in a:check(p)
    return digest(a)

def initialize(net,idx,y):
    check_train(idx,y)
    src=sha(ORIGIN)
    assert get(ORIGIN.with_suffix('.json'))['sha']==src==get(EXP/'trial_ce_plain.json')['source']
    before=torch.load(ORIGIN,map_location='cpu',weights_only=True)
    used=set()
    with torch.no_grad():
        for k,p in net.named_parameters():
            if '.left.' in k or '.right.' in k:
                assert p.requires_grad
                if '.right.' in k:assert torch.count_nonzero(p)==0
                continue
            name=k.replace('.base.','.').replace('head.cls.','head.')
            assert name in before and name not in used
            v=before[name]
            assert v.shape==p.shape and torch.isfinite(v).all()
            p.copy_(v)
            used.add(name)
    # Some backbones include non-parameter buffers in state_dict.
    buffers=dict(net.named_buffers())
    for name in before.keys()-used:
        assert name in buffers and torch.equal(buffers[name],before[name])
    return src

def test():
    guard()
    verify_loop()
    torch.set_num_threads(2)
    torch.manual_seed(771)
    net=Plain()
    idx,y,q,ids=split_data('valid')
    initialize(net,idx,y)
    net.eval()
    original=CrossEncoder()
    original.load_state_dict(torch.load(ORIGIN,map_location='cpu',weights_only=True),strict=True)
    original.eval()
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==1585920
    with torch.no_grad():
        x=torch.randint(104,999,(8,64))
        x[:,0]=101
        x[:,30]=102
        x[:,-1]=102
        m=torch.ones_like(x,dtype=torch.bool)
        pred=net(x,m,torch.full((8,1),31))
        assert torch.equal(original(x,m),pred) and torch.isfinite(pred).all()
    try:check_train(idx[:-1],y[:-1])
    except AssertionError:pass
    else:raise AssertionError('partial initialization should fail')
    print('exact warm start and restricted training split PASS',len(y),len(q),len(pred))

def run():
    guard()
    mode,key=sys.argv[1:]
    assert mode=='cls' and key=='supervised_cls'
    out=EXP/(key+'.json')
    cache=D/(key+'.npy')
    assert not out.exists() and not cache.exists()
    rank=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE'])
    assert world==8
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(771)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    begin=time.monotonic()
    def emit(*items):
        if not rank:print(key,round(time.monotonic()-begin,1),*items,flush=True)
    if not rank:
        choices,idx,y,query,ids,meta_neg=plan(mode)
        g=torch.as_tensor(choices,device='cuda',dtype=torch.int32)
    else:
        verify_loop()
        idx,y,query,ids=split_data('valid')
        g=torch.empty((3,16000,4),device='cuda',dtype=torch.int32)
    dist.broadcast(g,0)
    groups=g.cpu().numpy()
    cfg=get(EXP/'near_audit.json')['profiles']['valid']
    assert digest(groups)==cfg['sha']
    torch.manual_seed(771)
    net=Plain()
    warm=initialize(net,idx,y)
    net=net.cuda()
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert params==(1585920 if mode=='cls' else 1662817)
    data=device_data()
    emit('ready',len(idx),len(query),params)
    hist,neg=tune(net,data,idx,y,rank,world,emit,groups)
    assert neg==cfg['sha']
    path=R/key/'weights.pt'
    if rank==0:
        state={k:p.detach().cpu() for k,p in net.named_parameters() if p.requires_grad}
        with path.open('xb') as f:torch.save(state,f)
        loaded=torch.load(path,map_location='cpu',weights_only=True)
        assert state.keys()==loaded.keys() and all(torch.equal(state[k],v) and torch.isfinite(v).all()
                                                  for k,v in loaded.items())
    dist.barrier()
    z=infer(net,data,query,ids,rank,world,emit)
    if not rank:
        guard()
        assert np.isfinite(z).all() and z.shape==(2000,200)
        def top(x):return np.take_along_axis(ids,np.argsort(-x,axis=1,kind='stable')[:,:10],1)
        ctl='near_cls'
        info=get(EXP/(ctl+'.json'))
        assert info['source']==sha(ROOT/'near_ce.py') and info['world']==world
        assert info['negative_sha']==meta_neg['sha']==neg and digest(ids)==info['candidates']
        assert info['sha']==sha(D/(ctl+'.npy'))
        baseline=top(np.load(D/(ctl+'.npy')))
        output=top(z)
        truth=meta('valid')['target']
        assert r10(baseline,truth)==info['hits']
        assert not np.intersect1d(y,truth).size
        change=paired(output,baseline,truth)
        persist(cache,z)
        assert np.array_equal(z,np.load(cache))
        save(out,dict(mode=mode,reference=ctl,warm=warm,init=sha(ORIGIN.with_suffix('.json')),groups=check_train(idx,y),source=sha(Path(__file__)),sha=sha(cache),n=len(truth),world=world,
                  weights=sha(path),audit=sha(EXP/'near_audit.json'),negative_sha=neg,history=hist,candidates=digest(ids),
                  dependencies=[sha(ROOT/n) for n in ('near_negative.py','factor.py','relation.py')],
                  hits=r10(output,truth),vs_control=change))
        emit('DONE',r10(output,truth),change)
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
