"""Controlled sampling experiment with the matched factor training loop."""
from safe import *
from factor import Plain,tune,verify_loop
from relation import Relation,torch,dist,split_data,infer,device_data
from near_negative import prepare,digest
from evaluate import paired

def plan(mode):
    verify_loop()
    assert mode in ('cls','kernel')
    cfg=get(EXP/'near_audit.json')
    assert cfg['script']==sha(ROOT/'near_negative.py')
    assert cfg['sources']==[sha(ROOT/n) for n in ('small_ce.py','nested.py')]
    idx,y,query,ids=split_data('valid')
    choices,summary=prepare('valid')
    assert summary==cfg['profiles']['valid']
    assert not np.intersect1d(idx,query).size
    assert (choices[:,:,0]==y[None,:]).all()
    assert choices.shape==(3,16000,4)
    return choices,idx,y,query,ids,summary

def run():
    guard()
    mode,key=sys.argv[1:]
    assert key=='near_'+mode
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
    net=(Plain() if mode=='cls' else Relation()).cuda()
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
        ctl='factor_lexical_'+mode
        info=get(EXP/(ctl+'.json'))
        assert info['src']==sha(ROOT/'factor.py') and info['params']==params
        assert info['negative_sha']==meta_neg['lex'] and digest(ids)==info['candidates']
        assert info['sha']==sha(D/(ctl+'.npy'))
        baseline=top(np.load(D/(ctl+'.npy')))
        output=top(z)
        truth=meta('valid')['target']
        assert r10(baseline,truth)==info['hits']
        assert not np.intersect1d(y,truth).size
        change=paired(output,baseline,truth)
        persist(cache,z)
        assert np.array_equal(z,np.load(cache))
        save(out,dict(mode=mode,reference=ctl,source=sha(Path(__file__)),sha=sha(cache),n=len(truth),world=world,
                  weights=sha(path),audit=sha(EXP/'near_audit.json'),negative_sha=neg,history=hist,candidates=digest(ids),
                  dependencies=[sha(ROOT/n) for n in ('near_negative.py','factor.py','relation.py')],
                  hits=r10(output,truth),vs_control=change))
        emit('DONE',r10(output,truth),change)
    dist.barrier();dist.destroy_process_group()

if __name__=='__main__':
    if sys.argv[1:]==['test']:
        guard()
        g,*_=plan('cls')
        assert g.dtype==np.int32
        print('near matched sampling replay PASS',g.shape)
    else:run()
