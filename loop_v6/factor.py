"""Separate changes to input, negative selection and interaction head on validation."""
from relation import *
from small_ce import negatives
from evaluate import paired
import inspect
from trial_ce_oof import load_block
import relation

class Plain(Relation):
    def __init__(self):
        super().__init__()
        del self.head['interaction']
    def forward(self,x,m,q):
        h=self.model(input_ids=x,attention_mask=m).last_hidden_state
        return self.head['cls'](self.drop(h[:,0])).squeeze(-1).float()

def verify_loop():
    expected=inspect.getsource(relation.tune).strip().replace('aug=hard(which)','aug=which')
    assert inspect.getsource(tune).strip()==expected

def tune(net,data,idx,gold,rank,world,emit,which):
    assert world in (1,2,4,8)
    aug=which
    assert np.all(aug[:,:,0]==gold[None,:])
    sample_hash=hashlib.sha256(aug.tobytes()).hexdigest()
    groups=gpu(aug)
    base=gpu(idx)
    model=DDP(net,device_ids=[rank],gradient_as_bucket_view=True,broadcast_buffers=False)
    torch.manual_seed(77100+rank)
    params=[p for p in net.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=params,weight_decay=.01),dict(params=list(net.head.parameters()),weight_decay=0.)],
                          lr=2.e-4,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    accum=16//world
    steps=len(idx)//32
    assert steps*32==len(idx)
    history=[]
    for epoch in range(3):
        guard()
        model.train()
        pos=gpu(np.random.default_rng(701+epoch).permutation(len(idx)).reshape(steps,accum,world,2)[:,:,rank,:].copy())
        stats=torch.zeros(3,device='cuda')
        for j in range(steps):
            if j%25==0:guard()
            prog=(epoch*steps+j+1)/(3*steps)
            rate=min(prog/.10,.10+1.-prog)
            for g,v in zip(opt.param_groups,[.0002,.00035]):g['lr']=rate*v
            opt.zero_grad(set_to_none=True)
            for k in range(accum):
                ii=pos[j,k]
                x,m,ql=pack(data,base[ii].repeat_interleave(4),groups[epoch,ii].flatten())
                with model.no_sync() if k+1<accum else contextlib.nullcontext():
                    with torch.autocast('cuda',dtype=torch.float16):
                        z=model(x,m,ql).reshape(2,4)
                    loss=-fn.log_softmax(z,dim=1)[:,0].mean()
                    scale.scale(loss/accum).backward()
                stats[:2]+=torch.stack([loss.detach(),(z.detach().argmax(1)==0).float().mean()])
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            before=scale.get_scale()
            scale.step(opt);scale.update()
            stats[2]+=float(scale.get_scale()<before)
            if j in (0,9) or (j+1)%100==0 or j+1==steps:
                sums=stats.clone();dist.all_reduce(sums)
                assert torch.isfinite(sums).all() and sums[2]<world*15
                result=(sums[:2]/(16*(j+1))).tolist()
                emit('train',epoch+1,j+1,result,int(sums[2]))
        history.append(dict(epoch=epoch+1,train=result,skips=int(sums[2])))
    opt.zero_grad(set_to_none=True)
    return history,sample_hash

def main():
    guard()
    verify_loop()
    mode,key=sys.argv[1:]
    assert mode in ('lexical_cls','nested_cls','lexical_kernel')
    assert key=='factor_'+mode
    dest=EXP/(key+'.json')
    target=D/(key+'.npy')
    assert not dest.exists() and not target.exists()
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==8
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(771)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    idx,gold,query,cand=split_data('valid')
    net=(Plain() if mode.endswith('_cls') else Relation()).cuda()
    n=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert n==(1585920 if mode.endswith('_cls') else 1662817)
    data=device_data()
    begin=time.monotonic()
    def emit(*msg):
        if not rank:print(key,round(time.monotonic()-begin,1),*msg,flush=True)
    choices=hard('valid') if mode.startswith('nested') else negatives(idx,gold)
    other=get(EXP/('relation_valid.json' if mode.startswith('nested') else 'crossfit_valid.json'))
    assert hashlib.sha256(choices.tobytes()).hexdigest()==other['negative_sha']
    emit('ready',len(idx),len(query),n)
    hist,neg=tune(net,data,idx,gold,rank,world,emit,choices)
    path=R/key/'weights.pt'
    if not rank:
        state={k:p.detach().cpu() for k,p in net.named_parameters() if p.requires_grad}
        with path.open('xb') as f:torch.save(state,f)
        restored=torch.load(path,map_location='cpu',weights_only=True)
        assert all(torch.equal(v,restored[k]) and torch.isfinite(v).all() for k,v in state.items())
    dist.barrier()
    scores=infer(net,data,query,cand,rank,world,emit)
    if not rank:
        persist(target,scores)
        assert np.array_equal(np.load(target),scores)
        top=np.take_along_axis(cand,np.argsort(-scores,axis=1,kind='stable')[:,:10],axis=1)
        y=meta('valid')['target']
        save(dest,dict(key=key,src=sha(Path(__file__)),source=sha(ROOT/'relation.py'),sha=sha(target),
             candidates=hashlib.sha256(cand.tobytes()).hexdigest(),params=n,weights=sha(path),n=len(y),hits=r10(top,y),
             history=hist,negative_sha=neg))
        emit('DONE',len(y),r10(top,y))
    dist.barrier();dist.destroy_process_group()

def report():
    guard()
    from trial_relation import load
    out=EXP/'factor_audit.json'
    assert not out.exists()
    ids=stage()['lam']
    y=meta('valid')['target']
    def top(s):
        assert s.shape==ids.shape and np.isfinite(s).all()
        return np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable')[:,:10],1)
    models={'old':top(load_block('valid',ids))}
    v,meta_ce=load('valid',ids)
    models['nested_kernel']=top(v)
    for name in ('lexical_cls','nested_cls','lexical_kernel'):
        key='factor_'+name
        a=get(EXP/(key+'.json'))
        assert a['key']==key and a['src']==sha(Path(__file__)) and a['source']==sha(ROOT/'relation.py')
        assert a['sha']==sha(D/(key+'.npy')) and a['weights']==sha(R/key/'weights.pt')
        assert a['candidates']==hashlib.sha256(ids.tobytes()).hexdigest()
        assert a['negative_sha']==(meta_ce if name.startswith('nested') else get(EXP/'crossfit_valid.json'))['negative_sha']
        models[name]=top(np.load(D/(key+'.npy')))
        assert r10(models[name],y)==a['hits']
    comps=[('lexical_cls','old'),('nested_cls','lexical_cls'),('nested_kernel','nested_cls'),
           ('lexical_kernel','lexical_cls'),('nested_kernel','lexical_kernel')]
    result=dict(hits={k:r10(v,y) for k,v in models.items()},
                changes={a+' vs '+b:paired(models[a],models[b],y) for a,b in comps})
    save(out,result)
    print('factor audit',result)

if __name__=='__main__':
    if sys.argv[1:]==['test']:
        guard();verify_loop()
        net=Plain()
        assert sum(p.numel() for p in net.parameters() if p.requires_grad)==1585920
        print('factor identical loop and head PASS')
    elif sys.argv[1:]==['audit']:report()
    else:main()
