"""Fit the same three-epoch nested CE with pair-specific windows, then evaluate separately."""
from relation import *
import relation,inspect
from window_audit import prepare,source,check_prefix
from window_panel import build,assign
from evaluate import paired
from trial_relation import load
from view_dual import parts,digest
import fixed_batches

OLD='x,m,ql=pack(data,base[ii].repeat_interleave(4),groups[epoch,ii].flatten())'
NEW='x,m,ql=unpack(data[epoch,ii].reshape(-1,577))'

def unpack(packed):
    x=packed[:,:576].contiguous().long()
    return x,x!=0,packed[:,576:].contiguous().long()

def verify_loop():
    a=inspect.getsource(relation.tune).strip()
    assert a.count(OLD)==1 and a.replace(OLD,NEW)==inspect.getsource(tune).strip()

def make_inputs(blocks,q,d,groups,emit):
    assert groups.shape==(3,len(q),4)
    pairs=groups.ravel()
    ix=np.tile(np.repeat(np.arange(len(q),dtype='int32'),4),3)
    out=np.empty((len(ix),577),np.int32)
    changes=0
    for i in range(0,len(ix),2048):
        guard()
        qr=ix[i:i+2048]
        dr=pairs[i:i+2048]
        raw,before=blocks.make(qr,dr,0)
        check_prefix(blocks,raw,before,qr,dr,q,d)
        selected,length=blocks.make(qr,dr,3)
        assert np.array_equal(before,length)
        changes+=int((selected!=raw).any(1).sum())
        out[i:i+len(qr),:576]=selected
        out[i:i+len(qr),576]=length[:,0]
    out=out.reshape(3,len(q),4,577)
    # The same positive pair must be encoded identically at all epochs.
    assert np.array_equal(out[0,:,0],out[1,:,0]) and np.array_equal(out[0,:,0],out[2,:,0])
    assert 0<changes<len(ix)
    emit('prepared',len(ix),changes)
    return out

def test():
    guard()
    verify_loop()
    from key_windows import Blocks,reference
    r=np.random.default_rng(1731)
    def raw(k):return r.integers(104,2400,k).tolist()
    reviews=[[raw(int(r.integers(20,180))) for j in range(5)] for i in range(182)]
    docs=[raw(int(r.integers(8,460))) for i in range(100)]
    weights=np.zeros(30528,'float32')
    weights[104:]=r.integers(1,120,len(weights)-104)
    tokens=Blocks(reviews,docs,weights)
    q=np.stack([reference(a,[],weights,0)[:384] for a in reviews])
    for i in range(len(q)):q[i,min(384,sum(map(len,reviews[i]))+6):]=0
    d=np.array([[101]+s[:190]+[102]+[0]*max(0,190-len(s)) for s in docs],np.int32)
    groups=r.integers(0,len(docs),size=(3,len(q),4))
    groups[:,:,0]=groups[0,:,0]
    data=torch.from_numpy(make_inputs(tokens,q,d,groups,print))
    for ep in range(3):
        for i in range(2,len(q),17):
            x,m,l=unpack(data[ep,i])
            assert m.sum(1).min()>0 and x.shape==(4,576)
            for j,doc in enumerate(groups[ep,i]):
                a=reference(reviews[i],docs[doc],weights,3)
                assert np.array_equal(x[j].numpy(),a)
                assert l[j,0].item()==np.count_nonzero(q[i])
    print('identical optimization loop, packing, masking, constant positives PASS')

def tune(net,data,idx,gold,rank,world,emit,which):
    assert world in (1,2,4,8)
    aug=hard(which)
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
                x,m,ql=unpack(data[epoch,ii].reshape(-1,577))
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

def config(tag):
    idx,y,query,ids=split_data(tag)
    fit,held,cand=parts(tag)
    assert np.array_equal(ids,cand)
    assert not np.intersect1d(idx,query).size and not np.intersect1d(fit,held).size
    assert np.array_equal(idx,meta('train')['idx'][fit])
    blocks=hard(tag)
    info=get(EXP/f'relation_{tag}.json')
    assert info['cand']==digest(ids) and info['negative_sha']==digest(blocks)
    assert info['mining']==sha(ROOT/'nested.py')
    assert get(EXP/'window_valid.json')['preprocess']==source()
    return idx,y,query,ids,fit,held,blocks

def fit_model(tag,key,net,rank,world,emit):
    idx,y,query,ids,fit,held,blocks=config(tag)
    out=EXP/(key+'.json')
    path=R/key/'weights.pt'
    assert not path.exists() and not out.exists()
    data=torch.empty((3,len(idx),4,577),device='cuda',dtype=torch.int32)
    if not rank:
        tokens,_=prepare(idx)
        d,q=inputs()
        array=make_inputs(tokens,q[fit],d,blocks,emit)
        data.copy_(torch.from_numpy(array))
        del tokens,d,q,array
    dist.broadcast(data,0)
    hist,neg=tune(net,data,idx,y,rank,world,emit,tag)
    if not rank:
        assert neg==digest(blocks)
        weights={k:v.detach().cpu() for k,v in net.named_parameters() if v.requires_grad}
        assert all(torch.isfinite(v).all() for v in weights.values())
        with path.open('xb') as f:torch.save(weights,f)
        other=torch.load(path,map_location='cpu',weights_only=True)
        assert weights.keys()==other.keys() and all(torch.equal(weights[k],p) for k,p in other.items())
        save(out,dict(tag=tag,world=world,code=sha(Path(__file__)),relation=sha(ROOT/'relation.py'),preprocess=source(),
             params=sha(path),history=hist,fit=digest(fit),held=digest(held),cand=digest(ids),negative_sha=neg))
        emit('DONE',len(fit),len(held),sum(v['skips'] for v in hist))

@torch.no_grad()
def predict(tag,key,net,rank,world,emit):
    idx,y,query,ids,fit,held,blocks=config(tag)
    replay=key=='verify_selected_valid'
    target=D/f'selected_{tag}.npy'
    out=EXP/(key+'.json')
    assert not out.exists() and target.exists()==replay
    name='windowfit_'+tag
    path=R/name/'weights.pt'
    m=get(EXP/(name+'.json'))
    assert m['code']==sha(Path(__file__)) and m['params']==sha(path) and m['preprocess']==source()
    assert m['relation']==sha(ROOT/'relation.py') and m['negative_sha']==digest(blocks)
    assert m['fit']==digest(fit) and m['held']==digest(held) and m['cand']==digest(ids)
    params={k:v for k,v in net.named_parameters() if v.requires_grad}
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert params.keys()==ck.keys()
    for k,p in params.items():p.copy_(ck[k])
    net.eval()
    docs,qs=inputs()
    qs=qs[held]
    order,_,_,lens=assign(qs,docs,ids,8)
    part=torch.empty((ids.size,577),device='cuda',dtype=torch.int32)
    if not rank:
        obj,_=prepare(query)
        panel,ix,length,changed=build(obj,qs,docs,ids,8,True,3)
        assert np.array_equal(order,ix) and np.array_equal(lens,length)
        if tag=='valid':assert int(changed.sum())==get(EXP/'window_valid.json')['changed']
        part.copy_(torch.from_numpy(panel))
        del panel,obj
        emit('changed',int(changed.sum()))
    dist.broadcast(part,0)
    def make(ix,w):
        x=part[ix,:w].contiguous().long()
        return x,x.ne(0),part[ix,576:].contiguous().long()
    scores=fixed_batches.run(net,lens,rank,world,make,emit)
    if not rank:
        raw=np.empty(ids.shape,np.float16)
        raw.ravel()[order]=scores[:,0]
        if replay:
            assert np.array_equal(raw,np.load(target))
        else:
            persist(target,raw)
            assert np.array_equal(raw,np.load(target))
        truth=meta('valid')['target'] if tag=='valid' else meta('train')['target'][held]
        assert not np.intersect1d(y,truth).size
        def top(s):return np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable')[:,:10],1)
        chosen=top(raw)
        prior,_=load(tag,ids)
        result=dict(tag=tag,n=len(truth),hits=r10(chosen,truth),vs_prior=paired(chosen,top(prior),truth),sha=sha(target),
                    training=sha(EXP/(name+'.json')),script=sha(Path(__file__)),mapping=sha(ROOT/'fixed_batches.py'))
        if tag=='valid':
            assert sha(D/'window_valid.npy')==get(EXP/'window_valid.json')['sha']
            result['vs_frozen']=paired(chosen,top(np.load(D/'window_valid.npy')),truth)
        if replay:
            assert result==get(EXP/'selected_valid.json')
            result['equal']=True
        save(out,result)
        emit('DONE',result['hits'],result['vs_prior'])

def main():
    guard()
    verify_loop()
    tag,key=sys.argv[1:]
    assert tag in ('0','1','2','3','valid')
    train=key=='windowfit_'+tag
    assert train or key=='selected_'+tag or (tag=='valid' and key=='verify_selected_valid')
    rank=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE'])
    assert (world in (4,8) if train else 1<=world<=8)
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.manual_seed(771)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    begin=time.monotonic()
    def emit(*msgs):
        if rank==0:print(key,round(time.monotonic()-begin,1),*msgs,flush=True)
    net=Relation().cuda()
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==1662817
    emit('ready',world)
    (fit_model if train else predict)(tag,key,net,rank,world,emit)
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:main()
