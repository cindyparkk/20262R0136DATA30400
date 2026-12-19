"""Strict OOF cross-encoder with a final adapter learned on balanced within-leaf negatives."""
from safe import *
from controlled_fit import strict,torch,nn,fn,gpu,DDP,dist,contextlib,checksum,state,loss,predict
from strict_cascade import configuration,scope,dual,ce_model,score,summary,fetch,CrossEncoder
from small_ce import Adapter
from nested_quartets import verified,digest,TAGS
from long_check import generate
from evaluate import paired
from datetime import timedelta
import strict_select as local
import gc,socket

def source():
    return dict(pretrain=configuration(),sampling=sha(EXP/'nested_quartets.json'),
        code={k:sha(ROOT/(k+'.py')) for k in ('nested_adapter','nested_quartets','controlled_fit','small_ce','reverse_fit',
              'strict_cascade','strict_select','aligned_audit','distractor_fit')})

def attach(net):
    net.model.requires_grad_(False)
    torch.manual_seed(771)
    for layer in net.model.encoder.layers:
        for obj,keys in [(layer.attn,['Wqkv','out_proj']),(layer.mlp,['fc11','fc12','fc2'])]:
            for key in keys:
                base=getattr(obj,key)
                mod=Adapter(base)
                assert not torch.count_nonzero(mod.right.weight)
                setattr(obj,key,mod)
        for sub in layer.modules():
            if isinstance(sub,nn.LayerNorm):sub.requires_grad_(True)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==1585920
    return net

def makepanel(fit,g,s,ctx):
    guard()
    assert len(g)==len(fit)==12000 and g.shape==(12000,4)
    assert np.array_equal(g[:,0],meta('train')['target'][fit])
    data=local.panel(ctx,s)
    out=np.empty((len(g),4,640),np.int32)
    for i in range(0,len(g),128):
        if i%1024==0:guard()
        sl=slice(i,i+128)
        x,ls,*_=generate(data,fit[sl].repeat(4),g[sl].flatten(),'both')
        assert np.array_equal(x.astype(bool).sum(1),ls.sum(1))
        out[sl]=x.reshape(-1,4,640)
    assert np.all((out==102).sum(-1)==6)
    return out

def inputs(tag,fit,rank,selected,ctx,emit):
    from reverse_groups import panel as complete
    n=len(fit)
    x=torch.empty((n,4,640),dtype=torch.int32,device='cuda')
    index=torch.empty((n//2,2),dtype=torch.int32,device='cuda')
    check=None
    if not rank:
        g,order,proof=verified(tag)
        assert digest(fit)==proof['fit']
        if tag=='valid':
            assert n==16000 and selected is None
            a,extra=complete(g)
            assert extra['4']['group']==proof['group']
        else:a=makepanel(fit,g,selected.cpu().numpy(),ctx)
        index.copy_(torch.from_numpy(order))
        x.copy_(torch.from_numpy(a))
        check=digest(a)
        emit('inputs',len(g),len(order))
        del a
    dist.broadcast(index,0)
    dist.broadcast(x,0)
    assert digest(index.cpu().numpy())==get(EXP/'nested_quartets.json')['splits'][tag]['order']
    assert x.eq(102).sum(-1).eq(6).all()
    return x,index.reshape(n//32,2,8,2)[:,:,rank,:].long(),check

def train(net,panel,order,rank,emit):
    steps=len(order)
    assert steps in (375,500)
    warm=round(.1*steps)
    m=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(48120+rank)
    body=[p for p in net.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=body,weight_decay=.01),
        dict(params=list(net.head.parameters()),weight_decay=0.)],lr=1.e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    skip=0
    m.train()
    stats=torch.zeros(4,device='cuda')
    for j in range(steps):
        if j%25==0:guard()
        frac=min((j+1)/warm,.1+.9*(steps-1-j)/(steps-warm))
        for group,lr in zip(opt.param_groups,[1.e-4,1.5e-4]):group['lr']=lr*frac
        opt.zero_grad(set_to_none=True)
        for k in range(2):
            x=panel[order[j,k]].reshape(8,640).long()
            with m.no_sync() if k==0 else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.float16):
                    z=m(x,x!=0).reshape(2,4)
                obj,row,col=loss(z,False)
                scaler.scale(obj*.5).backward()
            stats+=torch.stack([obj.detach(),row,col,(z.detach().argmax(1)==0).float().mean()])
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        before=scaler.get_scale()
        scaler.step(opt);scaler.update()
        skip+=int(scaler.get_scale()<before)
        assert skip<10 and torch.isfinite(stats).all()
        if j in (0,9) or (j+1)%100==0 or j+1==steps:
            data=stats.clone()
            dist.all_reduce(data)
            metrics=(data/(16*(j+1))).tolist()
            emit('train',j+1,metrics,skip)
    return dict(loss=metrics[0],row=metrics[1],reverse=None,
                training_top1=metrics[3],updates=steps-skip,skips=skip)

def compare(tag,cand,held,raw):
    y=meta('train')['target'][held]
    def top(z):return np.take_along_axis(cand,np.argsort(-z,1,kind='stable')[:,:10],1)
    base=D/f'strict_{tag}.npy'
    old=get(EXP/f'strict_{tag}.json')
    assert old['sha']==sha(base) and old['candidates']==digest(cand)
    assert old['held']==digest(held)
    original=top(np.load(base).astype(np.float32))
    assert r10(original,y)==old['hits']
    info=summary(tag,cand,raw)
    info.update(strict_hits=old['hits'],vs_strict=paired(top(raw),original,y))
    return info

def saved(tag):
    assert tag in TAGS
    k='nested_adapter_'+tag
    data=get(EXP/(k+'.json'))
    path=D/(k+'.npy')
    assert sha(path)==data['sha'] and source()==data['source']
    assert data['tag']==tag and data['split']==get(EXP/'nested_quartets.json')['splits'][tag]
    assert data['adapt']['updates']+data['adapt']['skips']==data['split']['n']//32
    a=np.load(path)
    assert a.dtype==np.float16 and a.shape==(data['n'],200) and np.isfinite(a).all()
    z=a.astype('f4')
    assert digest(z)==data['scores'] and data['pairs']==z.size
    if tag=='valid':
        from distractor_fit import compare as baseline
        assert baseline(z)=={m:data['metrics'][m] for m in ('n','hits','scores','comparisons')}
    else:
        fit,held,cand,_,_,orders=fetch(tag)
        assert [t['order'] for t in data['dual']]==list(map(digest,orders))
        assert digest(fit)==data['split']['fit'] and digest(held)==data['split']['held']
        assert data['selection']==get(EXP/'strict_select.json')['splits'][tag]['proof']
        assert data['metrics']==compare(tag,cand,held,z)
    return z,data

def trainfold(tag,rank,emit):
    from aligned_audit import restrict
    restrict()
    fit,held,cand,initial,_,orders=fetch(tag)
    assert len(fit)==12000 and len(held)==4000
    torch.manual_seed(304)
    net=CrossEncoder().cuda()
    emit('ready',len(fit),len(held))
    deep=dual(net.model,fit,orders,rank,8,emit)
    gc.collect();torch.cuda.empty_cache()
    second=ce_model(net,fit,initial,rank,8,emit,False)
    gc.collect();torch.cuda.empty_cache()
    emit('selection',len(fit),len(held))
    selected,ctx,proof=scope(fit,held,tag,rank)
    net=attach(net.cpu()).cuda()
    snap=dict(dual=deep,full=second,selection=proof)
    return net,fit,held,cand,selected,ctx,snap

def run():
    guard()
    tag,key=sys.argv[1:]
    assert tag in TAGS and key=='nested_adapter_'+tag
    dest=EXP/(key+'.json')
    path=D/(key+'.npy')
    assert not path.exists() and not dest.exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=25))
    timer=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-timer,1),*a,flush=True)
    if tag=='valid':
        from reverse_fit import network_state
        net=network_state().cuda()
        selected=ctx=None
        fit=np.arange(16000)
        cand=stage()['lam']
        snap=dict(origin=sha(EXP/'querycross_swapped.json'))
    else:net,fit,held,cand,selected,ctx,snap=trainfold(tag,rank,emit)
    strict()
    start=checksum(state(net))
    if tag=='valid':assert start==get(EXP/'querycross_swapped.json')['start']
    x,order,stamp=inputs(tag,fit,rank,selected,ctx,emit)
    hist=train(net,x,order,rank,emit)
    value=checksum(state(net))
    assert hist['updates']+hist['skips']==len(fit)//32 and start!=value
    del x,order
    gc.collect();torch.cuda.empty_cache()
    dist.barrier()
    emit('encoding',cand.size)
    if tag=='valid':
        raw,metrics=predict(net,rank,emit)
        if not rank:snap['metrics']=metrics
    else:
        outcome=score(net,held,cand,rank,8,emit,selected,ctx)
        if not rank:
            raw,changes=outcome
            assert changes==get(EXP/('strict_'+tag+'.json'))['changes']
            snap.update(changes=changes,metrics=compare(tag,cand,held,raw))
    if not rank:
        guard()
        half=raw.astype('f2')
        assert np.isfinite(half).all() and half.astype('f4').tobytes()==raw.tobytes()
        persist(path,half)
        assert np.array_equal(half,np.load(path))
        proof=get(EXP/'nested_quartets.json')['splits'][tag]
        assert proof['candidates']==digest(cand) and proof['fit']==digest(fit)
        info=dict(tag=tag,n=len(cand),pairs=cand.size,split=proof,source=source(),start=start,value=value,
            adapt=hist,inputs=stamp,host=socket.gethostname().split('.')[0],sha=sha(path),scores=digest(raw),**snap)
        save(dest,info)
        assert saved(tag)[1]==info
        emit('DONE',info['metrics']['hits'])
    dist.barrier()
    dist.destroy_process_group()

def test():
    guard()
    torch.set_num_threads(2)
    from aligned_audit import restrict
    restrict()
    t=meta('train')
    for tag in TAGS[:-1]:
        fit,held,ids,initial,_,orders=fetch(tag)
        g,order,p=verified(tag)
        assert digest(fit)==p['fit'] and digest(held)==p['held']
        assert not np.intersect1d(t['target'][held],g).size
        grouped=order.reshape(375,2,8,2)
        assert np.array_equal(grouped.reshape(-1,2),order)
        assert np.array_equal(g[grouped,1],g[grouped[:,:,:,::-1],0])
    torch.manual_seed(304)
    model=CrossEncoder().eval()
    x=torch.randint(160,22222,(4,32));x[:,0]=101;x[:,-1]=102
    with torch.no_grad():
        before=model(x,x.ne(0))
        w=attach(model).eval()
        assert torch.equal(before,w(x,x.ne(0)))
    assert len(source()['code'])>=8
    print('strict fit targets, exposure, batch coverage and adapter identity PASS')
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
