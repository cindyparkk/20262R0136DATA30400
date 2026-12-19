"""Additional category-balanced training for the second, contextual-interaction scorer."""
from controlled_fit import *
from relation import Relation,split_data
from trial_relation import load
from mlm_fields import inputs as tokens
from window_audit import source,prepare,check_prefix
from window_panel import build,assign
from window_fit import unpack
from wide_groups import groups,training_only
from wide_fit import objective
from matched_stack import top
import fixed_batches,gc
KEY='second'
WIDTHS={'four':4,'eight':8}

def reference():
    p=D/'window_review.npy'
    info=get(EXP/'window_review.json')
    assert info['source']==sha(ROOT/'window_infer.py') and info['preprocess']==source()
    assert info['mode']=='review' and info['sha']==sha(p)
    assert info['checkpoint']==get(EXP/'relation_valid.json')['saved']
    x=np.load(p).astype('f4')
    assert x.shape==(2000,200) and np.isfinite(x).all()
    return x

def provenance():
    return dict(source=sha(Path(__file__)),plan=sha(EXP/'wide_groups.json'),parent=sha(EXP/'relation_valid.json'),
             baseline=sha(EXP/'window_review.json'),reference=sha(EXP/'trial_checked_flow_linked_tail.json'),
             code={k:sha(ROOT/(k+'.py')) for k in ('relation','fixed_batches','window_panel','window_audit','window_fit',
                   'wide_groups','wide_fit','dual_panel','kernel_flow','controlled_fit','term_flow','joint_tail')})

def model():
    torch.manual_seed(771)
    net=Relation()
    path=R/'relation_valid/weights.pt'
    a=get(EXP/'relation_valid.json')
    assert sha(path)==a['saved'] and a['script']==sha(ROOT/'relation.py') and a['fit']==16000
    data=torch.load(path,map_location='cpu',weights_only=True)
    tune={k:p for k,p in net.named_parameters() if p.requires_grad}
    assert tune.keys()==data.keys() and sum(p.numel() for p in tune.values())==1662817
    with torch.no_grad():
        for k,p in tune.items():p.copy_(data[k])
    assert checksum(data)==checksum(state(net))
    return net

def features(ctx,q,d,g):
    n=g.shape[1]
    qi=np.arange(len(g),dtype='i4').repeat(n)
    di=g.ravel()
    x=np.empty((len(qi),577),'i4')
    changed=0
    for j in range(0,len(qi),1024):
        guard()
        sl=slice(j,j+1024)
        l,r=qi[sl],di[sl]
        raw,before=ctx.make(l,r,0)
        check_prefix(ctx,raw,before,l,r,q,d)
        chosen,length=ctx.make(l,r,2)
        assert np.array_equal(length,before)
        diff=chosen!=raw
        assert not diff[np.arange(576)[None,:]>=length[:,0:1]].any()
        changed+=int(diff.any(1).sum())
        x[sl,:576]=chosen
        x[sl,576]=length[:,0]
    assert 0<changed<len(x)
    return x.reshape(len(g),n,577),changed

def build_train(mode,rank,emit):
    proof=get(EXP/'wide_groups.json')
    n=WIDTHS[mode]
    x=torch.empty((16000,n,577),device='cuda',dtype=torch.int32)
    ix=torch.empty((8000,2),device='cuda',dtype=torch.int32)
    sig={}
    if not rank:
        g,order,rec=groups()
        assert proof==rec and digest(g[:,:n])==rec['arms'][mode]['group']
        t=meta('train')
        ctx,_=prepare(t['idx'])
        d,q=tokens()
        a,changed=features(ctx,q[:16000],d,g[:,:n])
        sig=dict(all=digest(a),four=digest(a[:,:4]),changed=changed,order=digest(order),group=digest(g[:,:n]))
        ix.copy_(torch.from_numpy(order))
        x.copy_(torch.from_numpy(a))
        emit('ready',len(g),changed)
    dist.broadcast(ix,0)
    dist.broadcast(x,0)
    assert digest(ix.cpu().numpy())==proof['order']
    return x,ix.reshape(500,2,8,2)[:,:,rank,:].reshape(500,4).long(),sig

def align(z,ref):
    z=z.astype('f8')
    ref=ref.astype('f8')
    a=z-z.mean(1,keepdims=True)
    assert (z.std(1)>0).all() and (ref.std(1)>0).all()
    raw=a*(ref.std(1,keepdims=True)/z.std(1,keepdims=True))+ref.mean(1,keepdims=True)
    assert np.allclose(raw.std(1),ref.std(1)) and np.allclose(raw.mean(1),ref.mean(1))
    return raw.astype('f4')

def test():
    guard()
    training_only()
    strict()
    torch.set_num_threads(2)
    provenance()
    g,o,p=groups()
    assert p==get(EXP/'wide_groups.json')
    net=model().eval()
    t=meta('train')
    ctx,_=prepare(t['idx'])
    d,q=tokens()
    four,_=features(ctx,q[:16000],d,g[:192,:4])
    eight,_=features(ctx,q[:16000],d,g[:192,:8])
    assert np.array_equal(four,eight[:,:4])
    x,m,l=unpack(torch.from_numpy(eight[0]))
    assert ((x==102).sum(1)==6).all()
    val=net(x,m,l)
    loss,acc=objective(val,8)
    loss.backward()
    assert torch.isfinite(loss) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters() if v.requires_grad)
    assert all(v.grad is None for v in net.parameters() if not v.requires_grad)
    ref=reference()
    assert np.array_equal(align(ref,ref),ref)
    rng=np.random.default_rng(28)
    z=rng.standard_normal((15,200))
    assert np.allclose(align(z*2+1.,ref[:15]),align(z,ref[:15]))
    assert np.array_equal(np.argsort(z),np.argsort(align(z,ref[:15])))
    print(KEY,'warm start, input prefixes, gradients, calibration and order PASS',len(state(net)),flush=True)

@torch.no_grad()
def infer(net,rank,emit):
    guard()
    _,_,query,cand=split_data('valid')
    assert np.array_equal(query,meta('valid')['idx']) and np.array_equal(cand,stage()['lam'])
    before,info=load('valid',cand)
    d,q=tokens()
    q=q[16000:]
    order,_,_,lens=assign(q,d,cand,8)
    part=torch.empty((cand.size,577),device='cuda',dtype=torch.int32)
    if not rank:
        ctx,_=prepare(query)
        panel,ix,length,changed=build(ctx,q,d,cand,8,True,2)
        assert np.array_equal(order,ix) and np.array_equal(lens,length)
        assert int(changed.sum())==get(EXP/'window_review.json')['changed']
        assert np.array_equal(before[~changed],reference()[~changed])
        part.copy_(torch.from_numpy(panel))
        del panel,ctx
        emit('inference',int(changed.sum()))
    dist.broadcast(part,0)
    def make(ix,w):
        x=part[ix,:w].contiguous().long()
        return x,x.ne(0),part[ix,576:].contiguous().long()
    result=fixed_batches.run(net,lens,rank,8,make,emit)
    if not rank:
        raw=np.empty(cand.shape,np.float32)
        raw.ravel()[order]=result[:,0]
        y=meta('valid')['target']
        r=top(raw,cand)
        ref=top(reference(),cand)
        assert r10(ref,y)==get(EXP/'window_review.json')['hits']==1150
        stats=dict(n=len(y),pairs=cand.size,scores=digest(raw),hits=r10(r,y),vs_original=paired(r,ref,y))
        return raw,stats
    return None,None

def train(net,mode,panel,order,rank,emit):
    n=WIDTHS[mode]
    assert panel.shape==(16000,n,577) and order.shape==(500,4)
    batch=2 if n==4 else 1
    split=4//batch
    model=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(48120+rank)
    body=[p for p in net.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=body,weight_decay=.01),
           dict(params=list(net.head.parameters()),weight_decay=0.)],lr=1.e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    stats=torch.zeros(2,device='cuda')
    skips=0
    model.train()
    for j in range(500):
        if j%25==0:guard()
        frac=min((j+1)/50.,.1+.9*(499-j)/450.)
        for group,lr in zip(opt.param_groups,[1.e-4,1.5e-4]):group['lr']=lr*frac
        opt.zero_grad(set_to_none=True)
        for k,idx in enumerate(order[j].split(batch)):
            sample=unpack(panel[idx].reshape(batch*n,577))
            with model.no_sync() if k+1<split else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.float16):
                    raw=model(*sample)
                obj,acc=objective(raw,n)
                scaler.scale(obj/split).backward()
            stats+=torch.stack([obj.detach(),acc])
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        before=scaler.get_scale()
        scaler.step(opt);scaler.update()
        skips+=int(scaler.get_scale()<before)
        if j in (0,9) or (j+1)%100==0:
            tmp=stats.clone()
            dist.all_reduce(tmp)
            assert skips<10 and torch.isfinite(tmp).all()
            metrics=(tmp/(8*split*(j+1))).tolist()
            emit('train',j+1,metrics,skips,torch.cuda.max_memory_allocated()//2**20)
    opt.zero_grad(set_to_none=True)
    return dict(updates=500-skips,skips=skips,loss=metrics[0],training_top1=metrics[1],width=n)

def run():
    guard()
    training_only()
    mode,key=sys.argv[1:]
    assert mode in WIDTHS and key==KEY+'_'+mode
    dest=EXP/(key+'.json')
    assert not dest.exists() and not (EXP/(key+'_stack.json')).exists() and not (D/(key+'.npy')).exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    host=socket.gethostname().split('.')[0]
    parent=get(EXP/'relation_valid.json')
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=25))
    start=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-start,1),*a,flush=True)
    net=model().cuda()
    strict()
    fit=meta('train')['idx']
    cand=stage()['lam']
    origin=checksum(state(net)) if rank==0 else None
    x,index,stamp=build_train(mode,rank,emit)
    if not rank:assert stamp['order']==get(EXP/'wide_groups.json')['order']
    hist=train(net,mode,x,index,rank,emit)
    del x,index
    gc.collect();torch.cuda.empty_cache()
    dist.barrier()
    result=checksum(state(net)) if rank==0 else None
    if not rank:assert result!=origin
    emit('trained',hist['updates'])
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic=False
    raw,metrics=infer(net,rank,emit)
    del net
    buf=torch.empty(cand.shape,device='cuda',dtype=torch.float32)
    if not rank:
        record=dict(mode=mode,host=host,protocol=provenance(),n=len(fit),world=8,start=origin,value=result,
          training=hist,inputs=stamp,tested=metrics)
        if mode!='four':
            base=get(EXP/'second_four.json')
            assert base['inputs']['four']==stamp['four']
            assert all(record[k]==base[k] for k in ['protocol','host','start'])
        save(dest,record)
        emit('standalone',metrics['hits'])
        buf.copy_(torch.from_numpy(raw))
    dist.broadcast(buf,0)
    dist.barrier()
    dist.destroy_process_group()
    if rank!=4:return
    torch.cuda.empty_cache()
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic=False
    from dual_panel import setup
    value=buf.cpu().numpy()
    assert digest(value)==get(dest)['tested']['scores']
    evaluate=setup('second')
    reports=dict(parent=sha(dest),results={})
    for style,z in [('raw',value),('aligned',align(value,reference()))]:
        rec,_,_=evaluate(z)
        reports['results'][style]=rec
    high=max(v['hits'] for rec in reports['results'].values() for b in ('arms','kernel') for v in rec[b].values())
    if high>get(EXP/'status.json')['best']['hits']:
        p=D/(key+'.npy')
        persist(p,lossless(value))
        assert digest(np.load(p).astype('f4'))==reports['results']['raw']['inputs']
        reports['cache']=sha(p)
    save(EXP/(key+'_stack.json'),reports)
    print(key,'DONE',*[a['hits'] for b in reports['results'].values() for m in ('arms','kernel') for a in b[m].values()],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
