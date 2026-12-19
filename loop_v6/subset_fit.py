"""Keep candidate IDs and product windows fixed. Change only review evidence and consistency."""
from safe import *
from reverse_fit import network_state,state,checksum,torch,nn,fn,DDP,dist,contextlib,digest,input_panel,gpu
from distractor_fit import predict
import socket
PAPERS=['https://arxiv.org/abs/2106.14448','https://arxiv.org/abs/2311.15426']
MODES=('full','subset','paired','regular')
def design():
    # Order of reviews to keep is sampled once per training example, independently of every label.
    priorities=np.argsort(np.random.default_rng(96572).random((16000,5)),axis=1)
    assert np.all(np.sort(priorities,1)==np.arange(5))
    return priorities

def compact(x,pref):
    # x has one set of five delimiters per query, plus the final one after the item.
    stop=x.eq(102)
    group=stop.long().cumsum(-1)
    body=(group<5)&(~stop)&(x!=0)
    body[:,:,0]=False
    n=torch.zeros((len(x),7),device=x.device,dtype=torch.long)
    n.scatter_add_(1,group[:,0],body[:,0].long())
    choice=(pref+6*n[:,:5].eq(0)).argsort(-1)[:,:3]
    keep=torch.zeros_like(n).scatter_(1,choice,1)
    remove=body&~keep.gather(1,group.flatten(1)).view_as(group).bool()
    pos=torch.arange(x.shape[-1],device=x.device)
    idx=(pos+remove.long()*x.shape[-1]).argsort(-1)
    out=x.masked_fill(remove,0).gather(-1,idx)
    return out

def prepare(panel,pref):
    x=torch.empty_like(panel)
    count=0
    for start in range(0,len(panel),128):
        if start%2048==0:guard()
        s=slice(start,start+128)
        raw=panel[s]
        out=compact(raw,pref[s])
        assert torch.equal(raw.eq(102),raw[:,:1].eq(102).expand_as(raw)) or torch.equal(
            raw[:,:,:384].eq(102)&raw[:,:,:384].eq(102).cumsum(-1).le(5),
            (raw[:,:1,:384].eq(102)&raw[:,:1,:384].eq(102).cumsum(-1).le(5)).expand_as(raw[:,:,:384]))
        assert out.eq(102).sum(-1).eq(6).all()
        assert (out[:,:,:-1].ne(0)|out[:,:,1:].eq(0)).all()
        assert (out[:,:,0]==101).all()
        orig=raw[(raw.eq(102).cumsum(-1)>=5)&raw.ne(0)]
        after=out[(out.eq(102).cumsum(-1)>=5)&out.ne(0)]
        assert torch.equal(orig,after)
        assert torch.equal(out[:,0].ne(0).sum(1)-raw[:,0].ne(0).sum(1),
                           out[:,3].ne(0).sum(1)-raw[:,3].ne(0).sum(1))
        count+=int((out[:,0]!=raw[:,0]).any(1).sum())
        x[s]=out
    assert 0<count<=16000
    return x,count

def objective(z,mode):
    assert z.shape==(2,4) and mode in MODES
    log=fn.log_softmax(z,dim=1)
    p=log.exp()
    divergence=.5*((p[0]-p[1])*(log[0]-log[1])).sum()
    ce=-log[:,0].mean()
    return ce+(.5*divergence if mode in ('regular','paired') else 0.),ce.detach(),divergence.detach()

def train(net,mode,rank,emit):
    panel,order=input_panel('swapped',rank,emit)
    order=order.reshape(500,4)
    alt,count=prepare(panel,gpu(design()))
    if mode in ('full','regular'):alt=panel
    emit('changed',count)
    model=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(48120+rank)
    body=[p for p in net.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=body,weight_decay=.01),
           dict(params=list(net.head.parameters()),weight_decay=0.)],lr=1.e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    skip=0
    model.train()
    stats=torch.zeros(4,device='cuda')
    for j in range(500):
        if j%25==0:guard()
        frac=min((j+1)/50.,.1+.9*(499-j)/450.)
        for group,lr in zip(opt.param_groups,[1.e-4,1.5e-4]):group['lr']=lr*frac
        opt.zero_grad(set_to_none=True)
        for k in range(4):
            i=order[j,k:k+1]
            x=torch.cat([panel[i],alt[i]],0).reshape(8,640).long()
            with model.no_sync() if k!=3 else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.float16):
                    z=model(x,x!=0).reshape(2,4)
                obj,row,reg=objective(z,mode)
                scaler.scale(obj*.25).backward()
            stats+=torch.stack([obj.detach(),row,reg,(z.detach().argmax(1)==0).float().mean()])
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        before=scaler.get_scale()
        scaler.step(opt);scaler.update()
        skip+=int(scaler.get_scale()<before)
        assert skip<10 and torch.isfinite(stats).all()
        if j in (0,9) or (j+1)%100==0:
            data=stats.clone()
            dist.all_reduce(data)
            metrics=(data/(32*(j+1))).tolist()
            emit('train',j+1,metrics,skip)
    return dict(loss=metrics[0],row=metrics[1],divergence=metrics[2],training_top1=metrics[3],
                changed=0 if mode in ('full','regular') else count,updates=500-skip,skips=skip)

def protocol():
    return dict(code={k:sha(ROOT/(k+'.py')) for k in ('subset_fit','reverse_fit','distractor_fit','reverse_eval','screen_stack')},
        source=sha(EXP/'querycross_swapped.json'),inputs=sha(EXP/'reverse_groups.json'),paper=PAPERS,order=digest(design()))

def test():
    guard()
    torch.set_num_threads(2)
    rng=np.random.default_rng(431)
    pref=design()[:256]
    x=np.zeros((256,4,640),np.int32)
    out=x.copy()
    for i in range(256):
        lens=rng.integers(0,67,size=5)
        if i<16:lens[:i%6]=0
        use=set(sorted(range(5),key=lambda j:(lens[j]==0,pref[i,j]))[:3])
        for k in range(4):
            seq=[101];expected=[101]
            for j,n in enumerate(lens):
                b=rng.integers(105,29990,n).tolist()
                seq+=b+[102]
                expected+=(b if j in use else [])+[102]
            doc=rng.integers(105,29990,int(rng.integers(1,250))).tolist()+[102]
            x[i,k,:len(seq+doc)]=seq+doc
            out[i,k,:len(expected+doc)]=expected+doc
    actual,count=prepare(torch.from_numpy(x),torch.from_numpy(pref))
    assert np.array_equal(actual.numpy(),out)
    assert np.array_equal(compact(torch.from_numpy(x[:,::-1].copy()),torch.from_numpy(pref)).numpy(),out[:,::-1])
    z=torch.randn((2,4),requires_grad=True)
    y=torch.zeros(2,dtype=torch.long)
    ce=fn.cross_entropy(z,y)
    a,b=fn.log_softmax(z,1)
    sym=(fn.kl_div(a,b.exp(),reduction='sum')+fn.kl_div(b,a.exp(),reduction='sum'))*.5
    for mode in MODES:
        objective1,plain,pen=objective(z,mode)
        assert torch.allclose(pen,sym) and torch.allclose(plain,ce)
        assert torch.allclose(objective1,ce+(.5*sym if mode in ('regular','paired') else 0.))
        assert torch.allclose(objective1,objective(z.flip(0),mode)[0])
        objective1.backward()
        assert torch.isfinite(z.grad).all()
    print('review masks, distinct product boundaries, candidate order and symmetric KL PASS',len(x),count)
def run():
    guard()
    mode,key=sys.argv[1:]
    assert mode in MODES and key=='subset_'+mode
    dest=EXP/(key+'.json')
    assert not dest.exists() and not (EXP/(key+'_stack.json')).exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    from datetime import timedelta
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=22))
    timer=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-timer,1),*a,flush=True)
    net=network_state()
    initial=checksum(state(net))
    assert initial==get(EXP/'querycross_swapped.json')['start']
    net.cuda()
    hist=train(net,mode,rank,emit)
    value=checksum(state(net))
    assert value!=initial and hist['updates']>=491
    emit('trained',hist['updates'])
    dist.barrier()
    full,stats=predict(net,rank,emit)
    # Match the GPU generation used by the frozen attention model.
    buf=torch.empty((2000,200),dtype=torch.float32,device='cuda')
    if not rank:buf.copy_(torch.from_numpy(full))
    dist.broadcast(buf,0)
    if not rank:
        guard()
        report=dict(mode=mode,protocol=protocol(),n=16000,world=8,host=socket.gethostname().split('.')[0],
            start=initial,training=hist,value=value,tested=stats)
        save(dest,report)
        emit('standalone',stats['hits'])
    del net
    dist.barrier()
    dist.destroy_process_group()
    if rank!=4:return
    guard()
    torch.cuda.empty_cache()
    from screen_stack import setup
    report=get(dest)
    raw=buf.cpu().numpy()
    assert digest(raw)==report['tested']['scores']
    score=setup()
    final,mix=score(raw)
    final['parent_run']=sha(dest)
    save(EXP/(key+'_stack.json'),final)
    print(key,'DONE',stats['hits'] if stats else report['tested']['hits'],final['hits'],flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
