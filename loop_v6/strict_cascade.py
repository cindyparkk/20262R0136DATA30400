"""First CE with a fold-specific transfer vocabulary and no global selected input."""
from safe import *
from cascade_plan import fetch,TAGS,digest
from cascade_fit import dual,summary,jobs,configuration as prior
from ce_tax import CrossEncoder,tensor,pack,torch,dist,DDP,nn,fn,contextlib
from ce_data import pack as pack_short
from long_check import generate
import gc,socket,strict_select as local

def configuration():
    p=get(EXP/'strict_select.json')
    assert p['sources']==local.sources() and p['excluded']=='cascade_0'
    return dict(source=sha(Path(__file__)),prior=prior(),selection=sha(EXP/'strict_select.json'))

def scope(fit,held,tag,rank):
    audit=get(EXP/'strict_select.json')
    assert audit['sources']==local.sources()
    proof=audit['splits'][tag]['proof']
    assert proof['fit']==digest(fit) and proof['held']==digest(held)
    data=torch.empty((16000,384),device='cuda',dtype=torch.int32)
    ctx=None
    if not rank:
        ctx=local.inputs()
        selected,stats=local.fold(fit,held,meta('train')['target'][fit],ctx)
        assert stats==proof
        data.copy_(torch.from_numpy(selected))
    dist.broadcast(data,0)
    assert digest(data.cpu().numpy())==proof['all']
    return data,ctx,proof

def selected_data(data):
    raw=np.load(V1/'cache/input.npz')
    return data.long(),data.ne(0).sum(1),tensor(raw['d']),tensor(raw['dlen'])

def ce_model(net,fit,groups,rank,world,emit,upper,selected=None):
    guard()
    assert len(fit)==12000 and world==8
    if upper:
        assert groups.shape==(12000,4)
        g=tensor(groups[None])
        width,n,epochs=640,4,1
        pair_data=selected_data(selected)
        location=tensor(fit)
        net.model.requires_grad_(False)
        for layer in net.model.encoder.layers[-4:]:layer.requires_grad_(True)
        assert sum(p.requires_grad for p in net.parameters())==37
    else:
        assert groups.shape==(2,12000,8)
        g=tensor(groups)
        width,n,epochs=512,8,2
        raw=np.load(V1/'cache/input.npz')
        rows=meta('train')['idx'][fit]
        pair_data={k:tensor(raw[k][rows] if k in ('q','qlen') else raw[k]) for k in raw.files}
        location=tensor(np.arange(len(rows)))
        net.requires_grad_(True)
    body=[p for p in net.model.parameters() if p.requires_grad]
    groups_opt=[dict(params=[p for p in body if p.ndim>1],weight_decay=.01),
                dict(params=[p for p in body if p.ndim<2],weight_decay=0.),
                dict(params=list(net.head.parameters()),weight_decay=0.)]
    ddp=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True,bucket_cap_mb=32)
    torch.manual_seed((892 if upper else 304)+rank)
    opt=torch.optim.AdamW(groups_opt,lr=1.e-5,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2000)
    accum=n//2
    queries=8//n
    steps=375
    skips=0;hist=[]
    for e in range(epochs):
        guard()
        ddp.train()
        if upper:
            net.model.eval()
            for layer in net.model.encoder.layers[-4:]:layer.train()
        plan=np.random.default_rng(4943 if upper else 940+e).permutation(len(fit))
        assert accum*queries*world==32
        order=tensor(plan.reshape(steps,accum,world,queries)[:,:,rank,:].copy())
        stats=torch.zeros(2,device='cuda')
        for j in range(steps):
            if j%25==0:guard()
            # The two initial epochs use the first two thirds of the original three-epoch schedule.
            progress=(steps*e+j+1)/(steps*(1 if upper else 3))
            f=progress/.1 if progress<=.1 else 1.1-progress
            peaks=(4.e-6,4.e-6,1.e-5) if upper else (1.e-5,1.e-5,1.e-4)
            for group,lr in zip(opt.param_groups,peaks):group['lr']=lr*f
            opt.zero_grad(set_to_none=True)
            for k in range(accum):
                ii=order[j,k]
                qi=location[ii].repeat_interleave(n)
                di=g[e,ii].flatten()
                x,mask=(pack if upper else pack_short)(pair_data,qi,di,width)
                with ddp.no_sync() if k+1<accum else contextlib.nullcontext():
                    with torch.autocast('cuda',dtype=torch.float16):
                        scores=ddp(x,mask).reshape(queries,n)
                    loss=-fn.log_softmax(scores,dim=1)[:,0].mean()
                    scale.scale(loss/accum).backward()
                stats+=torch.stack([loss.detach(),(scores.detach().argmax(1)==0).float().mean()])
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            prev=scale.get_scale()
            scale.step(opt);scale.update()
            skips+=int(scale.get_scale()<prev)
            if j in (0,9,99,199,299,374):
                total=stats.clone();dist.all_reduce(total)
                assert torch.isfinite(total).all() and skips<20
                vals=(total/(world*accum*(j+1))).tolist()
                emit('upper' if upper else 'full',e+1,j+1,vals,skips)
        hist.append(dict(epoch=e+1,width=width,group=n,stats=vals,skips=skips,order=digest(plan)))
    opt.zero_grad(set_to_none=True)
    return hist

@torch.no_grad()
def score(net,held,cand,rank,world,emit,selected,ctx):
    guard()
    net.eval()
    assert len(held)==4000 and cand.shape==(4000,200)
    qlen=(selected.cpu().numpy()[held]!=0).sum(1)
    dl=np.load(V1/'cache/input.npz')['dlen']
    lens=(qlen[:,None]+dl[cand]).ravel()
    order=np.argsort(-lens,kind='stable')
    logical=lens[order]
    schedule=[b for b in jobs(logical) if b[0]%world==rank]
    # Scatter each of the eight interleaved shards independently; avoid a second full GPU copy.
    shard=torch.empty((len(order)//8,640),device='cuda',dtype=torch.int32)
    if rank==0:
        data=local.panel(ctx,selected.cpu().numpy())
        panel=np.empty((len(order),640),dtype=np.int32)
        changes=np.zeros(3,np.int64)
        for off in range(0,len(order),1024):
            if off%16384==0:guard()
            take=order[off:off+1024]
            x,ls,*diff=generate(data,held[take//200],cand.ravel()[take],'both')
            assert np.array_equal(ls.sum(1),lens[take])
            panel[off:off+len(take)]=x
            changes+=np.stack(diff,1).sum(0)
        assert min(changes)>0
        emit('changes',changes.tolist())
        del data
    batch=8192
    for left in range(0,len(shard),batch):
        guard()
        sl=slice(left,min(len(shard),left+batch))
        block=shard[sl]
        if rank==0:
            parts=[torch.from_numpy(panel[r::8][sl].copy()).cuda() for r in range(world)]
        else:parts=None
        dist.scatter(block,scatter_list=parts,src=0)
        del parts
    if rank==0:del panel
    lengths=tensor(logical[rank::world].copy())
    assert torch.equal(shard.ne(0).sum(1),lengths)
    z=torch.zeros((len(shard),2),device='cuda')
    emit('ready',len(schedule),len(shard))
    with torch.autocast('cuda',dtype=torch.float16):
        for j,(off,n,w) in enumerate(schedule):
            if j%128==0:
                guard()
                if j%512==0:emit('predict',j,len(schedule))
            assert off%world==rank
            s=slice(off//world,off//world+n)
            x=shard[s,:w].contiguous().long()
            z[s,0]=net(x,x.ne(0))
            z[s,1]=1
    assert (z[:,1]==1).all() and torch.isfinite(z).all()
    gathered=[torch.empty_like(z) for _ in range(world)]
    dist.all_gather(gathered,z)
    if rank==0:
        values=torch.stack(gathered,1)[:,:,0].cpu().numpy().ravel()
        raw=np.empty(cand.shape,dtype=np.float32)
        raw.ravel()[order]=values
        return raw,changes.tolist()

def run():
    guard()
    tag,k=sys.argv[1:]
    assert tag in TAGS and k=='strict_'+tag
    path=D/(k+'.npy');dest=EXP/(k+'.json')
    assert not path.exists() and not dest.exists()
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==8
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(304)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*a):
        if rank==0:print(k,round(time.monotonic()-start,1),*a,flush=True)
    fit,held,cand,initial,final,orders=fetch(tag)
    # The Nomic loader verifies the original pretrained weights before constructing the encoder.
    net=CrossEncoder().cuda()
    emit('ready',len(fit),len(held))
    first=dual(net.model,fit,orders,rank,world,emit)
    gc.collect();torch.cuda.empty_cache()
    second=ce_model(net,fit,initial,rank,world,emit,False)
    gc.collect();torch.cuda.empty_cache()
    emit('selection',len(fit),len(held))
    selected,ctx,proof=scope(fit,held,tag,rank)
    last=ce_model(net,fit,final,rank,world,emit,True,selected)
    gc.collect();torch.cuda.empty_cache()
    if not rank:
        weight=hashlib.sha256()
        for key,v in net.named_parameters():
            a=v.detach().cpu().numpy()
            assert np.isfinite(a).all()
            weight.update(key.encode());weight.update(a.tobytes())
    dist.barrier()
    emit('encoding',cand.size)
    scored=score(net,held,cand,rank,world,emit,selected,ctx)
    if not rank:
        raw,changes=scored
        assert np.array_equal(cand,np.load(V1/'cache'/f'fold{tag}_cand.npy'))
        half=raw.astype('float16')
        assert np.isfinite(half).all()
        stats=summary(tag,cand,half.astype('float32'))
        precision=summary(tag,cand,raw)
        persist(path,half)
        assert np.array_equal(half,np.load(path))
        info=dict(source=configuration(),tag=tag,n=len(held),pairs=cand.size,training=len(fit),
                  world=world,host=socket.gethostname().split('.')[0],fit=digest(fit),held=digest(held),
                  candidates=digest(cand),dual=first,full=second,upper=last,checksum=weight.hexdigest(),
                  selection=proof,changes=changes,sha=sha(path),precision=precision,**stats)
        save(dest,info)
        emit('DONE',stats['hits'],stats['near'],stats['vs_near'])
    dist.barrier();dist.destroy_process_group()


def test():
    import inspect
    guard()
    config=configuration()
    assert not any(s in Path(__file__).read_text().split('def test():')[0] for s in ['train_select_384','V4/'])
    assert 'train_select_384' not in inspect.getsource(local.fold)
    for tag in TAGS:
        fit,held,cand,initial,final,orders=fetch(tag)
        info=get(EXP/'strict_select.json')['splits'][tag]['proof']
        assert [digest(fit),digest(held)]==[info['fit'],info['held']]
        assert len(held)==4000 and len(fit)==12000
        assert (info['training'],info['evaluation'])==(11999,12000)
        assert config['prior']['plan']==sha(EXP/'cascade_plan.json')
    print('strict fold counts, model inputs, mining and schedules passed')

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
