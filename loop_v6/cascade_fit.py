"""Generate a held-out upper-layer Cross-Encoder feature from scratch per outer fold."""
from safe import *
from cascade_plan import fetch,TAGS,digest,dependencies as source
from ce_tax import CrossEncoder,tensor,inputs,pack,torch,dist,DDP,nn,fn,contextlib
from ce_data import pack as pack_short
from train import embed,ddnf
from long_check import prepare,generate
from evaluate import paired
import gc,socket

def configuration():
    return dict(source=sha(Path(__file__)),plan=sha(EXP/'cascade_plan.json'),dependencies=source(),
                raw=sha(V1/'cache/input.npz'),tokenized=sha(BASE/'finetune_v1/split.json'))

def collection(fit):
    c=BASE/'finetune_v1/cache'
    check=get(c.parent/'split.json')['mlm']
    assert check['ids_sha']==sha(c/'mlm_ids.npy') and check['lens_sha']==sha(c/'mlm_len.npy')
    t=meta('train')
    loc=np.stack([50000+t['idx'][fit],t['target'][fit]])
    a=np.load(c/'mlm_ids.npy',mmap_mode='r')[loc]
    lengths=np.load(c/'mlm_len.npy')[loc]
    assert a.shape==(2,12000,192) and np.array_equal(lengths,(a!=0).sum(2))
    return tensor(a)

def dual(model,fit,orders,rank,world,emit):
    # Only the fitting rows enter this stage. The full-data best checkpoint is never loaded.
    x=collection(fit)
    ddp=DDP(model,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True,bucket_cap_mb=32)
    torch.manual_seed(304+rank)
    opt=torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.ndim>=2],weight_decay=.01),
        dict(params=[p for p in model.parameters() if p.ndim<2],weight_decay=0.)],lr=2.e-5,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=256.,growth_interval=2000)
    steps=250;total=3*steps
    skip=0;hist=[]
    for e,order in enumerate(orders):
        guard()
        assert order.shape==(steps,48)
        ddp.train()
        stats=torch.zeros(2,device='cuda')
        ix=tensor(order.reshape(steps,world,-1)[:,rank].copy())
        for j in range(steps):
            if j%25==0:guard()
            step=e*steps+j+1
            frac=step/75 if step<=75 else .1+.9*(total-step)/(total-75)
            for group in opt.param_groups:group['lr']=2.e-5*frac
            tokens=x[:,ix[j]].flatten(0,1)
            opt.zero_grad(set_to_none=True)
            local=embed(ddp,tokens,tokens.ne(0)).reshape(2,-1,768)
            q,d=torch.cat(ddnf.all_gather(local),dim=1).unbind(0)
            z=q@d.T/.05
            label=torch.arange(48,device=z.device)
            loss=.5*(fn.cross_entropy(z,label)+fn.cross_entropy(z.T,label))
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            prev=scale.get_scale()
            scale.step(opt);scale.update()
            skip+=int(scale.get_scale()<prev)
            stats+=torch.stack([loss.detach(),(z.detach().argmax(1)==label).float().mean()])
            if j in (0,9,99,199,249):
                assert skip<20 and torch.isfinite(stats).all()
                vals=(stats/(j+1)).tolist()
                emit('dual',e+1,j+1,vals,skip)
        hist.append(dict(epoch=e+1,stats=vals,skips=skip,order=digest(order)))
    opt.zero_grad(set_to_none=True)
    return hist

def ce_model(net,fit,groups,rank,world,emit,upper):
    guard()
    assert len(fit)==12000 and world==8
    if upper:
        assert groups.shape==(12000,4)
        g=tensor(groups[None])
        width,n,epochs=640,4,1
        pair_data=inputs('train')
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

def jobs(lengths):
    assert len(lengths)%8==0 and (lengths[:-1]>=lengths[1:]).all()
    pieces=[]
    for r in range(8):
        i=r
        while i<len(lengths):
            w=(int(lengths[i])+7)//8*8
            n=min(128,8192//w,len(lengths[i::8]))
            assert 1<=n and w<=640
            pieces.append((i,n,w))
            i+=8*n
    tally=np.zeros(len(lengths),np.int32)
    for i,n,w in pieces:tally[i:i+8*n:8]+=1
    assert (tally==1).all()
    return sorted(pieces)

@torch.no_grad()
def score(net,held,cand,rank,world,emit):
    guard()
    net.eval()
    assert len(held)==4000 and cand.shape==(4000,200)
    qlen=(np.load(V4/'cache/train_select_384.npz')['x'][held]!=0).sum(1)
    dl=np.load(V1/'cache/input.npz')['dlen']
    lens=(qlen[:,None]+dl[cand]).ravel()
    order=np.argsort(-lens,kind='stable')
    logical=lens[order]
    schedule=[b for b in jobs(logical) if b[0]%world==rank]
    # Scatter each of the eight interleaved shards independently; avoid a second full GPU copy.
    shard=torch.empty((len(order)//8,640),device='cuda',dtype=torch.int32)
    if rank==0:
        data=prepare('train')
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

def summary(tag,cand,z):
    from near_fold import results
    from trial_close import read_fold
    s=results(tag,cand,z)
    prev=read_fold(int(tag),cand)
    y=meta('train')['target'][np.load(V1/'cache/folds.npy')==int(tag)]
    def top(x):return np.take_along_axis(cand,np.argsort(-x,axis=1,kind='stable')[:,:10],1)
    s['vs_near']=paired(top(z),top(prev),y)
    s['near']=r10(top(prev),y)
    return s

def run():
    guard()
    tag,k=sys.argv[1:]
    assert tag in TAGS and k=='cascade_'+tag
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
    last=ce_model(net,fit,final,rank,world,emit,True)
    gc.collect();torch.cuda.empty_cache()
    if not rank:
        weight=hashlib.sha256()
        for key,v in net.named_parameters():
            a=v.detach().cpu().numpy()
            assert np.isfinite(a).all()
            weight.update(key.encode());weight.update(a.tobytes())
    dist.barrier()
    emit('encoding',cand.size)
    scored=score(net,held,cand,rank,world,emit)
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
                  changes=changes,sha=sha(path),precision=precision,**stats)
        save(dest,info)
        emit('DONE',stats['hits'],stats['near'],stats['vs_near'])
    dist.barrier();dist.destroy_process_group()

def test():
    from verify_upper import jobs as reference
    guard()
    lens=np.sort(np.random.default_rng(219).integers(7,641,size=400000))[::-1]
    assert jobs(lens)==reference(lens)
    all_indices=np.arange(800000)
    qlen=(np.load(V4/'cache/train_select_384.npz')['x']!=0).sum(1)
    dl=np.load(V1/'cache/input.npz')['dlen']
    f=np.load(V1/'cache/folds.npy')
    for lengths in [np.repeat(lens,2)]+[np.sort((qlen[f==j,None]+dl[np.load(V1/'cache'/f'fold{j}_cand.npy')]).ravel())[::-1] for j in range(4)]:
        tbl=jobs(lengths)
        for j in range(8):
            sub=[b for b in tbl if b[0]%8==j]
            ids=np.concatenate([np.arange(i,i+8*n,8) for i,n,_ in sub])
            assert np.array_equal(ids,all_indices[j::8])
            assert all(lengths[i]<=w and i//8+n<=100000 for i,n,w in sub)
    fit,held,cand,initial,final,orders=fetch('0')
    assert orders[0].shape==(250,48)
    assert initial.shape==(2,len(fit),8) and final.shape==(len(fit),4)
    ref=summary('0',cand,np.zeros(cand.shape,dtype='float32'))
    assert ref['near']==get(EXP/'near_fold0.json')['hits']
    t=meta('train')
    c=BASE/'finetune_v1/cache'
    loc=np.stack([50000+t['idx'][fit],t['target'][fit]])
    a=np.load(c/'mlm_ids.npy',mmap_mode='r')[loc]
    assert np.array_equal((a!=0).sum(2),np.load(c/'mlm_len.npy')[loc])
    print('cascade passed grouping, lengths, exact 8 shards and prior OOF scores',len(held),ref['near'])

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
