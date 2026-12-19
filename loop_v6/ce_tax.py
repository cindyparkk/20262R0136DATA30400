"""Two matched training runs with or without same-leaf OOF negatives."""
from safe import *
from ce_train import CrossEncoder,torch,dist,DDP,nn,fn,contextlib
from evaluate6 import norm
from evaluate import paired
MODES=('plain','tax')
PAPER='https://aclanthology.org/2025.acl-long.1521/'

def mining(mode):
    assert mode in MODES
    t=meta('train')
    c=np.full(50000,-1,dtype=np.int32)
    y=t['target']
    assert len(np.unique(y))==16000 and np.min(t['category'])>=0
    c[y]=t['category']
    old=np.load(V5/'cache/spread_groups.npy')
    a=np.load(V5/'cache/lam.npy')
    check(a)
    assert np.array_equal(np.sort(a,axis=1),np.sort(np.load(V5/'cache/oof.npy'),axis=1))
    assert np.array_equal(old[:,0],y)
    out=old.copy()
    rng=np.random.default_rng(63001)
    # Keep the hardest negative, then sample in the original two rank intervals.
    for i,row in enumerate(a):
        wrong=row[row!=y[i]]
        for j,band in enumerate([wrong[:5],wrong[5:18],wrong[18:49]],1):
            assert old[i,j] in band
            if j==1 or mode=='plain':continue
            same=band[c[band]==c[y[i]]]
            if len(same):out[i,j]=rng.choice(same)
    check(out)
    assert (out[:,1:,None]==a[:,None,:50]).any(2).all()
    return out,dict(sha=hashlib.sha256(out.tobytes()).hexdigest(),changed=int((old!=out).sum()),
                    n_same=int((c[out[:,1:]]==c[y,None]).sum()),n=48000)

def tensor(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.long)

def inputs(split):
    assert split in ('train','valid')
    cache=V4/'cache' if split=='train' else BASE/'contrast_v3/cache'
    x=np.load(cache/(split+'_select_384.npz'))['x']
    lengths=(x!=0).sum(1)
    assert x.shape==(16000 if split=='train' else 2000,384)
    assert (x[np.arange(len(x)),lengths-1]==102).all() and ((x==102).sum(1)==5).all()
    raw=np.load(V1/'cache/input.npz')
    return tuple(map(tensor,(x,lengths,raw['d'],raw['dlen'])))

def pack(batch,iq,ir,w=640):
    q,ql,d,dl=batch
    a,b=ql[iq,None],dl[ir,None]
    ix=torch.arange(w,device=q.device)[None,:]
    sel=ix<a
    mask=ix<(a+b)
    both=torch.where(sel,q[iq].gather(1,ix.expand(len(iq),-1).clamp_max(383)),
                     d[ir].gather(1,(ix-a).clamp(0,255)))
    return both.masked_fill(~mask,0),mask

def train(net,mode,rank,world,emit):
    assert world in (1,2,4,8)
    data=inputs('train')
    groups,info=mining(mode)
    emit('negative counts',info['n_same'],info['changed'])
    g=tensor(groups)
    net.model.requires_grad_(False)
    for layer in net.model.encoder.layers[-4:]:layer.requires_grad_(True)
    body=[p for p in net.model.parameters() if p.requires_grad]
    params=[dict(params=[p for p in body if p.ndim>1],weight_decay=.01),
            dict(params=[p for p in body if p.ndim<2],weight_decay=0.),
            dict(params=list(net.head.parameters()),weight_decay=0.)]
    model=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(892+rank)
    opt=torch.optim.AdamW(params,lr=4e-6,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2000)
    model.train()
    net.model.eval()
    for layer in net.model.encoder.layers[-4:]:layer.train()
    accum=16//world
    order=tensor(np.random.default_rng(4943).permutation(16000).reshape(500,accum,world,2)[:,:,rank,:].copy())
    stats=torch.zeros(2,device='cuda')
    skip=0
    for j in range(500):
        if j%25==0:guard()
        scale=min((j+1)/50,.1+.9*(499-j)/450)
        for group,rate in zip(opt.param_groups,(4e-6,4e-6,1e-5)):group['lr']=rate*scale
        opt.zero_grad(set_to_none=True)
        for k in range(accum):
            iq=order[j,k]
            x,m=pack(data,iq.repeat_interleave(4),g[iq].flatten())
            with model.no_sync() if k+1<accum else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.float16):
                    scores=model(x,m).reshape(2,4)
                loss=-fn.log_softmax(scores,dim=1)[:,0].mean()
                scaler.scale(loss/accum).backward()
            stats+=torch.stack([loss.detach(),(scores.detach().argmax(1)==0).float().mean()])
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        before=scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skip+=int(scaler.get_scale()<before)
        assert skip<15 and torch.isfinite(stats).all()
        if j in (0,9) or (j+1)%50==0:
            z=stats.clone()
            dist.all_reduce(z)
            metrics=(z/(16*(j+1))).tolist()
            emit('train',j+1,metrics,skip)
    opt.zero_grad(set_to_none=True)
    return dict(negatives=info,train=metrics,skips=skip,world=world)

@torch.no_grad()
def infer(net,rank,world,emit):
    net.eval()
    batch=inputs('valid')
    ids=stage()['lam']
    lens=(batch[1].cpu().numpy()[:,None]+batch[3].cpu().numpy()[ids]).ravel()
    order=np.argsort(-lens,kind='stable')
    assert len(order)%world==0
    sub=order[rank::world]
    q=tensor(sub//200)
    d=tensor(ids.ravel()[sub])
    buf=torch.empty(len(sub),device='cuda')
    a=0;step=0
    with torch.autocast('cuda',dtype=torch.float16):
        while a<len(sub):
            if step%250==0:
                guard()
                emit('predict',a*world,len(order))
            w=(int(lens[sub[a]])+7)//8*8
            b=min(len(sub),a+min(8192//w,128))
            x,m=pack(batch,q[a:b],d[a:b],w)
            buf[a:b]=net(x,m)
            a=b
            step+=1
    all_scores=[torch.empty_like(buf) for _ in range(world)]
    dist.all_gather(all_scores,buf)
    if not rank:
        raw=np.empty(len(order),dtype=np.float32)
        raw[order]=torch.stack(all_scores,1).flatten().cpu().numpy()
        return raw.reshape(2000,200)

def ranker(raw):
    assert raw.shape==(2000,200) and np.isfinite(raw).all()
    ids=stage()['lam']
    old=np.load(D/'valid_spread.npy')
    assert sha(D/'valid_spread.npy')==get(EXP/'wide_spread.json')['sha']
    assert np.array_equal(ids,np.load(D/'trial_bridge_ids.npy'))
    base=np.load(D/'trial_bridge_scores.npy')
    score=base+.4*(norm(raw)-norm(old))
    def top(x):
        return np.take_along_axis(ids,np.argsort(-x,axis=1,kind='stable')[:,:10],1)
    y=meta('valid')['target']
    parent=top(base)
    assert np.array_equal(parent,np.load(D/'trial_bridge_top10.npy'))
    result=top(score)
    stats=dict(hits=r10(result,y),alone=r10(top(raw),y),vs_parent=paired(result,parent,y))
    return dict(ids=ids,top10=result,scores=score),stats

def run():
    guard()
    mode,key=sys.argv[1:]
    assert mode in MODES and key=='trial_ce_'+mode
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(304)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*args):
        if not rank:print(key,round(time.monotonic()-start,1),*args,flush=True)
    src=V1/'runs/ce/epoch2.pt'
    assert sha(src)==get(src.with_suffix('.json'))['sha']
    net=CrossEncoder()
    net.load_state_dict(torch.load(src,map_location='cpu',weights_only=True))
    net.cuda()
    config=train(net,mode,rank,world,emit)
    if not rank:
        path=R/key/'update.pt'
        assert not path.exists()
        changed={k:v.detach().cpu() for k,v in net.named_parameters() if v.requires_grad}
        temp=path.with_suffix('.tmp')
        with temp.open('xb') as h:
            torch.save(changed,h)
            h.flush()
            os.fsync(h.fileno())
        loaded=torch.load(temp,map_location='cpu',weights_only=True)
        assert set(loaded)==set(changed) and all(torch.equal(v,loaded[k]) for k,v in changed.items())
        os.replace(temp,path)
        emit('checkpoint verified',path.stat().st_size)
        del changed,loaded
        config.update(source=sha(src),checkpoint=sha(path),script=sha(Path(__file__)))
    dist.barrier()
    raw=infer(net,rank,world,emit)
    if not rank:
        pred,stats=ranker(raw)
        for k,v in dict(raw=raw,**pred).items():persist(D/f'{key}_{k}.npy',v)
        save(EXP/(key+'.json'),dict(**stats,**config,elapsed=time.monotonic()-start))
        emit('DONE',stats['hits'],stats['alone'])
    dist.barrier()
    dist.destroy_process_group()

def register(mode,wrapper):
    guard()
    key='trial_ce_'+mode
    assert wrapper.stem==key
    report=get(EXP/f'{key}.json')
    assert sha(Path(__file__))==report['script'] and sha(R/key/'update.pt')==report['checkpoint']
    assert sha(V1/'runs/ce/epoch2.pt')==report['source']
    assert mining(mode)[1]==report['negatives']
    a,s=ranker(np.load(D/f'{key}_raw.npy'))
    assert all(np.array_equal(v,np.load(D/f'{key}_{k}.npy')) for k,v in a.items())
    assert all(report[k]==v for k,v in s.items())
    path=ROOT/'cards'/f'{key}.json'
    assert not path.exists()
    save(path,dict(key=key,split='valid',n=2000,training_data='train_only',
        base_models=['nomic','mlm','dlm','ltg','scratch'],sources=[PAPER],implementation=report['script'],
        hypothesis='384 selected review tokens and 256 product tokens, changing OOF selection: '+mode,
        reviewed=True,code_sha=sha(wrapper),hits=s['hits']))
    print(key,'registered',s['hits'])

if __name__=='__main__':run()
