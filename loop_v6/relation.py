"""Listwise NomicBERT pair model with learned contextual term interactions."""
from safe import *
from small_ce import torch, dist, nn, fn, DDP, contextlib, split_data, network, gpu
from mlm_fields import inputs
from nested import hard

def device_data():
    docs,q=inputs()
    raw=np.zeros((20000,384),np.int32)
    raw[np.concatenate([meta(k)['idx'] for k in ('train','valid')])]=q
    return dict(q=gpu(raw),d=gpu(docs[:,1:]),qlen=gpu((raw!=0).sum(1)),dlen=gpu((docs[:,1:]!=0).sum(1)))

def pack(data,qi,di,width=576):
    q,d=data['q'][qi],data['d'][di]
    a,b=data['qlen'][qi,None],data['dlen'][di,None]
    ix=torch.arange(width,device=q.device)[None,:]
    x=torch.where(ix<a,q.gather(1,ix.expand(len(q),-1).clamp_max(q.shape[1]-1)),
                  d.gather(1,(ix-a).clamp(0,d.shape[1]-1)))
    mask=ix<(a+b)
    return x.masked_fill(~mask,0),mask,a

class Interaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,96,bias=False))
        self.register_buffer('centers',torch.tensor([0.,.2,.4,.6,.75,.85,.95]))
        self.ff=nn.Sequential(nn.Linear(32,48),nn.GELU(),nn.Dropout(.12),nn.Linear(48,1))
        nn.init.zeros_(self.ff[-1].bias)
    def combine(self,best,exact,weight):
        kernel=torch.exp(-.5*((best.float()[:,:,None]-self.centers)/.105).square())
        active=(weight>0).float()
        def avg(z,w):return (z*w[:,:,None]).sum(1)/w.sum(1,keepdim=True).clamp_min(.01)
        feats=torch.cat([kernel,exact.float().unsqueeze(2)],2)
        return torch.cat([avg(feats,weight),avg(feats,active)],1)
    def forward(self,h,x,lens,idf):
        n=x.shape[1]
        pos=torch.arange(n,device=x.device)
        w=min(384,n)
        sub=pos[:min(191,n)]
        offset=(lens+sub).clamp_max(n-1)
        left=x[:,:w]
        right=x.gather(1,offset)
        qkeep=(left>103)&(pos[None,:w]<lens)
        dkeep=(right>103)&(lens+sub<n)
        embed=fn.normalize(self.project(h).float(),dim=-1,eps=1.e-5)
        doc=embed.gather(1,offset[:,:,None].expand(-1,-1,embed.size(2)))
        scores=torch.bmm(embed[:,:w],doc.transpose(1,2))
        both=qkeep[:,:,None]&dkeep[:,None,:]
        matches=(left[:,:,None]==right[:,None,:])&both
        vals=scores.masked_fill(~both,-1.)
        q=self.combine(vals.amax(2),matches.any(2),qkeep*idf[left])
        d=self.combine(vals.amax(1),matches.any(1),dkeep*idf[right])
        return self.ff(4.*torch.cat([q,d],1)).squeeze(-1).float()

class Relation(nn.Module):
    def __init__(self):
        super().__init__()
        base,_=network()
        self.model=base.model
        self.head=nn.ModuleDict(dict(cls=base.head,interaction=Interaction()))
        self.drop=nn.Dropout(.10)
        freq=np.load(V5/'cache/idf.npy')
        assert len(freq)==30528 and np.isfinite(freq).all()
        self.register_buffer('idf',torch.tensor(freq,dtype=torch.float32).clamp(.1,12.))
    def forward(self,x,m,q):
        h=self.model(input_ids=x,attention_mask=m).last_hidden_state
        base=self.head['cls'](self.drop(h[:,0])).squeeze(-1).float()
        return base+self.head['interaction'](h,x,q,self.idf)

def test():
    torch.set_num_threads(2);torch.manual_seed(33)
    model=Interaction()
    d=dict(q=torch.tensor([[101,355,458,102],[101,102,0,0]]),d=torch.tensor([[458,832,102],[102,0,0]]),
        qlen=torch.tensor([4,2]),dlen=torch.tensor([3,1]))
    ii=torch.arange(2)
    a,m,l=pack(d,ii,ii,8)
    assert m.sum(1).tolist()==[7,3] and a[0,2]==a[0,4]
    h=torch.randn(2,8,768,requires_grad=True)
    idf=torch.ones(30528)
    model.eval()
    out=model(h,a,l,idf)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(h.grad).all() and h.grad[0].abs().sum()>0 and h.grad[1].abs().sum()==0
    assert torch.allclose(out[:1],model(h[:1,:7],a[:1,:7],l[:1],idf),atol=1.e-5)
    print('relation masks, exact overlap, padding and gradients OK')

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

@torch.no_grad()
def infer(net,batch,query,cand,rank,world,emit):
    net.eval()
    lens=(batch['qlen'].cpu().numpy()[query,None]+batch['dlen'].cpu().numpy()[cand]).ravel()
    order=np.argsort(-lens,kind='stable')
    part=order[rank::world]
    assert len(part)*world==len(order)
    qi=gpu(query[part//200])
    di=gpu(cand.ravel()[part])
    output=torch.empty(len(part),device='cuda',dtype=torch.float16)
    j=0
    next_msg=0
    with torch.autocast('cuda',dtype=torch.float16):
        while j<len(part):
            if j>=next_msg:
                guard()
                emit('predict',j*world,len(order))
                next_msg=j+len(part)//10
            w=(int(lens[part[j]])+7)//8*8
            n=min(6144//w,len(part)-j,128)
            x,m,ql=pack(batch,qi[j:j+n],di[j:j+n],width=w)
            output[j:j+n]=net(x,m,ql).half()
            j+=n
    parts=[torch.empty_like(output) for _ in range(world)]
    dist.all_gather(parts,output)
    if rank==0:
        raw=np.empty(len(order),np.float16)
        raw[order]=torch.stack(parts,dim=1).flatten().cpu().numpy()
        assert np.isfinite(raw).all()
        return raw.reshape(cand.shape)

def run():
    guard()
    which,key=sys.argv[1:]
    assert key=='relation_'+which
    assert not (D/(key+'.npy')).exists() and not (EXP/(key+'.json')).exists()
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(771)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    begin=time.monotonic()
    def emit(*s):
        if not rank:print(key,round(time.monotonic()-begin,1),*s,flush=True)
    idx,gold,query,cand=split_data(which)
    net=Relation()
    count=sum(p.numel() for p in net.parameters() if p.requires_grad)
    net=net.cuda()
    data=device_data()
    emit('ready',len(idx),len(query),count)
    train,neg=tune(net,data,idx,gold,rank,world,emit,which)
    if not rank:
        weights={k:v.detach().cpu() for k,v in net.named_parameters() if v.requires_grad}
        digest=hashlib.sha256()
        for k,v in weights.items():
            assert torch.isfinite(v).all()
            digest.update(k.encode())
            digest.update(v.numpy().tobytes())
        if which=='valid':
            path=R/key/'weights.pt'
            with path.open('xb') as f:
                torch.save(weights,f);f.flush();os.fsync(f.fileno())
            stored=torch.load(path,map_location='cpu',weights_only=True)
            assert all(torch.equal(v,stored[k]) for k,v in weights.items())
    dist.barrier()
    raw=infer(net,data,query,cand,rank,world,emit)
    if not rank:
        file=D/(key+'.npy')
        persist(file,raw)
        assert np.array_equal(raw,np.load(file))
        obj=dict(which=which,script=sha(Path(__file__)),mining=sha(ROOT/'nested.py'),parameters=count,sha=sha(file),
                 q=len(query),fit=len(idx),negative_sha=neg,history=train,weights=digest.hexdigest(),
                 cand=hashlib.sha256(cand.tobytes()).hexdigest(),seconds=time.monotonic()-begin)
        if which=='valid':obj['saved']=sha(path)
        save(EXP/(key+'.json'),obj)
        emit('DONE',len(query))
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
