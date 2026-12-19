"""Learn query-dependent term weighting and train it jointly with a candidate set ranker."""
from safe import *
from group_rank import torch, nn, F, claim, to_device, Ranker
from evaluate import paired
KEYS=['trial_term_solo','trial_term_deep']
SOURCES=['https://arxiv.org/abs/1711.08611','https://arxiv.org/abs/1910.10687',
         'https://arxiv.org/abs/1912.05891']

class Match(nn.Module):
    def __init__(self,with_base):
        super().__init__()
        self.with_base=with_base
        self.rank=Ranker(True)
        self.word=nn.Sequential(nn.Linear(31,48),nn.GELU(),nn.Linear(48,48),nn.GELU(),nn.Linear(48,32))
        self.register_buffer('bits',torch.tensor([1,2,4,8],dtype=torch.uint8))
        fc=nn.Linear(16+424*int(with_base),128)
        if with_base:
            with torch.no_grad():
                fc.weight[:,:424].copy_(self.rank.project[0].weight)
                fc.weight[:,424:].zero_()
                fc.bias.copy_(self.rank.project[0].bias)
        self.rank.project[0]=fc
    def forward(self,x,t,flags):
        # t basis column 15 is a mask for non-padded terms.
        mask=t[:,:,15:16]
        w=(self.word(t)*mask).view(len(t),-1,8)
        binary=flags[:,:,:,None].bitwise_and(self.bits).ne(0)
        binary=binary.permute(0,2,1,3).flatten(2).to(w.dtype)
        signal=torch.bmm(binary,w).float()
        r=(signal-signal.mean(1,keepdim=True))/(signal.std(1,unbiased=False,keepdim=True)+.12)
        pieces=[signal.clamp(-12.,12.)*.25,r.clamp(-6.,6.)]
        if self.with_base:pieces.insert(0,x)
        return self.rank(torch.cat(pieces,-1))

def test():
    torch.set_num_threads(2)
    torch.manual_seed(994)
    x=torch.randn(3,200,424)
    t=torch.randn(3,96,31)
    t[:,:,15]=1.
    t[:,85:,15]=0.
    flags=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    pc,pt=torch.randperm(200),torch.randperm(96)
    for use in (False,True):
        net=Match(use).eval()
        z=net(x,t,flags)
        zz=net(x[:,pc],t[:,pt],flags[:,pt][:,:,pc])
        assert torch.allclose(z[:,pc],zz,atol=2.e-5)
        flags2=flags.clone()
        flags2[:,85:]=0
        assert torch.allclose(z,net(x,t,flags2),atol=2.e-5)
        z.square().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    print('term masking, candidate and word permutation, gradient OK')

@torch.no_grad()
def predict(net,data,order):
    net.eval()
    x,t,f=data
    scores=torch.cat([net(a.float(),b.float(),c) for a,b,c in zip(x.split(32),t.split(32),f.split(32))])
    assert torch.isfinite(scores).all()
    p=torch.arange(199,-1,-1,device=x.device)
    rev=net(x[:32,p].float(),t[:32].float(),f[:32,:,p])
    assert torch.allclose(scores[:32,p],rev,atol=5.e-5,rtol=2.e-5)
    return np.take_along_axis(scores.cpu().numpy(),order,1)

def learn(key,train,y,valid,order,mean,std):
    guard()
    out=R/key
    out.mkdir(exist_ok=False)
    torch.manual_seed(71176)
    net=Match(key==KEYS[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.012,fused=True)
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,.0012,epochs=7,steps_per_epoch=(len(y)+63)//64,pct_start=.12)
    scale=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2400)
    hist=[]
    for ep in range(7):
        guard()
        net.train()
        seen=torch.zeros(2,device='cuda')
        seq=torch.as_tensor(np.random.default_rng(700+ep).permutation(len(y)),device='cuda')
        skip=0
        for j,ii in enumerate(seq.split(64)):
            if j%50==0:guard()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):z=net(*(a[ii] for a in train))
            loss=F.cross_entropy(z,y[ii])
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            old=scale.get_scale()
            scale.step(opt);scale.update()
            if scale.get_scale()>=old:plan.step()
            else:skip+=1
            seen+=torch.stack([loss.detach()*len(ii),(z.detach().topk(10,1).indices==y[ii,None]).any(1).sum()])
        assert skip<5 and torch.isfinite(seen).all()
        hist.append(dict(epoch=ep+1,skips=skip,stats=(seen/len(y)).tolist()))
        print(key,'train',hist[-1],flush=True)
    path=out/'model.pt'
    with path.open('xb') as h:torch.save(dict(state=net.state_dict(),mean=mean,std=std),h)
    first=predict(net,valid,order)
    restored=Match(key==KEYS[1]).cuda()
    chk=torch.load(path,map_location='cpu',weights_only=True)
    restored.load_state_dict(chk['state'])
    assert torch.equal(chk['mean'],mean.cpu()) and torch.equal(chk['std'],std.cpu())
    assert np.array_equal(first,predict(restored,valid,order))
    ids=stage()['lam']
    assert np.array_equal(ids,np.load(D/'trial_setrank_ids.npy'))
    top=np.take_along_axis(ids,np.argsort(-first,axis=1,kind='stable')[:,:10],1)
    os.link(D/'trial_setrank_ids.npy',D/(key+'_ids.npy'))
    persist(D/(key+'_scores.npy'),first)
    persist(D/(key+'_top10.npy'),top)
    truth=meta('valid')['target']
    result=dict(hits=r10(top,truth),history=hist,sha=sha(path),script=sha(Path(__file__)),
          data=sha(ROOT/'term_fields.py'),scores=sha(D/(key+'_scores.npy')),
          vs_set=paired(top,np.load(D/'trial_setrank_top10.npy'),truth))
    save(EXP/(key+'.json'),result)
    print(key,'DONE',result['hits'],flush=True)

def fit(data,launch):
    guard()
    claim(launch)
    torch.set_num_threads(3)
    x,y,v,order,s,f,sv,fv=data
    flat=x.reshape(-1,x.shape[-1])
    mu=flat.mean(0,dtype=np.float64)
    var=sum(np.square(flat[k:k+40000]-mu).sum(0) for k in range(0,len(flat),40000))/len(flat)
    mean=torch.tensor(mu,device='cuda',dtype=torch.float32)
    std=torch.tensor(np.sqrt(var).clip(1.e-5),device='cuda',dtype=torch.float32)
    def pack(a,b,c):
        return to_device(a,mean,std),torch.from_numpy(b).cuda().half(),torch.from_numpy(c).cuda()
    train=pack(x,s,f)
    valid=pack(v,sv,fv)
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    for key in KEYS:learn(key,train,target,valid,order,mean,std)

def register(path):
    guard()
    key=path.stem
    assert key in KEYS
    a=get(EXP/(key+'.json'))
    assert a['sha']==sha(R/key/'model.pt') and a['script']==sha(Path(__file__))
    assert a['data']==sha(ROOT/'term_fields.py') and a['scores']==sha(D/(key+'_scores.npy'))
    assert r10(np.load(D/(key+'_top10.npy')),meta('valid')['target'])==a['hits']
    card=ROOT/'cards'/(key+'.json')
    assert not card.exists()
    save(card,dict(key=key,split='valid',training_data='train_only',n=2000,base_models=['mlm','dlm','ltg','nomic','scratch'],
                   reviewed=True,sources=SOURCES,code_sha=sha(path),implementation=a['script'],hits=a['hits'],
                   hypothesis='Does a neural weighting of matches for each term improve a candidate attention ranker?'))
    print(key,a['hits'],a['vs_set'])

if __name__=='__main__':test()
