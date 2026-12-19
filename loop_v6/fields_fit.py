"""Controlled interaction of per-term neural scores with an extended candidate model."""
from safe import *
from group_rank import torch, nn, F, claim, to_device
from term_deep import Match, predict, SOURCES
from evaluate import paired
import importlib

class Unified(Match):
    def __init__(self,width,use):
        super().__init__(True)
        self.use=use
        branch=nn.Linear(width,128)
        if use:
            fc=nn.Linear(width+16,128)
            with torch.no_grad():
                fc.weight[:,:width].copy_(branch.weight)
                fc.weight[:,width:].zero_()
                fc.bias.copy_(branch.bias)
        else:
            fc=branch
            self.word.requires_grad_(False)
        self.rank.project[0]=fc
    def forward(self,x,t,flags):
        if self.use:return super().forward(x,t,flags)
        return self.rank(x)

def test():
    torch.set_num_threads(2)
    x=torch.randn(3,200,500)
    t=torch.randn(3,96,31)
    t[:,:,15]=1.
    f=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    torch.manual_seed(712)
    plain=Unified(500,False)
    torch.manual_seed(712)
    deep=Unified(500,True)
    p=plain.eval()(x,t,f)
    q=deep.eval()(x,t,f)
    assert torch.allclose(p,q,atol=2.e-5)
    opt=torch.optim.AdamW(deep.parameters())
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss=deep(x,t,f).square().mean()
        loss.backward()
        opt.step()
    assert deep.word[0].weight.grad.abs().sum()>0
    print('paired initialization and term gradients OK')

def learn(key,train,y,valid,order,mean,std):
    guard()
    ref=key.rsplit('_',1)[0]+'_tree'
    out=R/key
    out.mkdir(exist_ok=False)
    torch.manual_seed(71176)
    net=Unified(train[0].shape[-1],key.endswith('_deep')).cuda()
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
    restored=Unified(train[0].shape[-1],key.endswith('_deep')).cuda()
    chk=torch.load(path,map_location='cpu',weights_only=True)
    restored.load_state_dict(chk['state'])
    assert torch.equal(chk['mean'],mean.cpu()) and torch.equal(chk['std'],std.cpu())
    assert np.array_equal(first,predict(restored,valid,order))
    ids=stage()['lam']
    assert np.array_equal(ids,np.load(D/(ref+'_ids.npy')))
    top=np.take_along_axis(ids,np.argsort(-first,axis=1,kind='stable')[:,:10],1)
    os.link(D/(ref+'_ids.npy'),D/(key+'_ids.npy'))
    persist(D/(key+'_scores.npy'),first)
    persist(D/(key+'_top10.npy'),top)
    truth=meta('valid')['target']
    result=dict(hits=r10(top,truth),history=hist,sha=sha(path),script=sha(Path(__file__)),
          data=sha(ROOT/'fields_data.py'),parents=[sha(ROOT/k) for k in ('term_fields.py','term_deep.py','train_sets.py')],scores=sha(D/(key+'_scores.npy')),
          vs_tree=paired(top,np.load(D/(ref+'_top10.npy')),truth))
    save(EXP/(key+'.json'),result)
    print(key,'DONE',result['hits'],flush=True)

def fit(name,data,launch):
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
    for suffix in ('_direct','_deep'):
        learn('trial_'+name+suffix,train,target,valid,order,mean,std)

def register(path):
    guard()
    key=path.stem
    prior,kind=key.rsplit('_',1)
    assert kind in ('direct','deep')
    source=importlib.import_module(prior)
    assert source.KEY==prior and sha(ROOT/(prior+'.py'))==get(ROOT/'cards'/(prior+'.json'))['code_sha']
    a=get(EXP/(key+'.json'))
    assert a['sha']==sha(R/key/'model.pt') and a['script']==sha(Path(__file__))
    assert a['parents']==[sha(ROOT/k) for k in ('term_fields.py','term_deep.py','train_sets.py')]
    assert a['data']==sha(ROOT/'fields_data.py') and a['scores']==sha(D/(key+'_scores.npy'))
    assert r10(np.load(D/(key+'_top10.npy')),meta('valid')['target'])==a['hits']
    card=ROOT/'cards'/(key+'.json')
    assert not card.exists()
    save(card,dict(key=key,split='valid',training_data='train_only',n=2000,base_models=['mlm','dlm','ltg','nomic','scratch'],
                   reviewed=True,sources=SOURCES+source.SOURCES,code_sha=sha(path),implementation=a['script'],hits=a['hits'],
                   hypothesis='Does a neural weighting of matches for each term improve a candidate attention ranker?'))
    print(key,a['hits'],a['vs_tree'])

if __name__=='__main__':test()
