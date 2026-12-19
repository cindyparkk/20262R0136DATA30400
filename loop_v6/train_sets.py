"""Compare an independent network with listwise self-attention on 212 identical inputs."""
from safe import *
import subprocess, socket
import torch
from torch import nn
from torch.nn import functional as F
from evaluate import paired
PAPERS=['https://arxiv.org/abs/1912.05891','https://arxiv.org/abs/1910.09676']
KEYS=['trial_list_mlp','trial_setrank']

def claim(launch):
    assert socket.gethostname().split('.')[0]=='ai5' and launch['server']=='ai5'
    assert 0<=time.time()-launch['timestamp']<=60
    uid=launch['uuid']
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.used,memory.free',
                      '--format=csv,noheader,nounits'],text=True)
    matches=[line.split(',') for line in rows.splitlines() if line.split(',')[0].strip()==uid]
    assert len(matches)==1
    util,used,free=map(int,matches[0][1:])
    assert util==0 and used<550 and free>9700
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    assert torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    print('sets GPU confirmed',util,used,free,flush=True)

class Ranker(nn.Module):
    def __init__(self,interact):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(424,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.12),nn.Linear(128,64))
        self.norm=nn.LayerNorm(64)
        self.interact=interact
        self.ff=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,64))
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1,bias=False))
        if interact:
            self.qkv=nn.Linear(64,192,bias=False)
            self.out=nn.Linear(64,64)
    def forward(self,x):
        h=self.project(x)
        if self.interact:
            b,n,_=h.shape
            q,k,v=self.qkv(self.norm(h)).view(b,n,3,4,16).permute(2,0,3,1,4).unbind(0)
            z=F.scaled_dot_product_attention(q,k,v)
            h=h+self.out(z.transpose(1,2).reshape(b,n,64))
        else:h=self.norm(h)
        return self.head(h+self.ff(h)).squeeze(-1).float()

def normalize(x,mean,std):
    r=(x-mean)/std
    s=(r-r.mean(1,keepdim=True))/(r.std(1,keepdim=True,unbiased=False)+.08)
    return torch.cat([r.clamp(-6,6),s.clamp(-6,6)],-1)

def to_device(x,mu,sigma):
    result=torch.empty((len(x),200,424),dtype=torch.float16,device='cuda')
    for j in range(0,len(x),128):
        guard()
        z=torch.from_numpy(x[j:j+128]).cuda()
        if not torch.isfinite(z).all():raise ValueError('nonfinite feature')
        result[j:j+128]=normalize(z,mu,sigma).half()
    return result

@torch.no_grad()
def predict(net,x,order):
    net.eval()
    # Evaluate in float32. There is no positional encoding in either network.
    scores=torch.cat([net(z.float()) for z in x.split(32)])
    perm=torch.arange(199,-1,-1,device=x.device)
    z=net(x[:32,perm].float())
    assert torch.allclose(z,scores[:32,perm],rtol=2.e-5,atol=3.e-5)
    return np.take_along_axis(scores.cpu().numpy(),order,axis=1)

def learn(key,x,y,v,order,mean,std):
    guard()
    dest=R/key;dest.mkdir(exist_ok=False)
    torch.manual_seed(71176)
    net=Ranker(key=='trial_setrank').cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.012,fused=True)
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,.0012,epochs=7,steps_per_epoch=(len(x)+63)//64,pct_start=.12)
    scale=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2400)
    history=[]
    for epoch in range(7):
        guard()
        net.train()
        stats=torch.zeros(2,device='cuda')
        skips=0
        order_tr=torch.as_tensor(np.random.default_rng(700+epoch).permutation(len(x)),device='cuda')
        for j,ii in enumerate(order_tr.split(64)):
            if j%50==0:guard()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred=net(x[ii])
            loss=F.cross_entropy(pred,y[ii])
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            old=scale.get_scale()
            scale.step(opt);scale.update()
            if scale.get_scale()>=old:plan.step()
            else:skips+=1
            stats+=torch.stack([loss.detach()*len(ii),(pred.detach().topk(10,1).indices==y[ii,None]).any(1).sum()])
        assert skips<5 and torch.isfinite(stats).all()
        history.append(dict(epoch=epoch+1,skips=skips,stats=(stats/len(x)).tolist()))
        print(key,'train',history[-1],flush=True)
    saved=dest/'model.pt'
    with saved.open('xb') as f:
        torch.save(dict(state=net.state_dict(),mean=mean,std=std),f)
        f.flush();os.fsync(f.fileno())
    first=predict(net,v,order)
    model=Ranker(key=='trial_setrank').cuda()
    ck=torch.load(saved,map_location='cpu',weights_only=True)
    assert torch.equal(ck['mean'],mean.cpu()) and torch.equal(ck['std'],std.cpu())
    model.load_state_dict(ck['state'])
    again=predict(model,v,order)
    assert np.array_equal(first,again)
    ids=stage()['lam']
    assert np.array_equal(ids,np.load(D/'trial_joint_tree_ids.npy'))
    result=np.take_along_axis(ids,np.argsort(-first,axis=1,kind='stable')[:,:10],1)
    os.link(D/'trial_joint_tree_ids.npy',D/(key+'_ids.npy'))
    persist(D/(key+'_scores.npy'),first)
    persist(D/(key+'_top10.npy'),result)
    gold=meta('valid')['target']
    count=r10(result,gold)
    save(EXP/(key+'.json'),dict(hits=count,history=history,script=sha(Path(__file__)),data=sha(ROOT/'sets_data.py'),
        sha=sha(saved),pred_sha=sha(D/(key+'_scores.npy')),vs_tree=paired(result,np.load(D/'trial_joint_tree_top10.npy'),gold)))
    print(key,'DONE',count,flush=True)

def fit(batch,launch):
    guard()
    claim(launch)
    torch.set_num_threads(3)
    x,y,v,order=batch
    # Fit the normalization on training rows only, in 64-bit accumulation.
    flat=x.reshape(-1,x.shape[-1])
    mu=flat.mean(0,dtype=np.float64)
    var=sum(np.square(flat[k:k+40000]-mu).sum(0) for k in range(0,len(flat),40000))/len(flat)
    mean=torch.tensor(mu,device='cuda',dtype=torch.float32)
    std=torch.tensor(np.sqrt(var).clip(1.e-5),device='cuda',dtype=torch.float32)
    train=to_device(x,mean,std)
    valid=to_device(v,mean,std)
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    for key in KEYS:learn(key,train,target,valid,order,mean,std)

def register(wrapper):
    guard()
    key=wrapper.stem
    assert key in KEYS
    a=get(EXP/(key+'.json'))
    assert a['script']==sha(Path(__file__)) and a['data']==sha(ROOT/'sets_data.py')
    assert a['sha']==sha(R/key/'model.pt') and a['pred_sha']==sha(D/(key+'_scores.npy'))
    assert a['hits']==r10(np.load(D/(key+'_top10.npy')),meta('valid')['target'])
    card=ROOT/'cards'/(key+'.json')
    assert not card.exists()
    save(card,dict(key=key,n=2000,split='valid',training_data='train_only',base_models=['mlm','dlm','ltg','nomic','scratch'],
        sources=PAPERS,hypothesis='Compare self attention and MLP on the same 212 OOF features',
        reviewed=True,code_sha=sha(wrapper),implementation=a['script'],hits=a['hits']))
    print(key,a['hits'],a['vs_tree'])
