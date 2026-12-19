"""Compare self-attention with and without dropout consistency on additional OOF features."""
from safe import *
import subprocess, socket
import torch
from torch import nn
from torch.nn import functional as F
from evaluate import paired
PAPERS=['https://arxiv.org/abs/1912.05891','https://arxiv.org/abs/1910.09676']
import importlib
from train_sets import Ranker, normalize, predict
PAPERS.append('https://arxiv.org/abs/2106.14448')
def create(width):
    net=Ranker(True)
    net.project[0]=nn.Linear(width,128)
    return net.cuda()

def consistency(p,q):
    # Jeffreys divergence between listwise distributions, averaged over both directions.
    return .5*((p.softmax(-1)-q.softmax(-1))*(p-q)).sum(-1).mean()


def claim(launch):
    assert socket.gethostname().split('.')[0]==launch['server'] and launch['server'] in ('ai5','ai8')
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

def to_device(x,mu,sigma):
    result=torch.empty((len(x),200,2*x.shape[-1]),dtype=torch.float16,device='cuda')
    for j in range(0,len(x),128):
        guard()
        z=torch.from_numpy(x[j:j+128]).cuda()
        if not torch.isfinite(z).all():raise ValueError('nonfinite feature')
        result[j:j+128]=normalize(z,mu,sigma).half()
    return result

def learn(key,x,y,v,order,mean,std):
    guard()
    dest=R/key;dest.mkdir(exist_ok=False)
    torch.manual_seed(71176)
    net=create(x.shape[-1])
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
                if key.endswith('_rdrop'): second=net(x[ii])
            loss=F.cross_entropy(pred,y[ii])
            if key.endswith('_rdrop'):
                loss=(loss+F.cross_entropy(second,y[ii]))*.5+.7*consistency(pred,second)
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
    model=create(x.shape[-1])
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
    save(EXP/(key+'.json'),dict(hits=count,history=history,script=sha(Path(__file__)),data=sha(ROOT/'group_data.py'),
        sha=sha(saved),pred_sha=sha(D/(key+'_scores.npy')),model_core=sha(ROOT/'train_sets.py'),width=x.shape[-1]//2,
        vs_tree=paired(result,np.load(D/(key.rsplit('_',1)[0]+'_tree_top10.npy')),gold)))
    print(key,'DONE',count,flush=True)

def fit(name,batch,launch):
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
    for suffix in ['_attn','_rdrop']:
        learn('trial_'+name+suffix,train,target,valid,order,mean,std)

def register(wrapper):
    guard()
    key=wrapper.stem
    source,suffix=key.rsplit('_',1)
    assert suffix in ('attn','rdrop')
    feat=importlib.import_module(source)
    assert feat.KEY==source and sha(ROOT/(source+'.py'))==get(ROOT/'cards'/(source+'.json'))['code_sha']
    a=get(EXP/(key+'.json'))
    assert a['model_core']==sha(ROOT/'train_sets.py')
    assert a['script']==sha(Path(__file__)) and a['data']==sha(ROOT/'group_data.py')
    assert a['sha']==sha(R/key/'model.pt') and a['pred_sha']==sha(D/(key+'_scores.npy'))
    assert a['hits']==r10(np.load(D/(key+'_top10.npy')),meta('valid')['target'])
    card=ROOT/'cards'/(key+'.json')
    assert not card.exists()
    save(card,dict(key=key,n=2000,split='valid',training_data='train_only',base_models=['mlm','dlm','ltg','nomic','scratch'],
        sources=PAPERS+feat.SOURCES,hypothesis='Test attention and dropout consistency for '+source,
        reviewed=True,code_sha=sha(wrapper),implementation=a['script'],hits=a['hits']))
    print(key,a['hits'],a['vs_tree'])
