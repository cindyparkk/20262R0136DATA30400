"""Neural part of the 1,643/2,000 frozen configuration. No updates to any parameter."""
from entry import *
from concurrent.futures import ThreadPoolExecutor
from train import torch,encoder,embed
from rankers import models,rrf
from ce_train import CrossEncoder
from relation import Relation
from view_dual import construct,separate
import long_windows,key_windows,ce_delta,io
import length_audit,hybrid,hybrid_check,taxonomy_fit
from scipy.special import softmax
from scipy import sparse
from torch.nn import functional as fn
import functools,copy
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(304)
S=BASE/'submission_v1/cache'
T=V4/'runs'

def load(path,expected):
    assert sha(path)==expected
    return torch.load(path,map_location='cpu',weights_only=True)

def dual(k):
    if k=='multi':
        info=get(V4/'exports/multi.json')
        assert info['best_epoch']>0
        p=T/k
        target=info['sha']
    else:
        p=T/models()[k]
        target=get(p/'result.json')['checkpoint_sha256']
    if k in ('multi','nomic'):net=encoder('nomic')
    else:
        parent=BASE/'frozen_compare'
        src=parent/k/'model'
        info=get(parent/'manifest.json')[k]
        for f,h in info['sha256'].items():assert sha(src/f)==h
        if k=='ltg':
            from frozen_compare.ltg.model.modeling_ltgbert import LtgBertModel,LtgBertConfig
            net=LtgBertModel(LtgBertConfig.from_pretrained(src,local_files_only=True))
        else:
            from transformers import BertModel,BertConfig
            net=BertModel(BertConfig.from_pretrained(src,local_files_only=True),add_pooling_layer=False)
    net.load_state_dict(load(p/'best.pt',target),strict=True)
    return net.eval().requires_grad_(False)

def restore(module,state):
    tr={k:t for k,t in module.named_parameters() if t.requires_grad}
    assert tr.keys()==state.keys()
    with torch.no_grad():
        for k,t in tr.items():
            assert t.shape==state[k].shape
            t.copy_(state[k])
    return module.eval().requires_grad_(False)

def batches(length,budget):
    order=np.argsort(-length,kind='stable')
    pos=0
    while pos<len(order):
        width=(int(length[order[pos]])+7)//8*8
        sl=order[pos:pos+min(192,budget//width)]
        yield sl,width
        pos+=len(sl)

@torch.no_grad()
def encode(net,x,pad=0,side=None,budget=8192):
    lens=(x!=pad).sum(1)
    u=torch.as_tensor(x,dtype=torch.long,device='cuda')
    vectors=torch.empty((len(x),768),device='cuda')
    if side is not None:weights=torch.zeros_like(u,dtype=torch.float32)
    for j,(sl,width) in enumerate(batches(lens,budget)):
        if j%200==0:guard()
        idx=torch.as_tensor(sl,device='cuda')
        ids=u[idx,:width]
        if side is None:vectors[idx]=embed(net,ids,ids.ne(pad))
        else:
            vec,z=net.tower(ids,side)
            vectors[idx]=vec
            weights[idx,:ids.shape[1]]=z.gather(1,ids)
    assert torch.isfinite(vectors).all() and (vectors.norm(dim=1)-1.).abs().max()<.001
    if side is None:return vectors
    return vectors,weights.cpu().numpy()

def tops(z):
    v,idx=torch.topk(z,201,dim=1)
    # Break ties by the catalog ordering used by the original stable argsort.
    idx=idx[:,:200].sort(1).values
    out=idx.gather(1,torch.argsort(z.gather(1,idx),dim=1,descending=True,stable=True))
    ties=v[:,199]==v[:,200]
    if ties.any():out[ties]=torch.argsort(z[ties],dim=1,descending=True,stable=True)[:,:200]
    return out.int().cpu().numpy()

@torch.no_grad()
def retrieval(device,k,net,raw):
    torch.cuda.set_device(device)
    net=net.to('cuda')
    name=dict(ltg='ltg0',mlm='wp0',dlm='wp0',nomic='select',multi='single')[k]
    p=T/('multi' if k=='multi' else models()[k])
    pad=3 if k=='ltg' else 0
    budget=3072 if k=='ltg' else 8192
    z=encode(net,raw[name],pad,budget=budget)
    if k=='multi':z=z.reshape(-1,5,768)
    cat=torch.from_numpy(np.load((T/models()['nomic'] if k=='multi' else p)/'best_catalog.npy')).cuda()
    scores=[]
    for v in z.split(48 if k=='multi' else 384):
        u=v@cat.T
        if k=='multi':
            s=(u-u.mean(2,keepdims=True))/u.std(2,keepdims=True).clamp(min=1.e-6)
            u=.5*s.mean(1)+.5*s.topk(2,dim=1).values.mean(1)
        scores.append(tops(u))
    ranks=np.vstack(scores)
    check(ranks)
    log('retrieval',k,len(ranks))
    return ranks,None if k=='multi' else z.cpu().numpy()

def retrieve(raw,world):
    ranks={k:np.load(S/(k+'_rank.npy')) for k in ['word','bm25','char4']}
    vectors={}
    for v in ranks.values():
        assert v.shape==(N,200)
        check(v)
    # Each CUDA device is used by a single worker at a time.
    jobs=['ltg','mlm','dlm','nomic','multi']
    with ThreadPoolExecutor(world) as pool:
        for i in range(0,len(jobs),world):
            futures={k:pool.submit(retrieval,j,k,dual(k),raw) for j,k in enumerate(jobs[i:i+world])}
            for k,job in futures.items():ranks[k],vectors[k]=job.result()
            del futures,job
            gc.collect()
    cand,rr=rrf(ranks,True)
    log('candidates',cand.size)
    return ranks,vectors,cand,rr

def blocks(pieces,docs):
    df=np.zeros(30528,np.int32)
    for d in docs:df[np.unique(d)]+=1
    tok=wordpiece()
    active=np.zeros(len(df),bool)
    for k in np.flatnonzero(df):
        if k>103 and any(c.isalnum() for c in tok.id_to_token(int(k))):active[k]=True
    w=np.zeros(30528,np.float32)
    w[active]=5.*np.rint(20.*np.maximum(0.,np.log(50001./(1.+df[active]))-1.5))
    return long_windows.Blocks(pieces,docs,w),key_windows.Blocks(pieces,docs,w)

def make(raw,obj,qi,di,which):
    full,lens=obj.make(qi,di,3 if which==0 else 2)
    if which==1:return full,lens
    # Keep original selected reviews if their individual budgets changed.
    choose=raw['select'][qi]
    altered=((choose==102)!=(raw['clean'][qi]==102)).any(1)
    desired=(choose!=0).sum(1)
    for j in np.flatnonzero(lens[:,0]!=desired):
        u,v=lens[j]
        n=desired[j]
        assert altered[j]
        doc=full[j,u:u+v].copy()
        full[j,n:]=0
        full[j,n:n+v]=doc
        lens[j,0]=n
    ix,pos=np.where(altered[:,None]&(np.arange(384)[None,:]<desired[:,None]))
    full[ix,pos]=choose[ix,pos]
    return full[:,:640],lens

def score_model(device,model,raw,objects,qi,di,which):
    torch.cuda.set_device(device)
    out=np.empty(len(qi),np.float32)
    start=time.monotonic()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for pos in range(0,len(qi),8192):
            guard()
            assert not (HOME/'CANCEL').exists()
            sl=slice(pos,pos+8192)
            x,l=make(raw,objects[which],qi[sl],di[sl],which)
            lengths=l.sum(1)
            assert np.array_equal((x!=0).sum(1),lengths)
            t=torch.as_tensor(x,device='cuda')
            q=torch.as_tensor(l[:,:1],device='cuda')
            z=torch.empty(len(x),device='cuda')
            for b,width in batches(lengths,12288):
                h=torch.as_tensor(b,device='cuda')
                a=t[h,:width].contiguous().long()
                mask=a.ne(0)
                z[h]=model(a,mask) if which==0 else model(a,mask,q[h].long())
            out[sl]=z.cpu().numpy()
            if not device and pos%49152==0:log('cross',which,pos,len(qi),round(time.monotonic()-start,2))
    assert np.isfinite(out).all()
    return out

