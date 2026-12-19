"""Joint term weighting and dense retrieval on the approved Nomic encoder.
Only training pairs are used. Full-vocabulary vectors exist only inside the training process.
"""
from safe import *
from small_ce import torch, dist, nn, fn, DDP, network
from view_dual import parts, batches, digest, ddnf
from mlm_fields import inputs
from torch.utils.checkpoint import checkpoint

VOCAB=30528

def priors(d):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(BASE/'model/tokenizer.json'))
    assert tok.get_vocab_size()==30522
    keep=np.zeros(VOCAB,dtype=np.bool_)
    for i in range(104,30522):
        s=tok.id_to_token(i)
        keep[i]=bool(s and not s.startswith('[') and any(c.isalnum() for c in s))
    counts=np.zeros(VOCAB,np.int32)
    for row in d:counts[np.unique(row)]+=1
    v=np.log((len(d)+1.)/(1.+counts)).clip(.1,9.)**.65
    v[~keep|(counts==0)]=0.
    return torch.tensor(v,dtype=torch.float32)

def lexical(x,importance,scale):
    w=fn.softplus(importance.float())*scale[x]
    blank=w.new_zeros((len(x),len(scale)))
    peak=blank.scatter_reduce(1,x,w,reduce='amax',include_self=True)
    mass=blank.scatter_add(1,x,w)
    val=.75*peak+.25*mass
    return fn.normalize(val,dim=1,eps=1.e-5)

class Hybrid(nn.Module):
    def __init__(self,scale):
        super().__init__()
        net,_=network()
        self.encoder=net.model
        self.register_buffer('scale',scale)
        self.salience=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,96),nn.GELU(),nn.Linear(96,2))
    def tower(self,x,side):
        mask=x!=0
        with torch.autocast('cuda',dtype=torch.float16):
            h=self.encoder(input_ids=x,attention_mask=mask).last_hidden_state
            raw=self.salience(h)[:,:,side]
        vec=fn.normalize((h.float()*mask[:,:,None]).sum(1),dim=1)
        return vec,lexical(x,raw,self.scale)
    def forward(self,q,d):
        u,a=checkpoint(self.tower,q,0,use_reentrant=False)
        v,b=checkpoint(self.tower,d,1,use_reentrant=False)
        return torch.cat([torch.stack([u,v]),torch.stack([a,b])],dim=-1)

def objective(t):
    q,d=t.unbind(0)
    label=torch.arange(len(q),device=q.device)
    dense=q[:,:768]@d[:,:768].T/.05
    sparse=q[:,768:]@d[:,768:].T/.05
    def loss(z):
        return .5*(fn.cross_entropy(z,label)+fn.cross_entropy(z.T,label))
    v=torch.stack([loss(dense+sparse),loss(dense),loss(sparse)])
    return (v*v.new_tensor([1.,.35,.25])).sum(),v.detach()

def train(m,q,d,fit,rank,world,emit):
    t=meta('train')
    ddp=DDP(m,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(9621+rank)
    low=[p for p in m.encoder.parameters() if p.requires_grad]
    high=list(m.salience.parameters())
    opt=torch.optim.AdamW([dict(params=low,weight_decay=.01),dict(params=high,weight_decay=.0)],lr=2.e-4,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    history=[]
    for e in range(1,4):
        guard()
        blocks=batches(t['category'][fit],e)
        ddp.train()
        c=torch.zeros(3,device='cuda')
        skip=0
        for j,b in enumerate(blocks):
            if j%25==0:guard()
            progress=((e-1)*len(blocks)+j+1)/(3.*len(blocks))
            fac=min(progress/.1,1.1-progress)
            for g,peak in zip(opt.param_groups,[2.e-4,4.e-4]):g['lr']=fac*peak
            ix=fit[b.reshape(world,-1)[rank]]
            opt.zero_grad(set_to_none=True)
            r=ddp(q[ix],d[t['target'][ix]])
            both=torch.cat(ddnf.all_gather(r),dim=1)
            loss,stats=objective(both)
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            prev=scale.get_scale()
            scale.step(opt);scale.update()
            skip+=int(scale.get_scale()<prev)
            c+=stats
            if j in [0,9,99,199,len(blocks)-1]:
                assert skip<5 and torch.isfinite(c).all()
                emit('train',e,j+1,(c/(j+1)).tolist(),skip,torch.cuda.max_memory_allocated()//2**20)
        history.append(dict(epoch=e,skips=skip,loss=(c/len(blocks)).tolist(),order=digest(blocks)))
    opt.zero_grad(set_to_none=True)
    return history

@torch.no_grad()
def represent(m,a,side,rank,world):
    m.eval()
    lengths=(a!=0).sum(1).cpu().numpy()
    assert len(a)%world==0
    order=np.argsort(-lengths,kind='stable')
    ix=order[rank::world]
    assert lengths.min()>=2
    vec=torch.empty((len(ix),768),device='cuda')
    weights=torch.zeros((len(ix),a.shape[1]),device='cuda')
    j=0
    while j<len(ix):
        if j==0 or j%25==0:guard()
        width=(int(lengths[ix[j]])+7)//8*8
        sel=ix[j:j+min(128,5800//width)]
        x=a[sel,:width]
        v,z=m.tower(x,side)
        vec[j:j+len(sel)]=v
        # Only the entries for tokens actually present need to be collected.
        weights[j:j+len(sel),:width]=z.gather(1,x)
        j+=len(sel)
    assert torch.isfinite(weights).all() and torch.isfinite(vec).all()
    def gather(x):
        out=[torch.empty_like(x) for _ in range(world)]
        dist.all_gather(out,x)
        if rank==0:
            return torch.stack(out,dim=1).flatten(0,1)[np.argsort(order)].cpu().numpy()
    return gather(vec),gather(weights)

def unpack(x,w):
    import scipy.sparse as sp
    # Duplicates have identical values. Keep just one occurrence.
    assert x.shape==w.shape
    batch=[]
    for j in range(0,len(x),1024):
        u=x[j:j+1024]
        order=np.argsort(u,axis=1)
        indices=np.take_along_axis(u,order,1)
        values=np.take_along_axis(w[j:j+1024],order,1)
        skip=indices[:,1:]==indices[:,:-1]
        assert np.all(values[:,1:][skip]==values[:,:-1][skip])
        values[:,1:][skip]=0
        r,c=np.nonzero(values)
        batch.append(sp.csr_matrix((values[r,c],(r,indices[r,c])),shape=(len(u),VOCAB)))
    mat=sp.vstack(batch,format='csr')
    norm=mat.multiply(mat).sum(axis=1).A1
    assert np.all((norm==0.)|(np.abs(norm-1.)<.00005))
    return mat

def score(query,docs,qe,de,ids,y):
    guard()
    q,w=qe
    d,a=de
    left=unpack(query,w)
    right=unpack(docs,a).T.tocsr()
    assert len(q)==len(ids)==len(y)
    metrics=np.zeros((3,4),np.int64)
    out=[]
    extra=np.zeros(3,np.int64)
    for j in range(0,len(q),64):
        guard()
        ds=q[j:j+64]@d.T
        lex=(left[j:j+64]@right).toarray()
        keep=ids[j:j+64]
        rec=np.stack([np.take_along_axis(s,keep,1) for s in (ds,lex)],axis=2)
        out.append(rec.astype(np.float16))
        target=y[j:j+64,None]
        misses=~(keep==target).any(1)
        for n,z in enumerate([ds,lex,ds+lex]):
            # Use stable ranking for the whole catalog, independent of the score panel.
            result=np.argsort(-z,axis=1,kind='stable')[:,:200]
            check(result)
            found=result==target
            metrics[n]+=[found[:,:k].any(1).sum() for k in [1,10,50,200]]
            extra[n]+=int((found.any(1)&misses).sum())
    s=np.concatenate(out)
    assert s.shape==(*ids.shape,2) and np.isfinite(s).all() and np.abs(s).max()<1.001
    return s,metrics.tolist(),extra.tolist()

def main():
    guard()
    tag,key=sys.argv[1:]
    replay=(key=='verify_hybrid_valid')
    assert key=='hybrid_'+tag or (replay and tag=='valid')
    out=EXP/(key+'.json')
    cache=D/(key+'.npy')
    assert not out.exists() and not cache.exists()
    torch.set_num_threads(2)
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world in (4,8)
    torch.cuda.set_device(rank);torch.manual_seed(910)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*msg):
        if rank==0:print(key,round(time.monotonic()-start,1),*msg,flush=True)
    fit,held,ids=parts(tag)
    te=meta('valid')['target'] if tag=='valid' else meta('train')['target'][held]
    assert not np.intersect1d(meta('train')['target'][fit],te).size
    docs,qs=inputs()
    model=Hybrid(priors(docs)).cuda()
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    dp,qp=[torch.as_tensor(a,dtype=torch.long,device='cuda') for a in (docs,qs)]
    emit('ready',len(fit),len(held),count)
    path=R/'hybrid_valid/weights.pt'
    if replay:
        ref=get(EXP/'hybrid_valid.json')
        assert ref['weights']==sha(path) and ref['script']==sha(Path(__file__))
        stored=torch.load(path,map_location='cpu',weights_only=True)
        assert set(stored)==set(params)
        with torch.no_grad():
            for n,p in params.items():p.copy_(stored[n])
    else:
        history=train(model,qp,dp,fit,rank,world,emit)
        if rank==0 and tag=='valid':
            stored={n:p.detach().cpu() for n,p in params.items()}
            assert all(torch.isfinite(v).all() for v in stored.values())
            with path.open('xb') as f:torch.save(stored,f)
            assert all(torch.equal(stored[n],v) for n,v in torch.load(path,map_location='cpu',weights_only=True).items())
    guard()
    emit('encode',len(held))
    de=represent(model,dp,1,rank,world)
    qe=represent(model,qp[held],0,rank,world)
    if rank==0:
        result,metrics,extra=score(qs[held],docs,qe,de,ids,te)
        info=dict(n=len(held),tag=tag,world=world,fit=digest(fit),held=digest(held),candidates=digest(ids),
            script=sha(Path(__file__)),scripts=[sha(ROOT/n) for n in ('small_ce.py','view_dual.py','mlm_fields.py')],
            parameters=count,metrics=metrics,extra=extra,weights=sha(path) if tag=='valid' else None)
        if replay:
            assert all(ref[k]==v for k,v in info.items())
            assert ref['cache']==sha(D/'hybrid_valid.npy')
            assert np.array_equal(result,np.load(D/'hybrid_valid.npy'))
            info['equal']=True
        else:
            persist(cache,result)
            info.update(history=history,cache=sha(cache))
        save(out,info)
        emit('DONE',metrics,extra)
    dist.barrier();dist.destroy_process_group()

def test():
    guard()
    torch.manual_seed(119)
    torch.set_num_threads(2)
    docs,_=inputs()
    model=Hybrid(priors(docs))
    print('hybrid parameters',sum(p.numel() for p in model.parameters() if p.requires_grad))
    x=torch.randint(120,160,(16,50))
    x[:,0]=101
    x[1]=0
    s=torch.randn(x.shape,requires_grad=True)
    scale=torch.ones(VOCAB)
    scale[:104]=0
    z=lexical(x,s,scale)
    t=torch.randn((16,768),requires_grad=True)
    loss,v=objective(torch.cat([fn.normalize(t,dim=1),z],dim=1).reshape(2,8,-1))
    loss.backward()
    assert torch.isfinite(s.grad).all() and s.grad[0].abs().sum()>0 and torch.isfinite(t.grad).all()
    assert z[1].abs().sum()==0
    a=unpack(x.numpy(),z.detach().gather(1,x).numpy())
    assert np.array_equal(a.toarray(),z.detach().numpy())
    assert np.allclose((a@a.T).toarray(),(z@z.T).detach().numpy(),atol=1.e-6)
    assert torch.allclose(z,lexical(x.flip(1),s.flip(1),scale),atol=1.e-6)
    print('hybrid max/sum weighting, duplicates, empty input, sparse replay, gradient PASS')

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:main()
