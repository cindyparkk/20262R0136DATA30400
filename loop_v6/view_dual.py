"""Cross-fit one shared retriever for complete review sets and individual reviews.
No label-trained tokenizer statistics, previous finetunes or negative lists.
"""
from safe import *
from train import torch, dist, ddnf, DDP, F, encoder, embed, encode_rows
from small_ce import Adapter, split_data
from torch import nn
from torch.utils.checkpoint import checkpoint
from mlm_fields import inputs

def separate(q):
    assert np.all((q==102).sum(1)==5)
    views=np.zeros((len(q),5,128),np.int32)
    views[:,:,0]=101
    for i,row in enumerate(q):
        f=1
        for j,end in enumerate(np.flatnonzero(row==102)):
            take=min(126,end-f)
            views[i,j,1:1+take]=row[f:f+take]
            views[i,j,1+take]=102
            f=end+1
    assert np.all((views==102).sum(2)==1)
    return views

def parts(tag):
    train=meta('train')
    a,b,c,ids=split_data(tag)
    lookup=np.full(20000,-1,np.int32)
    lookup[train['idx']]=np.arange(16000)
    lookup[meta('valid')['idx']]=np.arange(16000,18000)
    fit=lookup[a]
    hold=lookup[c]
    assert (fit>=0).all() and (fit<16000).all() and (hold>=0).all()
    assert np.array_equal(train['target'][fit],b)
    assert len(np.unique(b))==len(fit) and not np.intersect1d(fit,hold).size
    return fit,hold,ids

def construct():
    net=encoder('nomic').requires_grad_(False)
    for block in net.encoder.layers[:-1]:
        for m,keys in ((block.attn,['Wqkv','out_proj']),(block.mlp,['fc11','fc12','fc2'])):
            for k in keys:setattr(m,k,Adapter(getattr(m,k),r=16))
        for m in block.modules():
            if isinstance(m,nn.LayerNorm):m.requires_grad_(True)
    net.encoder.layers[-1].requires_grad_(True)
    return net

class Shared(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.m=m
    def tower(self,x):
        return embed(self.m,x,x.ne(0))
    def forward(self,q,d,pairs):
        whole=checkpoint(self.tower,q,use_reentrant=False)
        single=checkpoint(self.tower,pairs.flatten(0,1),use_reentrant=False)
        a,b=single.reshape(len(q),2,-1).unbind(1)
        return torch.stack([whole,self.tower(d),a,b])

def batches(labels,epoch):
    rng=np.random.default_rng(7231+epoch)
    groups=[rng.permutation(np.flatnonzero(labels==k)).reshape(-1,4) for k in range(500)]
    order=rng.permutation(np.vstack(groups)).ravel()
    assert np.array_equal(np.sort(order),np.arange(len(labels)))
    order=np.r_[order,order[:(-len(order))%48]].reshape(-1,48)
    assert (np.diff(np.sort(order,axis=1),axis=1)>0).all()
    return order

def objective(v):
    q,d,u,w=v.unbind(0)
    target=torch.arange(len(q),device=q.device)
    def sym(a,b):
        logits=a@b.T/.05
        return .5*(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))
    main=sym(q,d)
    peer=sym(u,w)
    single=.5*(sym(u,d)+sym(w,d))
    return main+.2*peer+.2*single,torch.stack([main.detach(),peer.detach(),single.detach()])

def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def task():
    guard()
    tag,key=sys.argv[1:]
    assert key=='view_'+tag
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==8
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(4875)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*args):
        if not rank:print(key,round(time.monotonic()-start,1),*args,flush=True)
    t=meta('train')
    fit,hold,ids=parts(tag)
    d,q=inputs()
    views=separate(q)
    model=construct().cuda()
    params=[a for a in model.parameters() if a.requires_grad]
    fast=[p for k,p in model.named_parameters() if p.requires_grad and ('left.weight' in k or 'right.weight' in k)]
    fastids={id(p) for p in fast}
    slow=[p for p in params if id(p) not in fastids]
    ddp=DDP(Shared(model),device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(7121+rank)
    opt=torch.optim.AdamW([dict(params=slow,lr=2.5e-5),dict(params=fast,lr=1.65e-4)],weight_decay=.01,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2000)
    def gpu(a):return torch.as_tensor(a,device='cuda',dtype=torch.long)
    dx,qx,sx=map(gpu,(d,q,views))
    count=sum(p.numel() for p in params)
    emit('ready',len(fit),len(hold),count,len(fast))
    history=[]
    for ep in range(1,4):
        guard()
        ddp.train()
        blocks=batches(t['category'][fit],ep)
        seq=np.argsort(np.random.default_rng(3317+ep).random((len(fit),5)),axis=1)[:,:2]
        assert np.all(seq[:,0]!=seq[:,1])
        sums=torch.zeros(3,device='cuda')
        skip=0
        for j,ix in enumerate(blocks):
            if j%32==0:guard()
            progress=((ep-1)*len(blocks)+j+1)/(3*len(blocks))
            rate=min(10.*progress,.1+1.-progress)
            for group,base in zip(opt.param_groups,[2.5e-5,1.65e-4]):group['lr']=base*rate
            ii=ix.reshape(world,-1)[rank]
            loc=fit[ii]
            opt.zero_grad(set_to_none=True)
            local=ddp(qx[loc],dx[t['target'][loc]],sx[loc[:,None],seq[ii]])
            v=torch.cat(ddnf.all_gather(local),dim=1)
            loss,stat=objective(v)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params,1.)
            scale=scaler.get_scale()
            scaler.step(opt);scaler.update()
            skip+=int(scale>scaler.get_scale())
            sums+=stat
            if j in (0,9,99,199,len(blocks)-1):
                assert skip<5 and torch.isfinite(sums).all()
                emit('train',ep,j+1,(sums/(j+1)).tolist(),skip,torch.cuda.max_memory_allocated()//2**20)
        history.append(dict(epoch=ep,loss=(sums/len(blocks)).tolist(),skips=skip,order=digest(blocks),pairs=digest(seq)))
    guard()
    opt.zero_grad(set_to_none=True)
    emit('encode',len(hold))
    def encode(x,lens,rows):return encode_rows(model,x,lens,rows,rank,world,6144)
    cat=encode(dx,(d!=0).sum(1),np.arange(len(dx)))
    whole=encode(qx[hold],(q[hold]!=0).sum(1),np.arange(len(hold)))
    small=encode(sx[hold].flatten(0,1),(views[hold]!=0).sum(2).ravel(),np.arange(len(hold)*5))
    if not rank:
        assert torch.isfinite(cat).all() and torch.isfinite(small).all()
        z=torch.cat([whole[:,None],small.reshape(len(hold),5,768)],dim=1)
        vals=[];top=[]
        for k in range(0,len(ids),48):
            vec=z[k:k+48]
            scores=vec@cat.T
            ind=gpu(ids[k:k+48])
            vals.append(scores.gather(2,ind[:,None].expand(-1,6,-1)).transpose(1,2).half().cpu().numpy())
            centered=(scores-scores.mean(2,keepdim=True))/(scores.std(2,keepdim=True)+1.e-5)
            two=torch.stack([scores[:,0],centered[:,1:].mean(1),.5*(centered[:,1:].mean(1)+centered[:,0])],1)
            top.append(torch.argsort(two,dim=2,descending=True,stable=True)[:,:,:200].int().cpu().numpy())
        s=np.concatenate(vals,0)
        assert np.isfinite(s).all() and s.shape==(*ids.shape,6)
        path=D/(key+'.npy')
        persist(path,s)
        pred=np.concatenate(top,0)
        truth=meta('valid')['target'] if tag=='valid' else t['target'][hold]
        assert not np.intersect1d(t['target'][fit],truth).size
        metrics=[]
        for x in pred.transpose(1,0,2):
            check(x)
            metrics.append([int((x[:,:k]==truth[:,None]).any(1).sum()) for k in [1,10,50,200]])
        ck={k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}
        assert all(torch.isfinite(v).all() for v in ck.values())
        stored=None
        if tag=='valid':
            out=R/key/'update.pt'
            with out.open('xb') as f:torch.save(ck,f)
            recovered=torch.load(out,map_location='cpu',weights_only=True)
            assert all(torch.equal(recovered[k],v) for k,v in ck.items())
            stored=sha(out)
        save(EXP/(key+'.json'),dict(tag=tag,history=history,n=len(hold),fit=len(fit),parameters=count,stored=stored,
               metrics=metrics,held=digest(hold),trained=digest(fit),candidates=digest(ids),source=sha(Path(__file__)),
               scripts=[sha(ROOT/f) for f in ('small_ce.py','mlm_fields.py')],scores=sha(path)))
        emit('DONE',metrics)
    dist.barrier();dist.destroy_process_group()

def test():
    guard()
    torch.set_num_threads(2)
    docs,q=inputs()
    _=separate(q)
    groups=meta('train')['category']
    coverage=np.zeros(16000,np.int32)
    for tag in ('0','1','2','3','valid'):
        fit,hold,_=parts(tag)
        if tag!='valid':coverage[hold]+=1
        for e in [1,2,3]:batches(groups[fit],e)
    assert np.all(coverage==1)
    v=torch.randn((4,48,50),requires_grad=True)
    loss,_=objective(F.normalize(v,dim=2));loss.backward()
    assert torch.isfinite(v.grad).all()
    m=construct()
    print('view grouping, split coverage, gradients OK',sum(p.numel() for p in m.parameters() if p.requires_grad))
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:task()
