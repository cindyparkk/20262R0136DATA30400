"""Inject a review's feedback embedding only within its own segment."""
from safe import *
from controlled_fit import torch,nn,network_state,strict,state,checksum,digest
from wide_groups import training_only
from wide_fit import objective
from parallel_reviews import example
import gc
KEY='review_attributes'
PAPER='https://aclanthology.org/Q19-1013/'
MODES=('zero','shuffle','pooled','direct','boundary')

def encode(rows):
    guard()
    raw=get(BASE/'data/train_gold.json')
    x=np.empty((len(rows),5,12),np.float32)
    for j,i in enumerate(rows):
        assert len(raw[i]['reviews'])==5
        for k,r in enumerate(raw[i]['reviews']):
            stars=float(r['rating'])
            year=np.datetime64(int(r['timestamp']),'ms').astype('datetime64[Y]').astype(int)+1970
            exposure=np.log1p(float(r['helpful_vote']))
            length=np.log1p(len(r['text'].split()))
            x[j,k]=[*(float(stars==v) for v in range(1,6)),float(r['verified_purchase']),
                    float(exposure>0),min(6.,exposure),year-2019,float(year>=2020),length,exposure-.5*length]
    assert np.isfinite(x).all() and np.all(x[:,:,:5].sum(2)==1)
    return x

def variant(x,mode):
    assert mode in MODES and x.shape[1:]==(5,12)
    if mode=='zero':return np.zeros_like(x)
    if mode=='shuffle':
        # A random five-cycle inside each query. No review can keep its original metadata.
        order=np.argsort(np.random.default_rng(904521+len(x)).random(x.shape[:2]),axis=1)
        src=np.take_along_axis(np.roll(order,1,axis=1),np.argsort(order,axis=1),axis=1)
        assert (src!=np.arange(5)).all()
        return np.take_along_axis(x,src[:,:,None],1)
    if mode=='pooled':return np.repeat(x.mean(1,keepdims=True),5,1)
    return x

def fields(mode):
    guard()
    i,j=meta('train')['idx'],meta('valid')['idx']
    assert (len(i),len(j))==(16000,2000) and not np.intersect1d(i,j).size
    x,y=encode(i),encode(j)
    mu=x.astype('f8').mean((0,1))
    sd=x.astype('f8').std((0,1)).clip(.20)
    def prep(v):
        a=((v-mu)/sd).clip(-3,3).astype('f4')
        return variant(a,mode)
    u,v=prep(x),prep(y)
    return u,v,dict(normalization=digest(np.stack([mu,sd])),fit=digest(i),held=digest(j),
                    train=digest(u),valid=digest(v),width=u.shape[2])

def layout(x,side,mode):
    assert side.shape[0]==x.shape[0] and side.shape[1]==5
    sep=x.eq(102)
    index=sep.long().cumsum(1)-sep.long()
    active=sep if mode=='boundary' else x.gt(0)&x.ne(101)
    choose=(index[:,:,None]==torch.arange(5,device=x.device))&active[:,:,None]
    return torch.bmm(choose.to(side.dtype),side)

class Signals(nn.Module):
    def __init__(self,base,mode):
        super().__init__()
        assert mode in MODES and not base.model.encoder.gradient_checkpointing
        self.base=base
        self.mode=mode
        self.pending=None
        self.project=nn.Linear(12,768,bias=False)
        nn.init.zeros_(self.project.weight)
        base.model.embeddings.word_embeddings.register_forward_hook(self.add)
    def add(self,module,args,out):
        x=args[0]
        with torch.autocast(x.device.type,enabled=False):
            delta=layout(x,self.project(self.pending.float()),self.mode)
            return out+delta.to(out.dtype)
    def forward(self,x,mask,meta):
        assert self.pending is None and meta.shape==(len(x),5,12)
        self.pending=meta
        try:return self.base(x,mask)
        finally:self.pending=None

def test(gpu=False):
    guard()
    training_only()
    torch.set_num_threads(2)
    strict()
    device='cuda' if gpu else 'cpu'
    if gpu:torch.cuda.set_device(0)
    x=example(device)
    rng=np.random.default_rng(3412)
    values=rng.normal(size=(8,5,12)).astype('f4')
    shuffled=variant(values,'shuffle')
    assert np.array_equal(np.sort(shuffled,1),np.sort(values,1)) and np.all(shuffled!=values)
    pooled=variant(values,'pooled')
    assert np.allclose(pooled,values.mean(1,keepdims=True))
    side=torch.as_tensor(values,device=device)
    change=layout(x,side,'direct')
    markers=layout(x,side,'boundary')
    assert not change[:,0].any() and not change[:,378:].any()
    assert torch.equal(change[x==102],markers[x==102]) and not markers[x!=102].any()
    assert torch.equal(change[:,377],side[:,4]) and torch.equal(change[:,106],side[:,3])
    assert torch.equal(markers[x==102].reshape(8,6,-1)[:,:5],side)
    raw=network_state().to(device).eval()
    with torch.no_grad():ref=raw(x,x.ne(0))
    net=Signals(raw,'direct').to(device)
    net.eval()
    assert checksum(state(net.base))==get(EXP/'nested_adapter_valid.json')['start']
    with torch.no_grad():
        assert torch.equal(ref,net(x,x.ne(0),side))
        net.project.weight.normal_(mean=0,std=.002)
        assert torch.equal(ref,net(x,x.ne(0),torch.zeros_like(side)))
        assert not torch.equal(ref,net(x,x.ne(0),side))
        net.project.weight.zero_()
    for mode in ('zero','direct','boundary'):
        net.mode=mode
        net.train();net.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16,enabled=gpu):
            z=net(x,x.ne(0),side if mode!='zero' else torch.zeros_like(side))
        obj,_=objective(z,4)
        obj.backward()
        assert torch.isfinite(obj) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        assert (net.project.weight.grad.abs().sum()>0).item()==(mode!='zero')
    assert net.pending is None
    print(KEY,'PASS',device,'five segments, product isolation, zero parity, forward, gradients',flush=True)
    if not gpu:
        u,v,r=fields('direct')
        assert u.shape==(16000,5,12) and v.shape==(2000,5,12) and r['width']==12
        assert np.isfinite(u).all() and np.isfinite(v).all()
        print(KEY,'PASS train-only statistics and mapping',flush=True)

if __name__=='__main__':
    assert sys.argv[1:] in (['test'],['gpu','attributes_gpu'])
    test(sys.argv[1]=='gpu')
