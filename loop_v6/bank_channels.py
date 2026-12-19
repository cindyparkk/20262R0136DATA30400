"""Assemble optional peer and extra CE evidence before filtering missing positives."""
from safe import *
from conditional_bank import build,base,sparse,saved,parts,read,digest,threadpool_limits,sources
from window_shift import block
from review_graph import torch,nn,ReviewGraph,F,norm

KEY='bank_channels'
MODES=('flat','shuffled','text','pool','mixed')

def source():
    return dict(code=sha(Path(__file__)),method=sources(),window=sha(ROOT/'window_shift.py'),
                reports=[sha(EXP/f'conditional_bank_{tag}.json') for tag in '0123'])

def panel(tag,rows,ids,u,v):
    guard()
    raw=base(rows,ids,u,v)
    with threadpool_limits(1,user_api='blas'):
        features,order=build(sparse('q')[rows],ids,raw,tag)
    rec=dict(panel=digest(ids),data=digest(raw),groups=digest(order),
             signals=[digest(m) for m in features])
    if tag!='valid':
        ref=get(EXP/f'conditional_bank_{tag}.json')
        assert ref['source']==sources() and all(ref['proof'][k]==v for k,v in rec.items())
    return features,rec

def training(x,y,emit):
    guard()
    t=meta('train')
    data=np.empty((len(MODES),len(y),200,10),'f4')
    evidence=[]
    start=0
    for tag in '0123':
        guard()
        tr,h,ids=parts(tag)
        assert not np.intersect1d(t['target'][tr],t['target'][h]).size
        labels=ids==t['target'][h,None]
        keep=labels.any(1)
        end=start+int(keep.sum())
        sl=slice(start,end)
        assert np.array_equal(labels[keep].argmax(1),y[sl])
        first=saved(tag)[0]
        second=read('window_fold',tag,tr,h,ids)
        assert np.array_equal(x[sl,:,212],first[keep]) and np.array_equal(x[sl,:,324],second[keep])
        a,r=panel(tag,t['idx'][h],ids,first,second)
        data[:,sl]=a[:,keep]
        evidence.append(r)
        start=end
        del a
        emit('bank',tag,end)
    assert start==len(y)==15230
    return data,evidence

def validation(x):
    guard()
    return panel('valid',meta('valid')['idx'],stage()['cand'],x[:,:,212],x[:,:,324])

def ce(tag,ids,z):
    from complement_audit import restore
    guard()
    _,_,cand,v,rec=restore(tag)
    if tag=='valid':
        assert np.array_equal(ids,stage()['cand']) and np.array_equal(cand,stage()['lam'])
        idx=np.take_along_axis(np.argsort(cand,1),np.argsort(np.argsort(ids,1),1),1)
        assert np.array_equal(np.take_along_axis(cand,idx,1),ids)
        v=np.take_along_axis(v,idx,1)
    else:assert np.array_equal(ids,cand)
    assert v.shape==z.shape==ids.shape
    rnd=np.random.default_rng(714+len(z))
    placebo=rnd.permuted(v,axis=1)
    return np.stack([block(j,z) for j in (placebo,v)]),rec['sha']

class Extra(ReviewGraph):
    def __init__(self,width):
        super().__init__('gated')
        self.width=width
        self.extra=nn.Linear(width*4,64,bias=False)
        nn.init.zeros_(self.extra.weight)

    def pool_reviews(self,raw,graph):
        scores,aux=raw
        u=super().pool_reviews(scores,graph)
        assert aux.shape[-1]==2*self.width
        with torch.autocast(aux.device.type,enabled=False):
            e=aux.float()
            residual=e-graph.float().bmm(e)
            added=torch.cat([e,residual.clamp(-6.,6.)],-1)
        return u+self.extra(added)

    def forward(self,x,t,mask,g,s,f):
        return super().forward(x,t,mask,g,(s,f))

@torch.no_grad()
def replay(net,data,order):
    net.eval()
    z=torch.cat([net(x.float(),t.float(),f,g.float(),r.float(),v.float())
                 for x,t,f,g,r,v in zip(*(a.split(32) for a in data))])
    assert torch.isfinite(z).all()
    x,t,f,g,r,v=[a[:32] for a in data]
    h=torch.arange(199,-1,-1,device=x.device)
    u=net(x[:,h].float(),t.float(),f[:,:,h],g[:,h][:,:,h].float(),r[:,h].flip(2).float(),v[:,h].float())
    assert torch.allclose(u,z[:32,h],atol=1.e-4,rtol=1.e-4)
    return norm(np.take_along_axis(z.cpu().numpy(),order,1))

def test():
    guard()
    source()
    torch.set_num_threads(2)
    torch.manual_seed(4351)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31)
    t[:,:,15]=1
    flags=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    g=torch.randn(3,200,200).softmax(2)
    r=torch.rand(3,200,5,3)
    data=(x,t,flags,g,r)
    torch.manual_seed(71176)
    control=ReviewGraph('gated').eval()
    z=control(*data).detach()
    for width in (10,11,21):
        torch.manual_seed(71176)
        net=Extra(width).eval()
        v=torch.randn(3,200,width*2)
        assert torch.equal(z,net(*data,v))
        with torch.no_grad():net.extra.weight.normal_(std=.02)
        score=net(*data,v)
        assert not torch.allclose(score,z)
        replay(net,(*data,v),np.tile(np.arange(200),(3,1)))
        score.square().mean().backward()
        assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in net.parameters())
        assert net.extra.weight.grad.abs().sum()>0
        assert sum(v.numel() for v in net.parameters())==167584+256*width
    print(KEY,'PASS three widths, initial equality, gradients and permutations',flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['test']
    test()
