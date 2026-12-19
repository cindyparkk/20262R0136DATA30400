"""Condition review evidence before pooling it in the three-encoder ranker."""
from safe import *
from bank_channels import Extra
from review_graph import ReviewGraph,context,torch,nn,norm,digest
from review_attributes import fields,variant
from review_match import parts
import bank_flow
from unittest.mock import patch

MODES=('base','shuffled','pooled','direct','weight','item','uniform','centered')
PAPERS=['https://proceedings.mlr.press/v80/ilse18a.html','https://arxiv.org/abs/1709.07871']

def ordered(labels):
    guard()
    a,b,rec=fields('direct')
    t=meta('train')
    assert len(labels)==15230
    rows=[]
    for tag in '0123':
        fit,h,ids=parts(tag)
        flag=ids==t['target'][h,None]
        keep=flag.any(1)
        offset=sum(map(len,rows))
        assert not np.intersect1d(fit,h).size
        assert np.array_equal(labels[offset:offset+keep.sum()],flag[keep].argmax(1))
        rows.append(h[keep])
    ix=np.concatenate(rows)
    assert len(np.unique(ix))==len(ix)==15230
    assert rec['normalization']==get(EXP/'attributes_zero.json')['profile']['normalization']
    return a[ix],b,dict(profile=rec,order=digest(ix),arranged=digest(a[ix]))

def side(a,mode):
    assert a.shape[1:]==(5,12) and mode in MODES
    if mode=='shuffled':return variant(a,'shuffle')
    if mode=='pooled':return variant(a,'pooled')
    if mode=='centered':return a-a.mean(1,keepdims=True)
    return a

class Conditional(Extra):
    def __init__(self,mode):
        assert mode in MODES[1:]
        super().__init__(33)
        self.condition=mode
        self.affine=nn.Sequential(nn.Linear(12,24),nn.GELU(),nn.Linear(24,65,bias=False))
        nn.init.zeros_(self.affine[-1].weight)

    def pool_reviews(self,raw,graph):
        scores,aux,metadata=raw
        # Compare ratings and purchase events only to the matching review.
        h=self.cell(context(scores,graph)).float()
        scale,shift,trust=self.affine(metadata).float()[:,None].split((32,32,1),-1)
        if self.condition!='weight':
            h=h*(1.+.75*scale.tanh())+.5*shift.tanh()
        if self.condition=='uniform':
            first=h.mean(2)
            second=h.square().mean(2)
        else:
            value=h if self.condition=='item' else h.mean(1,keepdim=True)
            w=(self.weight(value).float()+trust).softmax(2)
            first=(w*h).sum(2)
            second=(w*h.square()).sum(2)
        with torch.autocast(aux.device.type,enabled=False):
            e=aux.float()
            r=e-graph.float().bmm(e)
            residual=torch.cat([e,r.clamp(-6.,6.)],-1)
        return self.add(torch.cat([first,second],2))+self.extra(residual)

    def forward(self,x,t,mask,g,s,f,a):
        return ReviewGraph.forward(self,x,t,mask,g,(s,f,a))

def model(mode):
    return Extra(33) if mode=='base' else Conditional(mode)

def fit(mode,data,target,emit):
    if mode=='base':return bank_flow.fit(mode,33,data,target,emit)
    # Keep the exact optimizer, minibatch order and mixed precision schedule.
    def build(width):
        assert width==33
        return model(mode)
    with patch.object(bank_flow.channel,'Extra',build):
        net,hist=bank_flow.fit(mode,33,data,target,emit)
    assert bank_flow.channel.Extra is Extra
    return net,hist

@torch.no_grad()
def replay(net,values,order):
    if len(values)==6:return bank_flow.channel.replay(net,values,order)
    net.eval()
    z=torch.cat([net(x.float(),t.float(),f,g.float(),r.float(),v.float(),a.float())
                 for x,t,f,g,r,v,a in zip(*(d.split(32) for d in values))])
    assert torch.isfinite(z).all()
    x,t,f,g,r,v,a=[d[:32] for d in values]
    p=torch.arange(199,-1,-1,device=x.device)
    check=net(x[:,p].float(),t.float(),f[:,:,p],g[:,p][:,:,p].float(),r[:,p].flip(2).float(),v[:,p].float(),a.flip(1).float())
    assert torch.allclose(check,z[:32,p],atol=1.e-4,rtol=1.e-4)
    return norm(np.take_along_axis(z.cpu().numpy(),order,1))

def test():
    guard()
    torch.set_num_threads(2)
    torch.manual_seed(8596)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31);t[:,:,15]=1.
    f=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    g=torch.randn(3,200,200).softmax(2)
    r=torch.randn(3,200,5,3)
    v=torch.randn(3,200,66)
    a=torch.randn(3,5,12).numpy()
    order=np.tile(np.arange(200),(3,1))
    common=(x,t,f,g,r,v)
    for mode in MODES:
        torch.manual_seed(71176)
        net=model(mode).eval()
        batch=common if mode=='base' else (*common,torch.from_numpy(side(a,mode)))
        start=net(*batch).detach()
        if mode=='base':
            ref=start
            continue
        assert torch.equal(start,ref)
        with torch.no_grad():
            for layer in (net.add,net.weight,net.affine[-1]):layer.weight.normal_(0,.05)
        u=replay(net,batch,order)
        assert np.isfinite(u).all()
        net(*batch).square().mean().backward()
        grad=net.affine[-1].weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum()>0
        assert sum(p.numel() for p in net.parameters())==176032+1872
        if mode=='direct':assert not torch.equal(net(*batch),net(*common,batch[-1].flip(1)))
    print('condition_net PASS identity, gradients and joint permutation',flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['test']
    test()
