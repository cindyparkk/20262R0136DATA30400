"""Factorial comparison of per-review lexical input and gated average updates."""
from safe import *
from incidence import Hierarchy,torch,nn,bank_flow,patch,replay,context,digest,PAPERS as TERMS
from axial_rank import Axis,PAPERS as GRID
from wide_groups import training_only
import incidence,axial_rank
PAPERS=TERMS+GRID
PLAN={'local':('own','own'),'rows':('smoothq','own'),'cols':('own','smoothd'),
      'both':('smoothq','smoothd'),'before':('smoothq','smoothd'),'reverse':('smoothd','smoothq')}
MODES=('base','axis',*PLAN)

class Combined(Hierarchy):
    def __init__(self,mode):
        super().__init__('pooled')
        self.place='before' if mode=='before' else 'after'
        self.layers=nn.ModuleList([Axis(),Axis()])
        self.rules=PLAN[mode]

    def pass_axes(self,h):
        for layer,rule in zip(self.layers,self.rules):
            h=layer(h,rule)
        return h

    def review(self,s,graph,aux,a,local):
        h=self.cell(context(s,graph)).float()
        if self.kind!='observed':
            with torch.autocast(h.device.type,enabled=False):
                z=(local-local.mean(1,keepdim=True))/(local.std(1,unbiased=False,keepdim=True)+.12)
                extra=torch.cat([local.clamp(-8.,8.)*.25,z.clamp(-6.,6.)],-1)
            h=h+self.local(extra).float().tanh()
        if self.place=='before':h=self.pass_axes(h)
        scale,shift,trust=self.affine(a).float()[:,None].split((32,32,1),-1)
        h=h*(1.+.75*scale.tanh())+.5*shift.tanh()
        if self.place=='after':h=self.pass_axes(h)
        w=(self.weight(h.mean(1,keepdim=True)).float()+trust).softmax(2)
        first=(w*h).sum(2)
        second=(w*h.square()).sum(2)
        with torch.autocast(aux.device.type,enabled=False):
            e=aux.float()
            residual=torch.cat([e,(e-graph.float().bmm(e)).clamp(-6.,6.)],-1)
        return self.add(torch.cat([first,second],2))+self.extra(residual)
    

def model(mode):
    if mode=='base':return incidence.model('pooled')
    if mode=='axis':return axial_rank.model('pooled')
    return Combined(mode)

def fit(mode,data,target,emit):
    assert mode in PLAN
    with patch.object(bank_flow.channel,'Extra',lambda width:model(mode)):
        return bank_flow.fit(mode,33,data,target,emit)

def test():
    guard()
    training_only()
    torch.manual_seed(433)
    torch.set_num_threads(2)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31);t[:,:,15]=1.
    f=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    g=torch.randn(3,200,200).softmax(2)
    r=torch.randn(3,200,5,3)
    v=torch.randn(3,200,66)
    a=torch.randn(3,5,12)
    links=torch.randint(0,2,(3,96,5),dtype=torch.uint8)
    links[:,:,0]=1
    order=np.tile(np.arange(200),(3,1))
    batch=(x,t,f,g,r,v,a,links)
    for mode in MODES:
        torch.manual_seed(71176)
        net=model(mode).eval()
        if mode=='axis':
            assert np.isfinite(replay(net,batch[:-1],order)).all()
            continue
        with torch.no_grad():
            torch.manual_seed(553)
            for layer in (net.add,net.weight,net.affine[-1],net.local):layer.weight.normal_(0,.04)
            z=net(*batch)
            if mode=='base':
                ref=z
                continue
            assert torch.equal(z,ref)
            assert sum(p.numel() for p in net.parameters())==182640
            for layer in net.layers:layer.out.weight.normal_(0,.08)
        assert not torch.equal(z,net(*batch))
        assert np.isfinite(replay(net,batch,order)).all()
        net(*batch).square().mean().backward()
        assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in net.layers.parameters())
        assert net.local.weight.grad.abs().sum()>0
        with torch.no_grad():
            net.local.weight.zero_()
            assert not torch.equal(z,net(*batch))
            for layer in net.layers:layer.out.weight.zero_()
            assert not torch.equal(z,net(*batch))
    print('joint_axes PASS weight continuity, lexical input, two axes, gradients and permutation',flush=True)
