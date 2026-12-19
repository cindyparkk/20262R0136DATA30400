"""Learn exchange along the item and review dimensions before pooling."""
from safe import *
from condition_net import (torch,nn,Conditional,context,digest,variant,bank_flow,patch,Extra,replay)
from wide_groups import training_only

PAPERS=['https://arxiv.org/abs/1912.12180','https://arxiv.org/abs/1812.01243']
PLAN={'local':('own','own'),'pooled':('smoothq','smoothd'),
      'review':('review','own'),'product':('own','product'),
      'joint':('review','product'),'reverse':('product','review'),
      'shuffled':('review','product')}
MODES=('base',*PLAN)
WIDTHS=(33,)*len(MODES)

class Axis(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(32)
        self.qkv=nn.Linear(32,48,bias=False)
        self.out=nn.Linear(16,32,bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self,h,rule):
        n,p,r,f=h.shape
        assert (p,r,f)==(200,5,32)
        q,k,v=self.qkv(self.norm(h)).float().chunk(3,-1)
        if rule=='own':
            y=2.*v*torch.sigmoid(q*k)
        elif rule in ('smoothq','smoothd'):
            axis=2 if rule=='smoothq' else 1
            y=2.*v.mean(axis,keepdim=True)*torch.sigmoid(q*k)
        else:
            assert rule in ('review','product')
            # Softmax over the feature index for queries. Softmax over the
            # selected axis for keys. No 200 by 200 matrix is materialized.
            def split(a):
                if rule=='product':a=a.transpose(1,2)
                length=a.size(2)
                return a.reshape(-1,length,2,8).transpose(1,2)
            with torch.autocast(h.device.type,enabled=False):
                u=split(q).softmax(-1)
                a=split(k).softmax(-2)
                y=u@(a.transpose(-2,-1)@split(v))
                y=y.transpose(1,2)
                if rule=='product':y=y.reshape(n,r,p,16).transpose(1,2)
                else:y=y.reshape(n,p,r,16)
        return h+self.out(y).float()

class Grid(Conditional):
    def __init__(self,mode):
        super().__init__('direct')
        self.layers=nn.ModuleList([Axis(),Axis()])
        self.rules=PLAN[mode]

    def pool_reviews(self,raw,graph):
        scores,aux,metadata=raw
        # Compare ratings and purchase events only to the matching review.
        h=self.cell(context(scores,graph)).float()
        scale,shift,trust=self.affine(metadata).float()[:,None].split((32,32,1),-1)
        h=h*(1.+.75*scale.tanh())+.5*shift.tanh()
        for layer,rule in zip(self.layers,self.rules):
            h=layer(h,rule)
        w=(self.weight(h.mean(1,keepdim=True)).float()+trust).softmax(2)
        first=(w*h).sum(2)
        second=(w*h.square()).sum(2)
        with torch.autocast(aux.device.type,enabled=False):
            e=aux.float()
            r=e-graph.float().bmm(e)
            residual=torch.cat([e,r.clamp(-6.,6.)],-1)
        return self.add(torch.cat([first,second],2))+self.extra(residual)


def model(mode):
    return Conditional('direct') if mode=='base' else Grid(mode)

def attach(obs,mode):
    if mode=='shuffled':obs=variant(obs,'shuffle')
    return torch.from_numpy(obs).cuda()

def fit(mode,data,target,emit):
    def build(width):
        assert width==33
        return model(mode)
    with patch.object(bank_flow.channel,'Extra',build):
        net,hist=bank_flow.fit(mode,33,data,target,emit)
    assert bank_flow.channel.Extra is Extra
    return net,hist

def test():
    guard()
    torch.manual_seed(233)
    torch.set_num_threads(2)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31);t[:,:,15]=1.
    f=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    g=torch.randn(3,200,200).softmax(2)
    r=torch.randn(3,200,5,3)
    v=torch.randn(3,200,66)
    a=torch.randn(3,5,12)
    order=np.tile(np.arange(200),(3,1))
    batch=(x,t,f,g,r,v,a)
    for mode in MODES:
        torch.manual_seed(71176)
        net=model(mode).eval()
        with torch.no_grad():
            torch.manual_seed(813)
            for layer in (net.add,net.weight,net.affine[-1]):layer.weight.normal_(0,.05)
            z=net(*batch)
            if mode=='base':
                reference=z
                continue
            assert torch.equal(z,reference)
            for layer in net.layers:layer.out.weight.normal_(0,.08)
        assert not torch.equal(z,net(*batch))
        assert np.isfinite(replay(net,batch,order)).all()
        net(*batch).square().mean().backward()
        assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in net.layers.parameters())
        assert sum(p.numel() for p in net.parameters())==182128
    h=torch.randn(1,200,5,32,requires_grad=True)
    for axis in ['own','review','product']:
        layer=net.layers[0]
        u=layer(h,axis)
        g=torch.autograd.grad(u[0,0,0].sum(),h)[0]
        assert (g[0,1:,0].abs().sum()>0).item()==(axis=='product')
        assert (g[0,0,1:].abs().sum()>0).item()==(axis=='review')
        assert g[0,1:,1:].abs().sum()==0
    print('axial_rank PASS axes, zero residual, joint permutation, parameter counts and gradients',flush=True)

if __name__=='__main__':
    training_only()
    assert sys.argv[1:]==['test']
    test()
