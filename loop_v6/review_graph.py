"""Pool five independent review signals for each item, conditioning on peer predictions."""
from safe import *
from kernel_flow import Contextual,torch,nn,F,top,norm,digest
from review_match import derange,scramble

MODES=('full','mean','shuffled','aligned','gated')
def inputs(raw,mode):
    assert raw.shape[1:]==(200,5,3) and mode in MODES[1:]
    if mode=='shuffled':
        p=derange(len(raw),1134+len(raw))
        raw=scramble(raw,p)
    return torch.from_numpy(np.ascontiguousarray(raw))

def context(raw,graph):
    b,n=raw.shape[:2]
    with torch.autocast(raw.device.type,enabled=False):
        s=raw.float()
        z=(s-s.mean(1,keepdim=True))/s.std(1,unbiased=False,keepdim=True).clamp_min(.01)
        z=z.clamp(-6,6)
        residual=z-graph.float().bmm(z.reshape(b,n,15)).reshape_as(z)
        gap=z-z.amax(1,keepdim=True)
        return torch.cat((s*2,z,residual.clamp(-6,6),gap*.25),dim=3)

class ReviewGraph(Contextual):
    def __init__(self,mode):
        super().__init__()
        self.pool=mode
        assert mode in MODES[1:]
        self.cell=nn.Sequential(nn.Linear(12,32),nn.GELU(),nn.Linear(32,32),nn.Tanh())
        if mode=='gated':
            self.weight=nn.Linear(32,1,bias=False)
            nn.init.zeros_(self.weight.weight)
        self.add=nn.Linear(64,64,bias=False)
        nn.init.zeros_(self.add.weight)

    def pool_reviews(self,raw,graph):
        a=context(raw,graph)
        if self.pool=='mean':
            a=a.mean(2,keepdim=True).expand_as(a)
        cells=self.cell(a).float()
        if self.pool=='gated':
            # Reliability is shared across items for a given review.
            weight=self.weight(cells.mean(1,keepdim=True)).float().softmax(2)
            mean=(weight*cells).sum(2)
            second=(weight*cells.square()).sum(2)
        else:
            mean=cells.mean(2)
            second=cells.square().mean(2)
        return self.add(torch.cat([mean,second],2))

    def forward(self,x,t,flags,graph,raw_scores):
        m=self.messages(x,flags)
        w=self.word(t)+self.receive(torch.cat([t,m],2))
        w=(w*t[:,:,15:16]).view(len(t),-1,8)
        mask=flags[:,:,:,None].bitwise_and(self.bits).ne(0).permute(0,2,1,3).flatten(2)
        with torch.autocast(x.device.type,enabled=False):
            raw=mask.float().bmm(w.float())
        r=(raw-raw.mean(1,keepdim=True))/(raw.std(1,unbiased=False,keepdim=True)+.12)
        h=self.rank.project(torch.cat([x,raw.clamp(-12,12)*.25,r.clamp(-6,6)],-1))
        h=h+self.pool_reviews(raw_scores,graph)
        b,n,_=h.shape
        q,k,v=self.rank.qkv(self.rank.norm(h)).view(b,n,3,4,16).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k,v)
        h=h+self.rank.out(z.transpose(1,2).reshape(b,n,64))
        message=graph.bmm(v.transpose(1,2).reshape(b,n,64))
        h=h+self.context(message)
        return self.rank.head(h+self.rank.ff(h)).squeeze(-1).float()

def network(mode):
    assert mode in MODES
    return Contextual() if mode=='full' else ReviewGraph(mode)

@torch.no_grad()
def replay(net,values,order):
    net.eval()
    if len(values)==4:
        from kernel_flow import replay as base
        return base(net,values,order)
    assert len(values)==5
    z=torch.cat([net(x.float(),t.float(),f,g.float(),v.float()) for x,t,f,g,v in
                 zip(*(a.split(32) for a in values))])
    assert torch.isfinite(z).all()
    x,t,f,g,v=[a[:32] for a in values]
    h=torch.arange(199,-1,-1,device=x.device)
    q=net(x[:,h].float(),t.float(),f[:,:,h],g[:,h][:,:,h].float(),v[:,h].flip(2).float())
    assert torch.allclose(q,z[:32,h],atol=1.e-4,rtol=1.e-4)
    return norm(np.take_along_axis(z.cpu().numpy(),order,1))

def test():
    guard()
    torch.set_num_threads(2)
    torch.manual_seed(11352)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31)
    t[:,:,15]=1
    flags=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    g=torch.randn(3,200,200).softmax(2)
    u=torch.rand(3,200,5,3)
    u[0]=0
    raw=context(u,g)
    assert raw[0].abs().max()==0
    for j in range(5):
        a=raw[:,:,j,3:6]
        assert torch.allclose(a-g.bmm(a),raw[:,:,j,6:9],atol=1.e-6)
    pc,pr=torch.randperm(200),torch.randperm(5)
    n=[]
    for mode in MODES:
        torch.manual_seed(71176)
        net=network(mode).eval()
        n.append(sum(p.numel() for p in net.parameters()))
        if mode=='full':
            z0=net(x,t,flags,g).detach()
            continue
        r=inputs(u.numpy(),mode)
        assert torch.equal(z0,net(x,t,flags,g,r))
        with torch.no_grad():net.add.weight.normal_(std=.1)
        z=net(x,t,flags,g,r)
        y=net(x[:,pc],t,flags[:,:,pc],g[:,pc][:,:,pc],r[:,pc][:,:,pr])
        assert torch.allclose(z[:,pc],y,atol=1.e-5,rtol=1.e-5)
        alt=r.clone()
        alt[:,:,:,2]=r[:,:,:,2].flip(2)
        same=torch.allclose(z,net(x,t,flags,g,alt),atol=1.e-5,rtol=1.e-5)
        assert same==(mode=='mean')
        z.square().mean().backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
        assert net.cell[0].weight.grad.abs().sum()>0
        if mode=='gated':assert net.weight.weight.grad.abs().sum()>0
        assert replay(net,(x,t,flags,g,r),np.tile(np.arange(200),(3,1))).shape==(3,200)
    assert n[1]==n[2]==n[3] and n[4]==n[3]+32
    print('review_graph PASS control, gradients, permutations, re-pairing, constant rows',n,flush=True)
if __name__=='__main__':
    assert sys.argv[1:]==['test']
    test()
