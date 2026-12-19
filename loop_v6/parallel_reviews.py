"""Manipulate only review-to-review attention and rotary positions inside NomicBERT."""
from controlled_fit import torch,nn,network_state,strict,state,checksum
from safe import *
from wide_groups import training_only
from wide_fit import objective
import inspect

MODES=('plain','partition','parallel','end')
PAPER='https://proceedings.neurips.cc/paper_files/paper/2024/file/85529bc995777a74072ef63c05bedd30-Paper-Conference.pdf'

def layout(x,mask,mode):
    # One CLS, five SEP-terminated reviews, one SEP-terminated product.
    assert mode in MODES
    if mode=='plain':return mask,None
    sep=x.eq(102).int()
    sid=sep.cumsum(dim=1)-sep
    pos=torch.arange(x.shape[1],device=x.device).expand_as(x)
    is_review=(pos>0)&(sid<5)&mask
    role=torch.where(is_review,sid+1,0)
    visible=((role[:,:,None]==role[:,None,:])|(role[:,:,None]==0)|(role[:,None,:]==0)) & mask[:,None,:]
    if mode=='partition':return visible,None
    # Locate each separator by the sum of its one nonzero index. No review
    # number becomes a model input. Empty reviews still retain their separator.
    cut=torch.stack([torch.where((role==i)&sep.bool(),pos,0).sum(1) for i in range(1,6)],dim=1)
    cut=torch.cat((torch.zeros_like(cut[:,:1]),cut),dim=1)
    longest=(cut[:,1:]-cut[:,:-1]).amax(1,keepdim=True)
    rpos=pos-cut.gather(1,(role-1).clamp_min(0)) if mode=='parallel' else pos+longest-cut.gather(1,role)
    result=torch.where(is_review,rpos,pos+longest-cut[:,-1:])
    return visible,torch.where(mask&(pos>0),result,0)

class Relative(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.base=old
        self.pos=None
        assert old.dim==64 and not old.interleaved and old.scale_base is None
    def forward(self,qkv,seqlen_offset=0):
        assert seqlen_offset==0
        if self.pos is None:return self.base(qkv,seqlen_offset=0)
        b,s,n,h,d=qkv.shape
        assert self.pos.shape==(b,s) and n==3 and d==64
        self.base._update_cos_sin_cache(s,device=qkv.device,dtype=qkv.dtype)
        cos=self.base._cos_cached[self.pos].repeat(1,1,2)[:,:,None,None,:]
        sin=self.base._sin_cached[self.pos].repeat(1,1,2)[:,:,None,None,:]
        v=qkv[:,:,:2]
        a,b=v.chunk(2,-1)
        return torch.cat((v*cos+torch.cat((-b,a),dim=-1)*sin,qkv[:,:,2:]),dim=2)

class Parallel(nn.Module):
    def __init__(self,base,mode):
        super().__init__()
        self.base=base
        self.mode=mode
        assert mode in MODES
        assert len(base.model.encoder.layers)==12 and not base.model.encoder.gradient_checkpointing
        for block in base.model.encoder.layers:
            assert not block.attn.rotary_head_dim and block.attn.drop.p==0.
            block.attn.rotary_emb=Relative(block.attn.rotary_emb)
    def forward(self,x,mask):
        v,p=layout(x,mask,self.mode)
        for block in self.base.model.encoder.layers:block.attn.rotary_emb.pos=p
        try:return self.base(x,v)
        finally:
            for block in self.base.model.encoder.layers:block.attn.rotary_emb.pos=None

def example(device):
    torch.manual_seed(81502)
    x=torch.randint(107,2000,(8,640),device=device)
    x[:,0]=101
    x[:,[2,44,105,264,377,612]]=102
    x[:,613:]=0
    x[1,2]=991
    x[1,1]=102
    return x

def test(gpu=False):
    guard()
    training_only()
    strict()
    torch.set_num_threads(2)
    device='cuda' if gpu else 'cpu'
    x=example(device)
    perm=torch.as_tensor([0,*range(45,106),*range(106,265),*range(1,45),*range(265,640)],device=device)
    y=x[:,perm]
    m=x.ne(0)
    assert torch.equal(m,y.ne(0)) and torch.all(x.eq(102).sum(1)==6)
    base=network_state().to(device).eval()
    assert checksum(state(base))==get(EXP/'nested_adapter_valid.json')['start']
    with torch.no_grad():
        old=base(x,m)
        net=Parallel(base,'plain').eval()
        assert torch.equal(net(x,m),old)
        rotary=net.base.model.encoder.layers[0].attn.rotary_emb
        dummy=torch.randn(2,28,3,12,64,device=device)
        rotary.pos=torch.arange(28,device=device).expand(2,-1)
        assert torch.equal(rotary(dummy),rotary.base(dummy))
        for mode in MODES[1:]:
            net.mode=mode
            allowed,p=layout(x,m,mode)
            other,q=layout(y,m,mode)
            assert torch.equal(allowed[:,perm][:,:,perm],other)
            assert allowed[:,:,0].all() and not allowed[:,:,613:].any()
            assert not allowed[:,4,83].any() and allowed[:,377,378].all()
            assert allowed[:,378,:613].all() and allowed[:,4,44].all()
            if mode=='partition':
                assert p is None and q is None and torch.isfinite(net(x,m)).all()
                continue
            assert p.min()>=0 and p.max()<640 and torch.equal(p[:,perm],q)
            assert (p[:,378]==160).all() and (p[:,612]==394).all()
            assert (p[:,45]==(1 if mode=='parallel' else 99)).all()
            a=net(x,m);b=net(y,m)
            assert torch.isfinite(a).all() and torch.allclose(a,b,atol=1.e-4,rtol=2.e-5)
    for mode in MODES:
        net.mode=mode
        net.train()
        net.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16,enabled=gpu):out=net(x,m)
        obj,_=objective(out,4)
        obj.backward()
        assert torch.isfinite(obj) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        assert checksum(state(net.base))==get(EXP/'nested_adapter_valid.json')['start']
    print('parallel_reviews PASS',device,'baseline, rotary, mask, review order, backward',torch.cuda.max_memory_allocated()//2**20 if gpu else 0,flush=True)

if __name__=='__main__':
    assert sys.argv[1] in ('test','gpu')
    test(sys.argv[1]=='gpu')
