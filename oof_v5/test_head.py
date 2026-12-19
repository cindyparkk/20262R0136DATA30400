"""Check compacted segment masking, padding and autograd without reviewing any text."""
from review_head import *
from ce_data import pack
def check():
    torch.set_num_threads(2);torch.manual_seed(415)
    h=Evidence()
    sample=np.load(C/'input.npz')
    data={k:torch.as_tensor(sample[k],dtype=torch.long) for k in sample.files}
    qi=torch.tensor([1,7,89,30])
    di=torch.tensor([233,128,902,195])
    x,att=pack(data,qi,di)
    l=data['qlen'][qi]
    latent=torch.randn(4,512,768,requires_grad=True)
    a=h(latent,x,att,l)
    assert (a==0).all()
    with torch.no_grad():h.final[-1].weight.normal_(0,.02)
    h.eval()
    out=h(latent,x,att,l)
    out.sum().backward()
    assert (latent.grad[~att]==0).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in h.parameters())
    assert (out.abs()>1.e-6).all()
    assert torch.allclose(out,h(latent.flip(0),x.flip(0),att.flip(0),l.flip(0)).flip(0),atol=1e-5)
    assert torch.allclose(out,h(latent.masked_fill(~att[:,:,None],12.),x,att,l),atol=1e-5)
    print('PASS identity, boundary, masked padding, batch permutation, gradient')
if __name__=='__main__':check()
