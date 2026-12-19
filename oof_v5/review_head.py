"""Residual, product-conditioned interaction of the five review spans in the Cross-Encoder."""
from ce_train import CrossEncoder,torch,nn,fn
from common5 import CACHE,C,np
def make_idf():
    src=np.load(C/'input.npz')
    assert np.all((src['q']==102).sum(1)==5)
    docs=src['d']
    assert docs.shape==(50000,256) and docs.max()<30528 and src['q'].max()<30528
    df=np.zeros(30528,np.int32)
    for row in docs:df[np.unique(row)]+=1
    w=np.minimum(np.log((50000.+1)/(df+1)),9)/9.
    w[:103]=0
    np.save(CACHE/'idf.npy',w.astype('float32'))
    print('IDF',docs.shape,int((df>0).sum()))
class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('idf',torch.from_numpy(np.load(CACHE/'idf.npy')))
        self.project=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,96),nn.GELU())
        self.mix=nn.Sequential(nn.Linear(96*5+6,96),nn.GELU(),nn.LayerNorm(96))
        self.attn=nn.Linear(96,1)
        self.final=nn.Sequential(nn.Linear(96*3+12,96),nn.GELU(),nn.Dropout(.10),nn.Linear(96,1,bias=False))
        nn.init.zeros_(self.final[-1].weight)
    def forward(self,h,x,att,qlen):
        # Masking uses true compacted query lengths, not the 256-token ceiling.
        with torch.autocast(device_type=h.device.type,enabled=False):
            pos=torch.arange(x.size(1),device=x.device)[None,:]
            q=(pos<qlen[:,None]) & att & (x>102)
            d=(pos>=qlen[:,None]) & att & (x>102)
            rid=(x==102).long().cumsum(1)
            rv=((rid[:,None,:]==torch.arange(5,device=x.device)[None,:,None])&q[:,None,:]).float()
            live=rv.sum(-1)>0
            dr=d[:,None,:].float()
            present=torch.zeros((len(x),self.idf.numel()),device=x.device)
            present.scatter_add_(1,x,d.float())
            mask=(present.gather(1,x)>0).float()*q.float()
            w=self.idf[x]
            overlap=rv*(w*mask)[:,None,:]
            cnt=rv.sum(-1).clamp_min(1)
            mass=(rv*w[:,None,:]).sum(-1).clamp_min(1.e-4)
            common=overlap.sum(-1)
            stats=torch.stack([common/mass,overlap.amax(-1),common.log1p(),
                               (rv*mask[:,None,:]).sum(-1)/cnt,cnt.log()/5,
                               (overlap>0.55).float().sum(-1).log1p()],-1)
            weights=torch.cat([rv,dr,overlap],1)
            weights=weights/weights.sum(-1,keepdim=True).clamp_min(1.e-4)
        z=self.project(weights@h)
        u=z[:,:5]
        v=z[:,5:6].expand_as(u)
        pair=self.mix(torch.cat([u,v,u*v,(u-v).abs(),z[:,6:],stats],2))
        votes=fn.softmax(self.attn(pair).squeeze(-1).float().masked_fill(~live,-1.e4),dim=1)
        pooled=torch.cat([(pair*votes.unsqueeze(-1)).sum(1),pair.mean(1),pair.max(1).values,
                          stats.mean(1),stats.amax(1)],dim=-1)
        delta=self.final(pooled).squeeze(-1).float()
        return 4*torch.tanh(delta/4)
class ReviewCE(CrossEncoder):
    def __init__(self):
        super().__init__()
        self.evidence=Evidence()
    def forward(self,x,mask,qlen):
        h=self.model(input_ids=x,attention_mask=mask).last_hidden_state
        base=self.head(self.dropout(h[:,0])).squeeze(-1).float()
        return base+self.evidence(h,x,mask,qlen)
if __name__=='__main__':make_idf()
