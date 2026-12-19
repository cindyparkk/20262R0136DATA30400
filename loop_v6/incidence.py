"""Track which of five reviews contributed each term of the neural ranker."""
from safe import *
import term_fields as tf, scipy.sparse as sp
from feature import get as sparse
from condition_net import Conditional,torch,nn,context,digest,norm
from review_match import parts,derange
from review_graph import F
from wide_groups import training_only
import bank_flow,condition_net
from unittest.mock import patch

MODES=('base','shuffled','pooled','binary','split','linked','observed','both')
WIDTHS=(33,)*len(MODES)
PAPERS=['https://aclanthology.org/N16-1174/','https://arxiv.org/abs/1709.07871']

def source():
    guard()
    return dict(code=sha(Path(__file__)),deps={k:sha(ROOT/(k+'.py')) for k in
        ('trial_term','term_fields','review_match','review_graph','condition_net')},
        vocabulary=sha(V1/'lexical.py'),proof=sha(EXP/'review_flow.json'))

def membership(ctx,single,t,fit,rows,ids,terms,flags):
    guard()
    assert not np.intersect1d(rows,t['idx'][fit]).size
    raw,docs=ctx
    q=raw[rows]
    folded=raw[t['idx'][fit]]
    w=[tf.odds(folded,d[t['target'][fit]])[0] for d in docs[:2]]
    part=[single[rows*5+j].sign().tocsr() for j in range(5)]
    for a in part:
        a.sum_duplicates();a.sort_indices()
    assert (sum(part)!=q).nnz==0
    bag=sp.csr_matrix((np.ones(ids.size,'float32'),ids.astype('int32').ravel(),
                       np.arange(0,ids.size+1,200,dtype='int32')),shape=(len(ids),50000))
    exposed=(bag@docs[0]).multiply(q.sign()).tocsr()
    exposed.sort_indices()
    out=np.zeros((len(ids),96,5),np.uint8)
    for i in range(len(ids)):
        if i%256==0:guard()
        u=slice(*exposed.indptr[i:i+2])
        v=exposed.indices[u]
        s=slice(*q.indptr[i:i+2])
        index=np.searchsorted(q.indices[s],v)
        assert np.array_equal(q.indices[s][index],v)
        freq=q.data[s][index]
        rel=(.3*tf.props[v,0]+w[0][v]+.5*w[1][v])*np.sqrt(freq)
        take=np.argsort(-rel,kind='stable')[:96]
        tok=v[take]
        hits=exposed.data[u][take]
        m=len(tok)
        assert np.array_equal((flags[i,:m]&1).sum(1),hits)
        assert np.allclose(terms[i,:m,0],tf.props[tok,0]/6.)
        assert np.allclose(terms[i,:m,13],freq[take]/5.)
        if i%128==0:
            for j,d in enumerate(docs):
                assert np.array_equal((flags[i,:m]>>j)&1,d[ids[i]][:,tok].toarray().T)
        for j,p in enumerate(part):
            vocab=p.indices[slice(*p.indptr[i:i+2])]
            out[i,:m,j]=np.isin(tok,vocab,assume_unique=True)
    assert np.array_equal(out.sum(2)>0,terms[:,:,15]>0)
    assert np.array_equal(out.sum(2),np.rint(5*terms[:,:,13]))
    return out

def prepare(train,y,valid,emit):
    guard()
    ctx=tf.prepare()
    single=sparse('single')
    t=meta('train')
    train_mask=np.empty((len(y),96,5),np.uint8)
    start=0
    proof=[]
    for tag in ('0','1','2','3','valid'):
        guard()
        fit,h,cand=parts(tag)
        if tag=='valid':
            assert start==len(y)==15230
            a=stage()['cand']
            rows=meta('valid')['idx']
            assert np.array_equal(np.sort(cand,1),np.sort(a,1))
            f,g=valid[1:]
        else:
            match=cand==t['target'][h,None]
            keep=match.any(1)
            a=cand[keep]
            end=start+len(a)
            assert np.array_equal(match[keep].argmax(1),y[start:end])
            rows=t['idx'][h[keep]]
            f,g=(z[start:end] for z in train[1:])
        z=membership(ctx,single,t,fit,rows,a,f,g)
        if tag!='valid':
            train_mask[start:end]=z
            start=end
        totals=np.bincount(z.sum(2,dtype=np.int32).ravel(),minlength=6).tolist()
        proof.append(dict(tag=tag,n=len(z),terms=digest(f),flags=digest(g),candidates=digest(a),
                          rows=digest(rows),mask=digest(z),counts=totals))
        emit('incidence',tag,len(z),sum(totals[1:]))
    return train_mask,z,proof

def attach(obs,mask,mode):
    assert mode in MODES
    metadata=torch.from_numpy(obs).cuda()
    if mode=='base':return (metadata,)
    if mode=='shuffled':
        idx=derange(len(obs),48322+len(obs))
        mask=np.take_along_axis(mask,idx[:,None,:],axis=2)
    return metadata,torch.from_numpy(mask).cuda()

class Hierarchy(Conditional):
    def __init__(self,mode):
        super().__init__('direct')
        self.kind=mode
        assert mode in MODES[1:]
        if mode in ('observed','both'):
            self.projection=nn.Linear(12,32,bias=False)
            nn.init.zeros_(self.projection.weight)
        if mode!='observed':
            self.local=nn.Linear(16,32,bias=False)
            nn.init.zeros_(self.local.weight)

    def review(self,s,graph,aux,a,local):
        h=self.cell(context(s,graph)).float()
        if self.kind!='observed':
            with torch.autocast(h.device.type,enabled=False):
                z=(local-local.mean(1,keepdim=True))/(local.std(1,unbiased=False,keepdim=True)+.12)
                extra=torch.cat([local.clamp(-8.,8.)*.25,z.clamp(-6.,6.)],-1)
            h=h+self.local(extra).float().tanh()
        scale,shift,trust=self.affine(a).float()[:,None].split((32,32,1),-1)
        h=h*(1.+.75*scale.tanh())+.5*shift.tanh()
        w=(self.weight(h.mean(1,keepdim=True)).float()+trust).softmax(2)
        first=(w*h).sum(2)
        second=(w*h.square()).sum(2)
        with torch.autocast(aux.device.type,enabled=False):
            e=aux.float()
            residual=torch.cat([e,(e-graph.float().bmm(e)).clamp(-6.,6.)],-1)
        return self.add(torch.cat([first,second],2))+self.extra(residual)
    
    def forward(self,x,t,flags,graph,scores,aux,a,links):
        b,n=x.shape[:2]
        m=self.messages(x,flags)
        w=self.word(t)+self.receive(torch.cat([t,m],2))
        with torch.autocast(x.device.type,enabled=False):
            links=links.float()
            split=links/links.sum(-1,keepdim=True).clamp_min(1)
            if self.kind=='pooled':links=split.mean(2,keepdim=True).expand_as(split)
            elif self.kind!='binary':links=split
            membership=split.bmm(a.float())
        if self.kind in ('observed','both'):
            w=w+self.projection(membership)
        w=(w*t[:,:,15:16]).view(b,-1,8)
        matches=flags[:,:,:,None].bitwise_and(self.bits).ne(0).permute(0,2,1,3).flatten(2)
        with torch.autocast(x.device.type,enabled=False):
            raw=matches.float().bmm(w.float())
            local=None
            if self.kind!='observed':
                # Share field-specific match embeddings but retain one vector for each review.
                v=w.float().reshape(b,-1,4,1,8)*links[:,:,None,:,None]
                if self.kind!='linked' and self.kind!='both':v=v.detach()
                local=matches.float().bmm(v.reshape(b,-1,40)).reshape(b,n,5,8)
        r=(raw-raw.mean(1,keepdim=True))/(raw.std(1,unbiased=False,keepdim=True)+.12)
        h=self.rank.project(torch.cat([x,raw.clamp(-12,12)*.25,r.clamp(-6,6)],-1))
        h=h+self.review(s=scores,graph=graph,aux=aux,a=a,local=local)
        q,k,v=self.rank.qkv(self.rank.norm(h)).view(b,n,3,4,16).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k,v)
        h=h+self.rank.out(z.transpose(1,2).reshape(b,n,64))
        message=graph.bmm(v.transpose(1,2).reshape(b,n,64))
        h=h+self.context(message)
        return self.rank.head(h+self.rank.ff(h)).squeeze(-1).float()

def model(mode):
    return Conditional('direct') if mode=='base' else Hierarchy(mode)

def fit(mode,inputs,target,emit):
    if mode=='base':return condition_net.fit('direct',inputs,target,emit)
    with patch.object(bank_flow.channel,'Extra',lambda width:model(mode)):
        return bank_flow.fit(mode,33,inputs,target,emit)

@torch.no_grad()
def replay(net,values,order):
    if len(values)==7:return condition_net.replay(net,values,order)
    net.eval()
    def as_float(batch):
        return [v if i in (2,7) else v.float() for i,v in enumerate(batch)]
    z=torch.cat([net(*as_float(batch)) for batch in zip(*(v.split(32) for v in values))])
    assert torch.isfinite(z).all()
    x,t,f,g,r,v,a,links=as_float([v[:32] for v in values])
    p=torch.arange(199,-1,-1,device=x.device)
    check=net(x[:,p],t.flip(1),f.flip(1)[:,:,p],g[:,p][:,:,p],r[:,p].flip(2),v[:,p],a.flip(1),links.flip((1,2)))
    assert torch.allclose(check,z[:32,p],atol=1.e-4,rtol=1.e-4)
    return norm(np.take_along_axis(z.cpu().numpy(),order,1))

def test():
    guard()
    torch.set_num_threads(2)
    torch.manual_seed(824)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31);t[:,:,15]=1.;t[:,85:,15]=0.
    f=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    g=torch.randn(3,200,200).softmax(2)
    r=torch.randn(3,200,5,3)
    v=torch.randn(3,200,66)
    a=torch.randn(3,5,12)
    mask=torch.randint(0,2,(3,96,5),dtype=torch.uint8)
    mask[:,:85,0]=1
    mask[:,85:]=0
    order=np.tile(np.arange(200),(3,1))
    for mode in MODES:
        torch.manual_seed(71176)
        net=model(mode).eval()
        batch=(x,t,f,g,r,v,a)+(() if mode=='base' else (mask,))
        out=net(*batch)
        if mode=='base':ref=out.detach()
        assert torch.equal(out.detach(),ref)
        n=sum(p.numel() for p in net.parameters())
        assert n==177904+512*(mode not in ('base','observed'))+384*(mode in ('observed','both'))
        with torch.no_grad():
            # The reference starts with all new word features gated off.
            # Exercise the downstream path after verifying exact initial equality.
            gate=net.rank.project[0].weight[:,670:]
            assert gate.shape==(128,16) and not gate.count_nonzero()
            gate.normal_(0,.01)
            net.add.weight.normal_(0,.03)
            if hasattr(net,'local'):net.local.weight.normal_(0,.01)
            if hasattr(net,'projection'):net.projection.weight.normal_(0,.01)
        z=net(*batch)
        z.square().mean().backward()
        for k in ('local','projection'):
            if hasattr(net,k):
                grad=getattr(net,k).weight.grad
                assert torch.isfinite(grad).all() and grad.abs().sum()>0
        assert np.isfinite(replay(net,batch,order)).all()
    print('incidence PASS masking, controls, gradients, candidate, word and review order',flush=True)
