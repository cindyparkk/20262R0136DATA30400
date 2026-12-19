"""Complete the official ranking without refitting neural or tree checkpoints."""
from neural import *
from score_official import Rerank,groups
import score_official
from mlm_fields import inputs
from threadpoolctl import threadpool_limits

@torch.no_grad()
def review_signals(device,model,docs,query,cand):
    torch.cuda.set_device(device)
    model.to('cuda')
    d=encode(model,docs)
    q=encode(model,query)
    each=encode(model,separate(query).reshape(-1,128))
    z=torch.cat([q[:,None],each.reshape(len(q),5,768)],1)
    out=[]
    for i in range(0,len(q),48):
        guard()
        sl=slice(i,i+48)
        y=z[sl]@d.T
        ix=torch.as_tensor(cand[sl],device='cuda',dtype=torch.long)
        out.append(y.gather(2,ix[:,None].expand(-1,6,-1)).transpose(1,2).half().cpu().numpy())
    return np.concatenate(out).astype('float32')

@torch.no_grad()
def tax_signals(device,model,docs,query,cand):
    torch.cuda.set_device(device)
    model.to('cuda')
    hybrid.lexical=hybrid_check.stable
    d,v=encode(model,docs,side=1)
    q,w=encode(model,query,side=0)
    centers=fn.normalize(model.classes.detach().cpu(),dim=1).numpy()
    p=softmax(28.*(q.cpu().numpy()@centers.T),axis=1)
    u=softmax(28.*(d.cpu().numpy()@centers.T),axis=1)
    p=torch.from_numpy(np.sqrt(p)).cuda()
    u=torch.from_numpy(np.sqrt(u)).cuda()
    qwords=hybrid.unpack(query,w)
    dwords=hybrid.unpack(docs,v).T.tocsr()
    out=[]
    for j in range(0,len(query),64):
        guard()
        sl=slice(j,j+64)
        panel=cand[sl]
        ix=torch.as_tensor(panel,device='cuda',dtype=torch.long)
        semantic=(q[sl]@d.T).gather(1,ix).cpu().numpy()
        lexical=np.take_along_axis((qwords[sl]@dwords).toarray(),panel,1)
        category=(p[sl]@u.T).gather(1,ix).cpu().numpy()
        out.append(np.stack([semantic,lexical,category],axis=2).astype('float16'))
    return np.concatenate(out).astype('float32')

def aux_models(docs):
    v=restore(construct(),load(R/'view_valid/update.pt',get(EXP/'view_valid.json')['stored']))
    t=restore(taxonomy_fit.Taxonomy(hybrid.priors(docs)),
              load(R/'taxonomy_valid/weights.pt',get(EXP/'taxonomy_valid.json')['weights']))
    return v,t

def additional(raw,cand):
    docs,known=inputs()
    # Preserve original length-sorted encoder batches. The first 64 rows are
    # padding only. Their gathered scores are discarded before ranking.
    q=np.vstack([known[16000:16064],raw['clean']])
    ids=np.vstack([cand[:64],cand])
    v,t=aux_models(docs)
    world=torch.cuda.device_count()
    with ThreadPoolExecutor(min(2,world)) as pool:
        a=pool.submit(review_signals,0,v,docs,q,ids)
        b=pool.submit(tax_signals,1%world,t,docs,q,ids)
        z=a.result()
        s=b.result()
    assert np.isfinite(z).all() and np.isfinite(s).all()
    return z[64:],s[64:]
