"""Cross-fitted lexical prediction of catalog terms from complete review groups.
No generated text, term-level resources or individual outputs are exported.
"""
from safe import *
from controlled_fit import strict,torch,nn,fn
from mlm_fields import load_original
from small_ce import Adapter
from ordinal_time import checksum,products
from variant_fields import (parts,digest,read,saved,base,standard,cross,paired,
        logsumexp,threadpool_limits,training_only,restrict,shuffle)


KEY='catalog_words'
PAPERS=['https://doi.org/10.1145/3404835.3462922','https://arxiv.org/abs/2401.11248']
W=30522
BATCH=16
EPOCHS=3
CLEAN=BASE/'contrast_v3/cache/train_clean_384.npz'
MODES=('text','initial','shuffled','seen','novel','trained','both')

def source():
    guard()
    pre=BASE/'model/model.safetensors'
    assert sha(pre)==get(BASE/'results/verification.json')['sha256']['model/model.safetensors']
    assert sha(CLEAN)=='4f8f4115119affbba967f68026b56d7505f69bfe2c4597ca2edd68e75a706c07'
    return dict(code={k:sha(ROOT/(k+'.py')) for k in (KEY,'ordinal_time','small_ce','mlm_fields','view_dual',
           'selected_counts','stack_folds','local_kernel','prob_compare','variant_fields','seller_language','controlled_fit')},
        papers=PAPERS,batch=BATCH,epochs=EPOCHS,encoder=sha(pre),query=sha(CLEAN),
        catalog=sha(BASE/'finetune_v1/cache/mlm_ids.npy'),folds=sha(V1/'cache/folds.npy'))

def make_batches(categories,seed):
    assert len(categories)%BATCH==0
    rng=np.random.default_rng(seed)
    blocks=[]
    for k in np.unique(categories):
        indices=rng.permutation(np.flatnonzero(categories==k))
        blocks.extend(indices.reshape(-1,4))
    b=rng.permutation(np.stack(blocks)).reshape(-1,BATCH)
    assert np.array_equal(np.sort(b.ravel()),np.arange(len(categories)))
    y=categories[b.reshape(-1,4)]
    assert (y==y[:,:1]).all()
    return b

def document_terms(d,w=W):
    # Binary terms with weights based only on catalog frequency.
    assert d.ndim==2 and d.min()>=0 and d.max()<w
    ids=np.sort(d,axis=1)
    keep=(ids>103)&(ids!=np.roll(ids,1,1))
    keep[:,0]=ids[:,0]>103
    df=np.bincount(ids[keep].astype('i4'),minlength=w)
    importance=np.sqrt(np.clip(np.log((len(d)+1.)/(df+1.)),.12,6.))
    x=importance[ids]*keep
    assert (x.sum(1)>0).all()
    x=x/x.sum(1,keepdims=True)
    prior=np.bincount(ids.ravel().astype('i4'),weights=x.ravel(),minlength=w)+.2
    prior=np.log(prior/prior.sum())
    assert np.isfinite(prior).all()
    return ids.astype('i4'),x.astype('f4'),prior.astype('f4')

def loss(z,terms,weights,prior):
    # Each row has an independent vocabulary distribution. Scores use unit-sum document
    # term weights. The background for the contrastive loss is fixed across queries.
    log=z.float().log_softmax(-1)
    n=len(terms)
    index=terms.long().reshape(1,-1).expand(n,-1)
    raw=log.gather(1,index).reshape(n,n,-1)
    ll=(raw*weights[None]).sum(-1)
    lift=ll-(prior[terms.long()]*weights).sum(1)[None]
    target=torch.arange(n,device=z.device)
    positive=-ll.diagonal().mean()
    contrast=fn.cross_entropy(5.*lift,target)
    value=positive+.25*contrast
    acc=(lift.argmax(1)==target).float().mean()
    return value,torch.stack([positive.detach(),contrast.detach(),acc])

def channels(z,q,d,w,p,ids):
    # 'seen' means present in this query text, independent of training membership.
    log=z.float().log_softmax(1)
    i=d[ids].long()
    a=w[ids]
    present=torch.zeros_like(log,dtype=torch.bool)
    present.scatter_(1,q.long(),True)
    shape=i.shape
    seen=present.gather(1,i.flatten(1)).reshape(shape)
    ll=log.gather(1,i.flatten(1)).reshape(shape)
    lift=ll-p[i]
    vals=[]
    for ok in (seen,~seen):
        u=a*ok
        total=u.sum(2)
        value=(u*lift).sum(2)
        positive=(u*lift.clamp_min(0)).sum(2)
        vals.extend((value,positive,value/(.04+total)))
    return torch.stack(vals,2)

class Lexicon(nn.Module):
    def __init__(self):
        super().__init__()
        m,head=load_original()
        self.encoder=m
        self.head=head
        assert self.head.decoder.weight is self.encoder.embeddings.word_embeddings.weight
        for block in m.encoder.layers[-6:]:
            for sub,names in [(block.attn,['Wqkv','out_proj']),(block.mlp,['fc11','fc12','fc2'])]:
                for name in names:setattr(sub,name,Adapter(getattr(sub,name),r=16))
            for layer in block.modules():
                if isinstance(layer,nn.LayerNorm):layer.requires_grad_(True)
        for name,param in head.named_parameters():
            if not name.startswith('decoder.'):param.requires_grad_(True)
        assert not self.head.decoder.weight.requires_grad
        self.dropout=nn.Dropout(.10)
    def forward(self,x):
        mask=x.ne(0)
        y=self.encoder(input_ids=x,attention_mask=mask).last_hidden_state
        h=(y.float()*mask.unsqueeze(2)).sum(1)/mask.sum(1,keepdim=True)
        return self.head(self.dropout(.5*(h+y[:,0].float()))[:,None])[:,0,:W].float()

def fit(net,q,terms,weights,prior,positive,cat,seed,emit,epochs=EPOCHS):
    assert len(positive)==len(cat)==len(q)
    guard()
    torch.manual_seed(seed)
    net.train()
    params=[p for p in net.parameters() if p.requires_grad]
    n=sum(p.numel() for p in params)
    assert 1.e6<n<5.e6
    opt=torch.optim.AdamW(params,lr=2.e-4,weight_decay=.01,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=4000)
    steps=len(q)//BATCH
    hist=[]
    for e in range(epochs):
        guard()
        order=make_batches(cat,seed+e+247)
        assert len(order)==steps
        seen=torch.zeros(3,device='cuda')
        skips=0
        for j,sel in enumerate(order):
            if j%40==0:guard()
            i=e*steps+j
            rate=min((1.+i)/max(1.,.1*steps),.1+.9*(epochs*steps-i)/(epochs*steps))
            opt.param_groups[0]['lr']=2.e-4*rate
            ix=torch.as_tensor(sel,device='cuda')
            pi=positive[ix]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):z=net(q[ix].long())
            obj,g=loss(z,terms[pi],weights[pi],prior)
            seen+=g
            scale.scale(obj).backward()
            scale.unscale_(opt)
            grad=torch.nn.utils.clip_grad_norm_(params,1.)
            before=scale.get_scale()
            scale.step(opt);scale.update()
            skips+=int(scale.get_scale()<before)
            if (j+1)%250==0 or j+1==steps or j==0:
                assert skips<8 and torch.isfinite(seen).all()
                emit('train',e+1,j+1,skips,round(float(seen[1]/(j+1)),5),torch.cuda.max_memory_allocated()//2**20)
        assert torch.isfinite(grad)
        hist.append(dict(epoch=e+1,n=len(q),steps=steps,skips=skips,order=digest(order),metrics=(seen/steps).tolist()))
    opt.zero_grad(set_to_none=True)
    return dict(history=hist,parameters=n,model=checksum(net))

@torch.no_grad()
def evaluate(net,q,d,w,p,ids):
    net.eval()
    out=[]
    for start in range(0,len(q),32):
        if start%512==0:guard()
        x=q[start:start+32].long()
        with torch.autocast('cuda',dtype=torch.float16):z=net(x)
        out.append(channels(z,x,d,w,p,ids[start:start+32]))
    result=torch.cat(out,0)
    assert result.shape==(*ids.shape,6) and torch.isfinite(result).all()
    return result.cpu().numpy()

def features(tag,emit):
    guard()
    assert tag in ('0','1','2','3','valid')
    cfg=source()
    tr,h,ids=parts(tag)
    data=meta('train')
    with np.load(CLEAN) as nz:qs=nz['x'].astype('i4')
    assert qs.shape==(16000,384) and qs.min()>=0 and qs.max()<W
    if tag=='valid':
        with np.load(BASE/'contrast_v3/cache/valid_clean_384.npz') as nz:q=nz['x'].astype('i4')
        assert np.array_equal(tr,np.arange(16000)) and np.array_equal(h,np.arange(16000,18000))
        assert q.shape==(2000,384) and not np.intersect1d(data['idx'],meta('valid')['idx']).size
        ids=stage()['cand']
        seed=4024
    else:
        assert len(tr)==12000 and len(h)==4000 and not np.intersect1d(tr,h).size
        assert not np.intersect1d(data['target'][tr],data['target'][h]).size
        q=qs[h]
        seed=4020+int(tag)
    check(ids)
    terms,weights,prior=document_terms(products())
    proof=dict(source=cfg,tag=tag,fit=digest(tr),held=digest(h),queries=digest(q),
        candidates=digest(ids),targets=digest(data['target'][tr]),prior=digest(prior),inputs=digest(qs[tr]))
    torch.manual_seed(8471)
    net=Lexicon().cuda()
    proof['initial']=checksum(net)
    g=[torch.as_tensor(x,device='cuda') for x in (terms,weights,prior)]
    qi=torch.as_tensor(q,device='cuda')
    ids_t=torch.tensor(ids,device='cuda',dtype=torch.long)
    pos=torch.tensor(data['target'][tr],device='cuda',dtype=torch.long)
    a=evaluate(net,qi,*g,ids_t)
    emit('baseline',tag,len(q))
    fitinfo=fit(net,torch.as_tensor(qs[tr],device='cuda'),*g,pos,data['category'][tr],seed,emit)
    assert fitinfo['model']!=proof['initial']
    b=evaluate(net,qi,*g,ids_t)
    c=evaluate(net,qi[:64],*g,ids_t[:64])
    assert np.array_equal(b[:64],c)
    proof.update(training=fitinfo,zero=digest(a),learned=digest(b))
    assert cfg==source()
    return a,b,proof

def report(tag,emit):
    guard()
    a,b,proof=features(tag,emit)
    tr,h,ids=parts(tag)
    t=meta('train'); y=t['target'][h]
    x=base(t['idx'][h],ids,saved(tag)[0],read('window_fold',tag,tr,h,ids))
    parent=get(EXP/f'local_kernel_{tag}.json')
    assert digest(x)==parent['base'] and digest(ids)==parent['candidates']
    order=np.random.default_rng(71808).permutation(len(y))
    ranks={};summary={}
    truth=ids==y[:,None];kept=truth.any(1)
    for name,extra in zip(MODES,[None,a,shuffle(b),b[:,:,:3],b[:,:,3:],b,np.dstack([a,b])]):
        guard()
        u=x if extra is None else np.dstack([x,extra])
        pred,fits=cross(standard(u)[order],ids[order],y[order])
        pred=pred[np.argsort(order)]
        assert np.isfinite(pred).all()
        nll=logsumexp(pred[kept],axis=1)-pred[truth]
        ranks[name]=np.take_along_axis(ids,np.argsort(-pred,axis=1,kind='stable')[:,:10],axis=1)
        hits=r10(ranks[name],y)
        if name=='text':assert hits==parent['counts']['text'] and fits==parent['models']['text']
        summary[name]=dict(hits=hits,nll=float(nll.mean()),width=u.shape[2],models=fits,score=digest(pred))
        emit('fold',tag,name,hits,round(float(nll.mean()),6))
    for k in MODES:
        for m in ('text','initial','shuffled','trained'):summary[k]['vs_'+m]=paired(ranks[k],ranks[m],y)
    p=EXP/(KEY+'_'+tag+'.json')
    obj=dict(n=len(y),kept=int(kept.sum()),proof=proof,tag=tag,parent=sha(EXP/f'local_kernel_{tag}.json'),arms=summary)
    if p.exists():assert get(p)==obj
    else:save(p,obj)

def test(gpu=False):
    guard()
    torch.manual_seed(6129)
    rng=np.random.default_rng(512)
    n,l,b=16,19,160
    docs=rng.integers(104,b,size=(n,l),dtype='i4')
    docs[:,:4]=[0,101,102,103]
    docs[:,5]=docs[:,4]
    d,w,p=[torch.from_numpy(x) for x in document_terms(docs,b)]
    dense=torch.zeros((n,b)).scatter_add_(1,d.long(),w)
    assert torch.allclose(dense.sum(1),torch.ones(n)) and dense[:,:104].count_nonzero()==0
    assert torch.equal(dense>0,torch.zeros_like(dense).scatter_(1,torch.from_numpy(docs).long(),1.).bool() & (torch.arange(b)>103))
    assert torch.allclose((dense.sum(0)+.2)/(n+b*.2),p.exp())
    q=torch.randint(104,b,(n,20))
    z=torch.randn(n,b,requires_grad=True)
    ll=z.log_softmax(-1)
    scores=(ll-p)@dense.T
    y=torch.arange(n)
    pred=loss(z,d,w,p)[0]
    ref=-(ll*dense).sum(1).mean()+.25*fn.cross_entropy(5*scores,y)
    assert torch.allclose(pred,ref,atol=1.e-5)
    assert torch.allclose(torch.autograd.grad(pred,z)[0],torch.autograd.grad(ref,z)[0],atol=1.e-6)
    sel=y.repeat(n,1)
    us=channels(z,q,d,w,p,sel)
    assert us.shape==(n,n,6) and torch.allclose(us[:,:,0]+us[:,:,3],scores,atol=1.e-6)
    idx=torch.randperm(n)
    assert torch.equal(us[:,idx],channels(z,q,d,w,p,sel[:,idx]))
    for offset,mask in [(0,torch.zeros_like(z).scatter_(1,q,1.)),(3,torch.ones_like(z).scatter_(1,q,0.))]:
        val=((ll-p)*mask)@dense.T
        for j,out in enumerate((val,((ll-p).relu()*mask)@dense.T,val/(.04+mask@dense.T))):
            assert torch.allclose(us[:,:,offset+j],out,atol=1.e-5)
    cat=np.repeat(np.arange(4),4)
    assert make_batches(cat,9).shape==(1,16)
    if gpu:
        source()
        net=Lexicon().cuda()
        assert net.head.decoder.weight is net.encoder.embeddings.word_embeddings.weight
        before=checksum(net)
        x=torch.randint(104,W,(n,384),device='cuda')
        x[:,0]=101;x[:,360]=102;x[:,361:]=0
        g=[torch.as_tensor(a,device='cuda') for a in document_terms(rng.integers(104,W,(n,192),dtype='i4'))]
        ids=sel.cuda()
        a=evaluate(net,x,*g,ids)
        info=fit(net,x,*g,y.cuda(),cat,819,lambda *v:None,epochs=1)
        assert info['model']!=before and info['history'][0]['skips']==0
        u=evaluate(net,x,*g,ids)
        assert np.array_equal(evaluate(net,x,*g,ids),u) and not np.array_equal(a,u)
    print(KEY,'PASS','cuda' if gpu else 'cpu','terms, prior, gradients, split likelihood, order',flush=True)

if __name__=='__main__':
    guard()
    strict()
    training_only()
    restrict()
    torch.set_num_threads(2)
    if sys.argv[1:]==['test']:
        test()
    else:
        tag,key=sys.argv[1:]
        assert tag in ('gpu','0','1','2','3') and key==KEY+'_'+tag
        assert os.environ.get('WORLD_SIZE','1')=='1' and torch.cuda.device_count()==1
        torch.cuda.set_device(0)
        now=time.monotonic()
        def emit(*args):print(key,round(time.monotonic()-now,1),*args,flush=True)
        with threadpool_limits(1,user_api='blas'):
            if tag=='gpu':test(True)
            else:
                assert not (EXP/(key+'.json')).exists()
                report(tag,emit)
        emit('DONE')
