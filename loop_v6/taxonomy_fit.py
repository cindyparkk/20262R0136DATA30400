"""Joint lexical/dense retrieval and hierarchical classification using only fitting rows."""
from safe import *
from hybrid import (Hybrid,torch,nn,fn,DDP,dist,ddnf,inputs,priors,represent,unpack,objective,parts,digest,batches)
from hybrid_check import stable
import hybrid,socket
from evaluate import paired

TAGS=('valid','0','1','2','3')
def tree(fit):
    guard()
    t=meta('train')
    y=t['category'][fit]
    assert len(fit) in (12000,16000) and len(np.unique(y))==500
    mapping={}
    items=get(BASE/'data/train_gold.json')
    for i,c in zip(t['idx'][fit],y):
        path=tuple(s.strip() for s in items[i]['category_path'].split('>'))
        assert mapping.setdefault(int(c),path)==path
    del items
    assert len(set(mapping.values()))==500
    groups=[]
    for depth in [1,2]:
        prefixes=[mapping[c][:depth] for c in range(500)]
        vocab={key:j for j,key in enumerate(sorted(set(prefixes)))}
        groups.append(np.array([vocab[key] for key in prefixes],dtype=np.int64))
    assert all(len(set(z))>1 for z in groups)
    assert all(len(set(groups[0][groups[1]==k]))==1 for k in set(groups[1]))
    return np.stack(groups)

def audit_tree():
    guard()
    report={}
    for tag in TAGS:
        fit,held,ids=parts(tag)
        g=tree(fit)
        if tag=='valid':reference=g
        else:assert np.array_equal(g,reference)
        assert not np.intersect1d(fit,held).size
        a=get(EXP/f'hybrid_{tag}.json')
        assert [a[k] for k in ('fit','held','candidates')]==list(map(digest,(fit,held,ids)))
        report[tag]=dict(train=len(fit),eval=len(held),fit=digest(fit),held=digest(held),tree=digest(g),
                         labels=digest(meta('train')['category'][fit]),sizes=[int(v.max()+1) for v in g]+[500])
    return report

class Taxonomy(Hybrid):
    def __init__(self,scale):
        super().__init__(scale)
        self.classes=nn.Parameter(torch.randn(500,768)*.035)
    def forward(self,q,d):
        p=super().forward(q,d)
        return p,28.*(p[:,:,:768]@fn.normalize(self.classes,dim=1).T)

def category_loss(logits,labels,parents):
    leaf=labels.repeat(2)
    logp=fn.log_softmax(logits.flatten(0,1).float(),dim=1)
    exact=fn.nll_loss(logp,leaf)
    terms=[]
    for table in parents:
        ok=table[None,:]==table[leaf,None]
        terms.append(-torch.logsumexp(logp.masked_fill(~ok,-torch.inf),dim=1).mean())
    return (exact+.25*(terms[0]+terms[1]))/1.5

def dependencies():
    return {k:sha(ROOT/(k+'.py')) for k in ('taxonomy_fit','hybrid','hybrid_check','small_ce','view_dual','mlm_fields')}

def train(m,q,d,fit,rank,world,emit,parents):
    t=meta('train')
    ddp=DDP(m,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(9621+rank)
    low=[p for p in m.encoder.parameters() if p.requires_grad]
    high=list(m.salience.parameters())
    opt=torch.optim.AdamW([dict(params=low,weight_decay=.01),dict(params=high,weight_decay=.0),
                           dict(params=[m.classes],weight_decay=.0)],lr=2.e-4,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    history=[]
    for e in range(1,4):
        guard()
        blocks=batches(t['category'][fit],e)
        ddp.train()
        c=torch.zeros(4,device='cuda')
        skip=0
        for j,b in enumerate(blocks):
            if j%25==0:guard()
            progress=((e-1)*len(blocks)+j+1)/(3.*len(blocks))
            fac=min(progress/.1,1.1-progress)
            for group,peak in zip(opt.param_groups,[2.e-4,4.e-4,1.e-3]):group['lr']=fac*peak
            ix=fit[b.reshape(world,-1)[rank]]
            truth=torch.as_tensor(t['category'][ix],device='cuda',dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            r,cat=ddp(q[ix],d[t['target'][ix]])
            both=torch.cat(ddnf.all_gather(r),dim=1)
            loss,stats=objective(both)
            aux=category_loss(cat,truth,parents)
            scale.scale(loss+.30*aux).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            prev=scale.get_scale()
            scale.step(opt);scale.update()
            skip+=int(scale.get_scale()<prev)
            c[:3]+=stats
            c[3]+=aux.detach()
            if j in [0,9,99,199,len(blocks)-1]:
                avg=c.clone()
                dist.all_reduce(avg)
                assert skip<5 and torch.isfinite(avg).all()
                result=(avg/(world*(j+1))).tolist()
                emit('train',e,j+1,result,skip)
        history.append(dict(epoch=e,skips=skip,loss=result,order=digest(blocks)))
    opt.zero_grad(set_to_none=True)
    return history

def assess(qe,de,query,docs,centers,ids,parents):
    from scipy.special import softmax
    guard()
    q,w=qe
    d,a=de
    p=softmax(28.*(q@centers.T),axis=1)
    u=softmax(28.*(d@centers.T),axis=1)
    assert np.isfinite(p).all() and np.isfinite(u).all()
    assert p.shape==(len(ids),500) and u.shape==(50000,500)
    left=unpack(query,w)
    right=unpack(docs,a).T.tocsr()
    outputs=[]
    ranked=[]
    for i in range(0,len(p),64):
        guard()
        sl=slice(i,i+64)
        dense=q[sl]@d.T
        sparse=(left[sl]@right).toarray()
        affinity=np.sqrt(p[sl])@np.sqrt(u).T
        adjusted=dense+sparse+.05*np.log(.05+affinity)
        assert np.isfinite(adjusted).all()
        vals=[np.take_along_axis(z,ids[sl],1) for z in [dense,sparse,affinity]]
        outputs.append(np.stack(vals,axis=-1).astype(np.float16))
        ranked.append(np.stack([np.argsort(-z,axis=1,kind='stable')[:,:200]
                     for z in [dense,sparse,dense+sparse,adjusted]],axis=0))
    pred=np.concatenate(ranked,axis=1)
    for row in pred:check(row)
    panel=np.concatenate(outputs)
    assert panel.shape==(*ids.shape,3) and np.isfinite(panel).all()
    assert np.abs(panel).max()<1.001 and panel[:,:,1:].min()>=0
    def category(x):
        out=[]
        for m in parents:
            r=np.eye(int(m.max())+1,dtype=np.float32)[m]
            out.append((x@r).argmax(1))
        out.append(x.argmax(1))
        return np.stack(out,1)
    return panel,pred,category(p),category(u)

def evaluate(tag,held,ids,parents,pred,qcat,dcat):
    guard()
    if tag=='valid':
        t=meta('valid')
        assert np.array_equal(held,np.arange(16000,18000))
        gold=t['target']
        leaf=t['category']
    else:
        t=meta('train')
        gold=t['target'][held]
        leaf=t['category'][held]
    truth=np.stack([parents[0][leaf],parents[1][leaf],leaf],axis=1)
    counts=[]
    extra=[]
    misses=~(ids==gold[:,None]).any(1)
    for a in pred:
        same=a==gold[:,None]
        counts.append([int(same[:,:k].any(1).sum()) for k in [1,10,50,200]])
        extra.append(int((same.any(1)&misses).sum()))
    return dict(metrics=counts,extra=extra,missed=int(misses.sum()),vs_direct=paired(pred[3],pred[2],gold),
                query_categories=(qcat==truth).sum(0).tolist(),doc_categories=(dcat[gold]==truth).sum(0).tolist(),
                mutual=(dcat[gold]==qcat).sum(0).tolist(),prediction=digest(pred))

def main():
    guard()
    tag,key=sys.argv[1:]
    assert tag in TAGS
    name='taxonomy_'+tag
    replay=key=='verify_taxonomy_valid' and tag=='valid'
    assert replay or key==name
    out=EXP/(key+'.json')
    cache=D/(name+'.npy')
    path=R/name/'weights.pt'
    assert not out.exists() and cache.exists()==replay and path.exists()==replay
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==(4 if tag=='0' else 8)
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(910)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*msg):
        if rank==0:print(key,round(time.monotonic()-start,1),*msg,flush=True)
    fit,held,ids=parts(tag)
    ref=get(EXP/f'hybrid_{tag}.json')
    proof=get(EXP/'taxonomy_audit.json')
    assert proof['dependencies']==dependencies()
    check=proof['cases'][tag]
    assert [check[k] for k in ('fit','held')]==[digest(fit),digest(held)]
    assert check['labels']==digest(meta('train')['category'][fit])
    assert ref['candidates']==digest(ids) and ref['world']==world
    parents=torch.empty((2,500),device='cuda',dtype=torch.long)
    if rank==0:parents.copy_(torch.from_numpy(tree(fit)))
    dist.broadcast(parents,0)
    hierarchy=parents.cpu().numpy()
    assert digest(hierarchy)==check['tree']
    docs,qs=inputs()
    model=Taxonomy(priors(docs)).cuda()
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    count=sum(p.numel() for p in params.values())
    assert count==1660706+500*768
    dp,qp=[torch.as_tensor(a,dtype=torch.long,device='cuda') for a in (docs,qs)]
    emit('ready',len(fit),len(held),count)
    if replay:
        before=get(EXP/(name+'.json'))
        assert before['weights']==sha(path) and before['dependencies']==dependencies()
        stored=torch.load(path,map_location='cpu',weights_only=True)
        assert set(stored)==set(params)
        with torch.no_grad():
            for n,p in params.items():p.copy_(stored[n])
    else:
        hist=train(model,qp,dp,fit,rank,world,emit,parents)
        assert [a['order'] for a in hist]==[a['order'] for a in ref['history']]
        if rank==0 and tag=='valid':
            stored={n:p.detach().cpu() for n,p in params.items()}
            assert all(torch.isfinite(v).all() for v in stored.values())
            with path.open('xb') as f:torch.save(stored,f)
            assert all(torch.equal(stored[n],v) for n,v in torch.load(path,map_location='cpu',weights_only=True).items())
    guard()
    emit('encode',len(held))
    hybrid.lexical=stable
    de=represent(model,dp,1,rank,world)
    qe=represent(model,qp[held],0,rank,world)
    if rank==0:
        centers=fn.normalize(model.classes.detach().cpu(),dim=1).numpy()
        panel,pred,qcat,dcat=assess(qe,de,qs[held],docs,centers,ids,hierarchy)
        stats=evaluate(tag,held,ids,hierarchy,pred,qcat,dcat)
        info=dict(n=len(held),tag=tag,world=world,dependencies=dependencies(),audit=sha(EXP/'taxonomy_audit.json'),
            baseline=sha(EXP/f'hybrid_{tag}.json'),parameters=count,weights=sha(path) if tag=='valid' else None,
            fit=digest(fit),held=digest(held),candidates=digest(ids),**stats)
        if replay:
            assert all(before[k]==v for k,v in info.items())
            assert before['cache']==sha(cache) and np.array_equal(panel,np.load(cache))
            info.update(equal=True,cache=before['cache'])
        else:
            persist(cache,panel)
            assert np.array_equal(panel,np.load(cache))
            info.update(history=hist,cache=sha(cache),host=socket.gethostname().split('.')[0])
        save(out,info)
        emit('DONE',stats['metrics'],stats['extra'])
    dist.barrier();dist.destroy_process_group()

def test():
    guard()
    torch.manual_seed(304)
    torch.set_num_threads(2)
    report=audit_tree()
    g=torch.as_tensor(tree(parts('0')[0]))
    a=torch.randn(2,19,500,requires_grad=True)
    labels=torch.randint(0,500,(19,))
    p=fn.softmax(a,dim=-1)
    parts_loss=[-p.gather(2,labels[None,:,None].expand(2,-1,1)).log().mean()]
    for table in g:
        m=fn.one_hot(table).float()
        ix=table[labels][None,:,None].expand(2,-1,1)
        parts_loss.append(-(p@m).gather(2,ix).log().mean())
    loss=category_loss(a,labels,g)
    expected=(parts_loss[0]+.25*(parts_loss[1]+parts_loss[2]))/1.5
    assert torch.allclose(loss,expected)
    assert torch.allclose(*[torch.autograd.grad(x,a)[0] for x in [loss,expected]],atol=1.e-6)
    for tag in TAGS:
        ref=get(EXP/f'hybrid_{tag}.json')
        fit,held,cand=parts(tag)
        assert ref['world']==(4 if tag=='0' else 8)
        for e,s in enumerate(ref['history'],1):
            assert s['order']==digest(batches(meta('train')['category'][fit],e))
    dest=EXP/'taxonomy_audit.json'
    data=dict(dependencies=dependencies(),cases=report)
    if dest.exists():assert get(dest)==data
    else:save(dest,data)
    print('five partitions, no query overlap, tree, gradient and batch order PASS',report['valid']['sizes'])

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:main()
