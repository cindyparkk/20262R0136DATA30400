"""Separate listing-specific and store-wide evidence without using review links."""
from safe import *
from local_kernel import (sparse,pair,normalize,sp,digest,parts,saved,read,standard,cross,
                          threadpool_limits,base,paired)
from scipy.special import logsumexp
from wide_groups import training_only
from aligned_audit import restrict
import gc
KEY='seller_language'
PAPER='https://www.cs.cornell.edu/home/llee/papers/clustir.home.html'
MODES=('text','direct','random','seller','family','combined')

def source():
    return dict(code={k:sha(ROOT/(k+'.py')) for k in (KEY,'local_kernel','stack_folds','selected_counts','prob_compare')},
         lexical=sha(V1/'feature.py'),paper=PAPER)

def clean(z,unit=True):
    z=z.tocsr().astype('f4')
    z.sum_duplicates()
    z.eliminate_zeros()
    z.sort_indices()
    assert z.has_canonical_format and z.min()>=0
    return normalize(z) if unit else z

def weights(field,group,active):
    n=len(group)
    assert active.shape==group.shape==(n,)
    idx=np.flatnonzero(active)
    member=sp.csr_matrix((np.ones(len(idx),'f4'),(idx,group[idx])),shape=(n,int(group.max())+1))
    g=member@member.T
    g.setdiag(0)
    g=clean(g,False)
    assert not g.diagonal().any() and g[~active].nnz==0
    i,j=g.nonzero()
    v=np.empty(len(i),'f4')
    for l in range(0,len(i),8192):
        if l%65536==0:guard()
        s=slice(l,l+8192)
        v[s]=field[i[s]].multiply(field[j[s]]).sum(1).A1
    assert (group[i]==group[j]).all() and v.min()>=0 and v.max()<1.001
    w=clean(sp.csr_matrix(((1.+5.*v)**2,(i,j)),shape=g.shape),False)
    return g,w

def split(a,g):
    # Products are excluded from their own context before row normalization.
    p=clean(g@a)
    common=clean(p.multiply(a.sign()),False)
    novel=clean(p-common)
    shared=clean(common)
    projection=a.multiply(p).sum(1).A1
    diff=(a-common.multiply(projection[:,None])).tocsr()
    diff.data=np.maximum(diff.data,0.)
    return p,shared,novel,clean(diff)

def context(emit):
    guard()
    stores=[r['store'].strip().casefold() for r in get(BASE/'data/catalog.json')]
    _,s=np.unique(stores,return_inverse=True)
    active=np.array([bool(z) for z in stores])
    seller=s.ravel()
    name=sparse('store')
    f=[]
    for k in ('doc','title'):
        x=sparse(k)
        a=clean(x-x.multiply(name.sign()))
        assert a.multiply(name).nnz==0
        f.append(a)
    pairwise=weights(clean(.65*f[1]+.35*f[0]),seller,active)
    assert len(stores)==50000
    size=np.diff(pairwise[0].indptr)
    proof=dict(n=len(size),n_active=int(active.sum()),nonempty=int((size>0).sum()),
                edges=int(size.sum()),graphs=[digest(g.data) for g in pairwise])
    emit('structure',proof['nonempty'],proof['edges'])
    return sparse('q'),name,f,pairwise,np.log1p(size).astype('f4'),proof

def collect(ctx,sets,emit):
    guard()
    q,name,f,graphs,size,proof=ctx
    output={k:np.empty((*cand.shape,20),'f4') for k,(_,cand) in sets.items()}
    for k,(rows,cand) in sets.items():
        output[k][:,:,0]=size[cand]
    def compute(j,d):
        for k,(rows,cand) in sets.items():
            guard()
            output[k][:,:,j]=pair(q,d,rows,cand)[:,:,0]
        emit('field',j)
    for i,d in enumerate([name,*f]):compute(i+1,d)
    for ix,g in enumerate(graphs):
        for j,x in enumerate(f):
            bank=split(x,g)
            for h,d in enumerate(bank):compute(4+8*ix+4*j+h,d)
            del bank,d
            gc.collect()
    assert all(np.isfinite(a).all() and a.min()>=0 for a in output.values())
    return output

def shuffle(z):
    rng=np.random.default_rng(772+len(z))
    order=rng.permuted(np.broadcast_to(np.arange(z.shape[1]),z.shape[:2]),axis=1)
    return np.take_along_axis(z,order[:,:,None],1)

def fold(tag,z,proof,emit):
    guard()
    t=meta('train')
    tr,h,ids=parts(tag)
    rows=t['idx'][h]
    y=t['target'][h]
    assert not np.intersect1d(t['target'][tr],y).size
    u=saved(tag)[0]
    v=read('window_fold',tag,tr,h,ids)
    data=base(rows,ids,u,v)
    parent=get(EXP/f'local_kernel_{tag}.json')
    assert digest(data)==parent['base'] and digest(ids)==parent['candidates']
    order=np.random.default_rng(71808).permutation(len(y))
    ranks={}
    summary={}
    controls=np.concatenate((data,z[:,:,:4]),axis=2)
    extras=[None,None,shuffle(z[:,:,4:]),z[:,:,4:12],z[:,:,12:],z[:,:,4:]]
    truth=ids==y[:,None]
    kept=truth.any(1)
    for k,e in zip(MODES,extras):
        guard()
        a=data if k=='text' else controls if k=='direct' else np.concatenate([controls,e],axis=2)
        pred,fits=cross(standard(a)[order],ids[order],y[order])
        pred=pred[np.argsort(order)]
        assert np.isfinite(pred).all()
        nll=logsumexp(pred[kept],axis=1)-pred[truth]
        ranks[k]=np.take_along_axis(ids,np.argsort(-pred,axis=1,kind='stable')[:,:10],axis=1)
        hits=r10(ranks[k],y)
        if k=='text':assert hits==parent['counts']['text'] and fits==parent['models']['text']
        summary[k]=dict(hits=hits,nll=float(nll.mean()),width=a.shape[2],models=fits,score=digest(pred))
        emit('fold',tag,k,hits,round(float(nll.mean()),6))
    for k in MODES:
        for m in ('text','direct','random'):summary[k]['vs_'+m]=paired(ranks[k],ranks[m],y)
    p=EXP/(KEY+'_'+tag+'.json')
    obj=dict(n=len(y),kept=int(kept.sum()),source=source(),structure=proof,fit=digest(tr),held=digest(h),
             tag=tag,parent=sha(EXP/f'local_kernel_{tag}.json'),signals=digest(z),arms=summary)
    if p.exists():assert get(p)==obj
    else:save(p,obj)

def test():
    guard()
    rng=np.random.default_rng(6274)
    w=rng.random((48,130))*(rng.random((48,130))<.25)
    w[0]=0
    z=clean(sp.csr_matrix(w))
    u=z.toarray().astype('f8')
    s=np.arange(len(w))%9
    active=s!=0
    uniform,family=weights(z,s,active)
    eq=(s[:,None]==s)&active[:,None]&~np.eye(len(w),dtype=bool)
    assert np.array_equal(uniform.toarray(),eq)
    assert np.allclose(family.toarray(),eq*(1.+5.*(u@u.T))**2,atol=2.e-6)
    for g in (uniform,family):
        a,b,c,d=split(z,g)
        expect=normalize(g.toarray().astype('f8')@u)
        assert np.allclose(a.toarray(),expect,atol=2.e-6)
        assert np.allclose(normalize(expect*(u>0)),b.toarray(),atol=2.e-6)
        assert np.allclose(normalize(expect*(u==0)),c.toarray(),atol=2.e-6)
        assert np.allclose(normalize(np.maximum(u-expect*np.sum(u*expect,1,keepdims=True),0)),d.toarray(),atol=2.e-6)
    v=rng.permutation(len(w))
    a,b=weights(z[v],s[v],active[v])
    assert np.allclose(b.toarray(),family[v][:,v].toarray())
    xyz=rng.normal(size=(14,200,6))
    assert np.array_equal(np.sort(xyz,1),np.sort(shuffle(xyz),1))
    print(KEY,'PASS exact leave-one-out, field separation, empty rows, permutation and placebo',flush=True)

if __name__=='__main__':
    guard()
    training_only()
    restrict()
    test()
    tags=sys.argv[1:]
    if tags!=['test']:
        assert tags and len(tags)==len(set(tags)) and set(tags)<=set('0123')
        now=time.monotonic()
        def emit(*args):print(KEY,round(time.monotonic()-now,1),*args,flush=True)
        with threadpool_limits(1,user_api='blas'):
            ctx=context(emit)
            t=meta('train')
            sets={}
            for tag in tags:
                _,h,ids=parts(tag)
                sets[tag]=(t['idx'][h],ids)
            out=collect(ctx,sets,emit)
            proof=ctx[-1]
            del sets,ctx
            gc.collect()
            for tag in tags:fold(tag,out[tag],proof,emit)
        emit('DONE',len(tags))
