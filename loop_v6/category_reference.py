"""Do the actual category groups improve the alignment, beyond density and shared anchors?"""
from relative_pairs import (guard,training_only,restrict,check,context,meta,R,EXP,Path,get,sha,
    np,sp,clean,normalize,labels,support,products,parts,saved,read,base,standard,paired,logsumexp,
    threadpool_limits,shuffle,save,digest,cross_save,r10,os,sys,time,gc)
import relative_pairs as rel
import reference_density as rd
from taxonomy_fit import tree
from safe import ROOT
KEY='category_reference'
PAPERS=['https://arxiv.org/abs/1703.05175',*rd.PAPERS]
FIELDS=('linear','cubic','leaf','global','random','siblings','exclusive','centered',
        'root','parent','detail','cosine','unadjusted','permuted')
MODES=('text','plain','leaf','global','random','siblings','exclusive','centered',
       'root','parent','detail','cosine','unadjusted','permuted','hierarchy','both')
def origin():
    return dict(code=sha(Path(__file__)),prior=rd.origin(),hierarchy=sha(ROOT/'taxonomy_fit.py'),
                seed=17432,papers=PAPERS,fields=list(FIELDS))
def groups(y,parents):
    rng=np.random.default_rng(17432)
    top,mid=parents[:,y]
    other=y.copy()
    for i in np.unique(mid):
        subset=np.flatnonzero(mid==i)
        other[subset]=rng.permutation(y[subset])
    assert np.array_equal(mid,parents[1,other])
    rnd=rng.permutation(y)
    assert all(np.array_equal(np.sort(z),np.sort(y)) for z in [other,rnd])
    paths=(y,np.zeros_like(y),rnd,other,top,mid)
    return [labels(a)[0] for a in paths],labels(y)[1]
def features(u,v,left,right,cls,parents,ii,jj):
    projections,p=groups(cls,parents)
    a=rd.scaled(u,left,'dual')
    b=rd.scaled(v,right,'dual')
    raw=rel.project(u,1)
    raw2=rel.project(v,1)
    def project(x,y,h):
        return products(clean(x@h),clean(y@h),ii,jj)
    values=[products(raw,raw2,ii,jj),products(rel.project(u,3),rel.project(v,3),ii,jj)]
    means=[project(a,b,w) for w in projections]
    leaf,overall,random,siblings,root,parent=means
    h=projections[0]
    diag=h.multiply(h).sum(1).A1
    # Remove the part of a category inner product coming from the same reference.
    exact=products(clean(a.multiply(diag[None,:])),b,ii,jj)
    exclusive=leaf-exact
    assert exclusive.min()>-1e-5
    cosine=products(clean(normalize(a@h)),clean(normalize(b@h)),ii,jj)
    values.extend([leaf,overall,random,siblings,exclusive,leaf-overall,root,parent,leaf-parent,
                   cosine,project(raw,raw2,h),
                   project(rd.scaled(u,left[p],'dual'),rd.scaled(v,right[p],'dual'),h)])
    result=np.stack(values,axis=1)
    assert result.shape==(len(ii),len(FIELDS)) and np.isfinite(result).all()
    return result
def select(z):
    assert z.shape[-1]==2*len(FIELDS)
    def cols(*names):
        return z[:,:,[side+FIELDS.index(k) for side in (0,len(FIELDS)) for k in names]]
    first=['linear','cubic']
    return [None,cols(*first),*[cols(*first,k) for k in FIELDS[2:]],
            cols(*first,'root','parent','leaf'),cols(*first,'leaf','global','cosine','exclusive')]
def test():
    guard()
    rng=np.random.default_rng(61)
    y=np.repeat(np.arange(6),5)
    parents=np.array([[0,0,0,0,1,1],[0,0,1,1,2,2]])
    x,d=[sp.csr_matrix(normalize(rng.random((30,22)))) for _ in range(2)]
    left,right=rd.banks(x,d)
    u=support(x[:8],x,9)
    v=support(d[8:15],d,9)
    ii,jj=np.indices((8,7)).reshape(2,-1)
    z=features(u,v,left,right,y,parents,ii,jj)
    simple=rd.features(u,v,left,right,y,ii,jj)
    assert np.array_equal(simple[:,[0,1,5]],z[:,:3])
    l=rd.scaled(u,left,'dual').toarray()
    r=rd.scaled(v,right,'dual').toarray()
    expected=(y[:,None]==y[None,:]).astype(float)/5.
    np.fill_diagonal(expected,0.)
    assert np.allclose(z[:,6],(l@expected@r.T)[ii,jj],atol=1.e-6)
    assert np.allclose(z[:,3],(l.sum(1)[ii]*r.sum(1)[jj])/len(y),atol=1.e-6)
    p=rng.permutation(len(ii))
    assert np.allclose(z[p],features(u,v,left,right,y,parents,ii[p],jj[p]))
    out=select(np.tile(z.reshape(8,7,14),(1,1,2)))
    assert len(out)==len(MODES) and out[2].shape==(8,7,6)
    print(KEY,'synthetic PASS',flush=True)

def build(ctx,t,fit,rows,cand,emit):
    guard()
    q,d,group=ctx
    parents=tree(fit)
    train=t['idx'][fit]
    prod=t['target'][fit]
    check(cand)
    assert len(fit) in (12000,16000) and cand.shape==(len(rows),200)
    assert not np.intersect1d(rows,train).size and len(np.unique(prod))==len(prod)
    result=np.zeros((*cand.shape,2*len(FIELDS)),'f4')
    seen=np.zeros(cand.shape,'i1')
    proof=[]
    for b in range(3):
        guard()
        use=np.flatnonzero(group[prod]!=b)
        ii,jj=np.nonzero(group[cand]==b)
        docs,inv=np.unique(cand[ii,jj],return_inverse=True)
        inv=inv.ravel()
        assert not np.intersect1d(docs,prod[use]).size and np.array_equal(docs[inv],cand[ii,jj])
        y=t['category'][fit[use]]
        x=q[train[use]]
        z=d[prod[use]]
        emit('reference',b,len(use),len(ii),len(docs))
        penalty=rd.banks(x,z)
        for j,(qa,da) in enumerate([(x,z),(z,x)]):
            u=support(q[rows],qa)
            v=support(d[docs],da)
            emit('links',b,j,u.nnz,v.nnz)
            result[ii,jj,j*len(FIELDS):(j+1)*len(FIELDS)]=features(u,v,penalty[j],penalty[1-j],y,parents,ii,inv)
            del u,v
        seen[ii,jj]+=1
        proof.append(dict(block=b,fit=len(use),pairs=len(ii),assignment=digest(fit[use]),
                         categories=digest(y),banks=[digest(w) for w in penalty]))
        gc.collect()
    assert (seen==1).all() and np.isfinite(result).all()
    return result,proof

def fold(ctx,tag):
    guard()
    start=time.monotonic()
    key=KEY+'_'+tag
    dest=EXP/(key+'.json')
    assert not dest.exists() and not (R/key).exists()
    (R/key).mkdir(mode=0o700)
    def emit(*v):print(key,round(time.monotonic()-start,1),*v,flush=True)
    t=meta('train')
    tr,h,ids=parts(tag)
    rows=t['idx'][h]
    y=t['target'][h]
    assert not np.intersect1d(t['target'][tr],y).size
    u=saved(tag)[0]
    v=read('window_fold',tag,tr,h,ids)
    a=base(rows,ids,u,v)
    parent=get(EXP/f'local_kernel_{tag}.json')
    assert digest(a)==parent['base'] and digest(ids)==parent['candidates']
    z,proof=build(ctx,t,tr,rows,ids,emit)
    order=np.random.default_rng(71808).permutation(len(y))
    ranks={}
    summary={}
    truth=ids==y[:,None]
    kept=truth.any(1)
    reference=get(EXP/f'reference_density_{tag}.json')
    assert proof==reference['structure']
    for k,e in zip(MODES,select(z),strict=True):
        guard()
        b=a if e is None else np.concatenate((a,e),axis=2)
        pred,info=cross_save(standard(b)[order],ids[order],y[order],R/key,k)
        pred=pred[np.argsort(order)]
        assert np.isfinite(pred).all()
        nll=logsumexp(pred[kept],axis=1)-pred[truth]
        ranks[k]=np.take_along_axis(ids,np.argsort(-pred,axis=1,kind='stable')[:,:10],1)
        hits=r10(ranks[k],y)
        if k=='text':assert hits==parent['counts']['text'] and info==parent['models']['text']
        if k in ('plain','leaf'):
            exact=reference['arms']['plain' if k=='plain' else 'category']
            assert hits==exact['hits'] and info==exact['models'] and digest(pred)==exact['score']
        summary[k]=dict(hits=hits,nll=float(nll.mean()),width=b.shape[2],models=info,score=digest(pred))
        emit('fold',tag,k,hits,round(float(nll.mean()),6))
    for k in MODES:
        for m in ('text','plain','leaf','random','global','siblings'):summary[k]['vs_'+m]=paired(ranks[k],ranks[m],y)
    save(dest,dict(n=len(y),kept=int(kept.sum()),source=origin(),structure=proof,fit=digest(tr),held=digest(h),
       tag=tag,parent=sha(EXP/f'reference_density_{tag}.json'),signals=digest(z),arms=summary))
    emit('DONE',len(summary))

if __name__=='__main__':
    training_only();restrict()
    test()
    if sys.argv[1:]!=['test']:
        assert 1<=len(sys.argv[1:])<=4 and all(k in ('0','1','2','3') for k in sys.argv[1:])
        with threadpool_limits(limits=1,user_api='blas'):
            ctx=context()
            for tag in sys.argv[1:]:fold(ctx,tag)
