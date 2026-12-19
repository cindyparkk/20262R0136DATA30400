"""Leave one candidate out. Infer its score from the other 199 via a catalog kernel."""
from safe import *
from stack_folds import digest,parts,read
from nested_adapter import saved
from feature import get as sparse,pair
from selected_counts import standard
from prob_compare import stats,cross
from evaluate import paired
from threadpoolctl import threadpool_limits
from scipy import linalg
from sklearn.preprocessing import normalize
import scipy.sparse as sp

KEY='local_kernel'
RIDGE=.5
PAPERS=['https://arxiv.org/abs/2208.08942',
        'https://ieeexplore.ieee.org/ielx7/6287639/6514899/10411898.pdf']
def source():
    return {k:sha(ROOT/(k+'.py')) for k in (KEY,'stack_folds','nested_adapter','prob_compare','selected_counts')}

def context():
    guard()
    q=sparse('q')
    d=normalize(.55*sparse('doc')+.40*sparse('title')+.05*sparse('features')).astype('float64')
    assert d.shape[0]==50000 and d.shape[1]==q.shape[1] and d.min()>=0
    d.sort_indices()
    return q,d

def graphs(x,terms):
    # Reindex only the vocabulary in this panel. Remove review words without rescaling.
    uniq,ind=np.unique(x.indices,return_inverse=True)
    z=sp.csr_matrix((x.data,ind.ravel().astype('i4'),x.indptr),shape=(x.shape[0],len(uniq)))
    full=(z@z.T).toarray()
    shared=np.isin(uniq,terms,assume_unique=True)
    p=z[:,shared]
    reduced=full-(p@p.T).toarray()
    return full,reduced

def ridge(g):
    # Remove the unpenalized intercept from the inverse Gram matrix. The diagonal
    # formula eliminates each row's own score exactly, including its centering effect.
    a=g.copy(order='F')
    a.flat[::len(g)+1]+=RIDGE
    c,info=linalg.lapack.dpotrf(a,lower=True,overwrite_a=1,clean=0)
    assert info==0
    t,info=linalg.lapack.dpotri(c,lower=True,overwrite_c=1)
    assert info==0
    t=np.tril(t)+np.tril(t,-1).T
    h=t.sum(1)
    t-=h[:,None]*h[None,:]/h.sum()
    w=t/(-t.diagonal()[:,None])
    np.fill_diagonal(w,0.)
    assert np.max(np.abs(w.sum(1)-1.))<1.e-8
    return w

def fields(w,s):
    # Score predictions and uncertainty use no labels or within-panel ranks.
    m=w@s
    a=np.maximum(w,0.)
    a/=a.sum(1,keepdims=True)
    avg=a@s
    sd=np.sqrt(np.maximum(a@(s*s)-avg**2,0.))
    return np.column_stack((m,avg,sd,np.sum(w*w,axis=1),np.max(w,axis=1)))

def evidence(ctx,rows,ids,scores,tag):
    guard()
    check(ids)
    assert ids.shape==(len(rows),200) and scores.shape==(*ids.shape,4)
    q,d=ctx
    rng=np.random.default_rng(18027+(4 if tag=='valid' else int(tag)))
    out=np.empty((3,*ids.shape,14),'f4')
    for i,c in enumerate(ids):
        if i%128==0:guard()
        if i%1000==0:print(KEY,'panel',tag,i,flush=True)
        r=rows[i]
        allterms,removed=graphs(d[c],q.indices[q.indptr[r]:q.indptr[r+1]])
        a,b=ridge(allterms),ridge(removed)
        p=rng.permutation(len(c))
        s=scores[i].astype('f8')
        for j,w in enumerate([a,b,b[p][:,p]]):
            out[j,i]=fields(w,s)
    assert np.isfinite(out).all() and not np.array_equal(out[0],out[1])
    return out

def base(rows,ids,u,v):
    raw=[pair(sparse('q'),sparse(k),np.ascontiguousarray(rows,dtype='i4'),np.ascontiguousarray(ids,dtype='i4'))[:,:,0]
         for k in ('doc','title')]
    return np.stack([u,v,*raw],axis=2)

def test():
    guard()
    rng=np.random.default_rng(73123)
    x=normalize(rng.binomial(1,.20,(13,25)).astype('f8'))
    x[0]=0.
    x[2]=x[1]
    y=rng.normal(size=(13,4))
    t=np.array([2,4,6,8])
    g,h=graphs(sp.csr_matrix(x),t)
    assert np.allclose(g,x@x.T)
    x[:,t]=0
    assert np.allclose(h,x@x.T)
    p=rng.permutation(len(x))
    w=ridge(h)
    assert np.allclose(w[p][:,p],ridge(h[p][:,p]))
    m=fields(w,y)
    assert np.allclose(m,fields(ridge(h+11.),y))
    for i in range(len(y)):
        other=np.arange(len(y))!=i
        a=x[other];b=y[other]
        avg=a.mean(0);mu=b.mean(0)
        a=a-avg
        beta=np.linalg.solve(a.T@a+RIDGE*np.eye(a.shape[1]),a.T@(b-mu))
        assert np.allclose(m[i,:4],(x[i]-avg)@beta+mu)
        edit=y.copy()
        edit[i]+=512.
        assert np.array_equal(m[i],fields(w,edit)[i])
    assert np.allclose(ridge(np.zeros_like(h)),(1.-np.eye(len(y)))/(len(y)-1))
    print(KEY,'explicit refits, self score exclusion, permutations, ties, masking PASS',flush=True)

def fold(ctx,tag):
    guard()
    t=meta('train')
    tr,h,ids=parts(tag)
    rows=t['idx'][h]
    assert not np.intersect1d(t['target'][tr],t['target'][h]).size
    a,r=saved(tag)
    assert r['split']['candidates']==digest(ids) and r['split']['held']==digest(h)
    v=read('window_fold',tag,tr,h,ids)
    x=base(rows,ids,a,v)
    y=t['target'][h]
    count={};rank={};models={}
    with threadpool_limits(1,user_api='blas'):
        z=evidence(ctx,rows,ids,x,tag)
        perm=np.random.default_rng(71808).permutation(len(y))
        for name,j in [('text',None),('shuffled',2),('full',0),('masked',1)]:
            guard()
            design=x if j is None else np.concatenate((x,z[j]),2)
            pred,models[name]=cross(standard(design)[perm],ids[perm],y[perm])
            count[name],rank[name]=stats(pred[np.argsort(perm)],ids,y)
            print(KEY,'score',tag,name,count[name],flush=True)
    obj=dict(n=len(y),pairs=ids.size,source=source(),papers=PAPERS,tag=tag,fit=digest(tr),held=digest(h),
             inputs=[sha(EXP/(k+'_'+tag+'.json')) for k in ('nested_adapter','window_fold')],
             candidates=digest(ids),base=digest(x),extra=digest(z),counts=count,ridge=RIDGE,models=models,
             vs_text={k:paired(v,rank['text'],y) for k,v in rank.items()},
             vs_shuffle=paired(rank['masked'],rank['shuffled'],y),vs_full=paired(rank['masked'],rank['full'],y))
    path=EXP/(KEY+'_'+tag+'.json')
    if path.exists():assert get(path)==obj
    else:save(path,obj)

if __name__=='__main__':
    from aligned_audit import restrict
    restrict()
    test()
    if sys.argv[1:]!=['test']:
        assert sys.argv[1:] and all(k in ('0','1','2','3') for k in sys.argv[1:])
        ctx=context()
        for tag in sys.argv[1:]:fold(ctx,tag)
        print(KEY,'DONE',len(sys.argv)-1,flush=True)
