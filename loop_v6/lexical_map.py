"""Learn weak residual transformations in a shared vocabulary. Hold out each query and product."""
from safe import *
from paired_space import context,digest
from scipy import linalg
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from prob_compare import cross,stats
from selected_counts import standard
from evaluate import paired
from stack_folds import parts,read
from feature import pair

KEY='lexical_map'
PAPER='https://proceedings.mlr.press/v37/romera-paredes15.html'
RIDGE=1.
def rotation(labels,seed):
    # Re-pair within a training category. Both feature marginals stay fixed.
    rng=np.random.default_rng(seed)
    p=np.arange(len(labels))
    for c in np.unique(labels):
        sub=rng.permutation(np.flatnonzero(labels==c))
        p[sub]=np.roll(sub,1)
    assert np.array_equal(labels[p],labels) and len(np.unique(p))==len(labels)
    return p

def gram(a,b):
    x=(a@b.T).toarray(order='C')
    assert x.shape==(a.shape[0],b.shape[0]) and np.isfinite(x).all()
    return x

def factor(x):
    kernel=gram(x,x)
    kernel.flat[::len(kernel)+1]+=RIDGE
    guard()
    return linalg.cho_factor(kernel,lower=True,overwrite_a=True,check_finite=False)

def solve(f,q):
    guard()
    b=linalg.cho_solve(f,np.ascontiguousarray(q).T,overwrite_b=False,check_finite=False).T
    assert np.isfinite(b).all()
    return np.ascontiguousarray(b)

def selected(a,b,i,j):
    assert a.shape[1]==b.shape[1] and i.shape==j.shape
    result=np.empty(len(i),a.dtype)
    for start in range(0,len(i),384):
        if start%24576==0:guard()
        t=slice(start,start+384)
        result[t]=np.einsum('ij,ij->i',a[i[t]],b[j[t]])
    assert np.isfinite(result).all()
    return result

def compute(q,d,x,y,i,j,perm):
    guard()
    # Training examples are rows of x (reviews) and y (catalog). The identity is the prior.
    qx=gram(q,x)
    qy=gram(q,y)
    dx=gram(d,x)
    dy=gram(d,y)
    fx=factor(x)
    a=solve(fx,qx)
    del fx
    real=selected(a,dy-dx,i,j)
    null=selected(a,np.ascontiguousarray(dy[:,perm])-dx,i,j)
    del a,dx
    fy=factor(y)
    rev=selected(solve(fy,qx-qy),dy,i,j)
    back=selected(solve(fy,qx[:,np.argsort(perm)]-qy),dy,i,j)
    return np.stack((real,rev,null,back),1)

def test():
    guard()
    rng=np.random.default_rng(61)
    x,y,a,b=[normalize(rng.normal(size=(n,28))) for n in [50,50,10,22]]
    i,j=np.indices((len(a),len(b))).reshape(2,-1)
    p=rotation(np.arange(50)%4,238)
    z=compute(*map(csr_matrix,[a,b,x,y]),i,j,p)
    def primal(src,tgt):
        return np.linalg.solve(src.T@src+RIDGE*np.eye(src.shape[1]),src.T@(tgt-src))
    for k,(src,tgt) in enumerate([(x,y),(x,y[p])]):
        forward=a@primal(src,tgt)@b.T
        reverse=b@primal(tgt,src)@a.T
        assert np.allclose(z[:,2*k],forward[i,j],atol=1.e-10)
        assert np.allclose(z[:,2*k+1],reverse[j,i],atol=1.e-10)
    assert not compute(*map(csr_matrix,[a,b,x,x]),i,j,np.arange(len(x))).any()
    print(KEY,'ridge primal and dual, both directions, within-leaf shuffle, identity PASS',flush=True)

def panel(ctx,t,tr,held,ids):
    guard()
    check(ids)
    q,d,partition=ctx
    assert len(tr) in (12000,16000) and ids.shape==(len(held),200)
    fit=t['idx'][tr]
    items=t['target'][tr]
    assert not np.intersect1d(fit,held).size and len(np.unique(items))==len(tr)
    q=normalize(q[fit.tolist()+held.tolist()].astype('float32'))
    d=normalize(d.astype('float32'))
    h=q[len(fit):]
    assert h.shape[0]==len(held) and h.has_canonical_format and d.has_canonical_format
    base=pair(h,d,np.arange(h.shape[0],dtype='i4'),np.ascontiguousarray(ids,dtype='i4'))[:,:,0]
    out=np.empty((*ids.shape,4),'f4')
    count=np.zeros(ids.shape,'i1')
    logs=[]
    for g in range(3):
        guard()
        use=np.flatnonzero(partition[items]!=g)
        i,j=np.nonzero(partition[ids]==g)
        cand,ind=np.unique(ids[i,j],return_inverse=True)
        ind=ind.ravel()
        assert not np.intersect1d(cand,items[use]).size
        assert len(use)>.58*len(fit)
        p=rotation(t['category'][tr[use]],75317+g)
        assert (p==np.arange(len(p))).sum()<.01*len(p)
        print(KEY,'start',g,len(use),len(i),flush=True)
        out[i,j]=compute(h,d[cand],q[use],d[items[use]],i,ind,p)
        count[i,j]+=1
        logs.append(dict(n=len(use),training=digest(fit[use]),pairs=len(i),moved=int((p!=np.arange(len(p))).sum()),
                         shuffle=digest(p),overlap=0))
        print(KEY,'finished',g,len(i),flush=True)
    assert (count==1).all() and np.isfinite(out).all() and np.isfinite(base).all()
    return base,out,logs

def probe(ctx,tag):
    guard()
    assert tag in ('0','1','2','3')
    t=meta('train')
    tr,h,cand=parts(tag)
    assert not np.intersect1d(t['target'][tr],t['target'][h]).size
    initial=[read(k,tag,tr,h,cand) for k in ('strict','window_fold')]
    with threadpool_limits(4,user_api='blas'):
        prior,z,logs=panel(ctx,t,tr,t['idx'][h],cand)
    held=meta('train')['target'][h]
    raw={'literal':prior,'forward':prior+z[:,:,0],'reverse':prior+z[:,:,1],
         'both':prior+.5*(z[:,:,0]+z[:,:,1]),'null':prior+.5*(z[:,:,2]+z[:,:,3])}
    top={};counts={};proof={}
    for k,v in raw.items():counts[k],top[k]=stats(v,cand,held)
    perm=np.random.default_rng(71808).permutation(len(h))
    with threadpool_limits(1,user_api='blas'):
        for k,cols in [('base',[]),('shuffle',[2,3]),('aligned',[0,1])]:
            guard()
            a=standard(np.stack([*initial,prior,*[z[:,:,j] for j in cols]],axis=2))
            result,proof[k]=cross(a[perm],cand[perm],held[perm])
            counts[k],top[k]=stats(result[np.argsort(perm)],cand,held)
    changes={k:paired(v,top['base' if k in proof else 'literal'],held) for k,v in top.items()}
    deps={k:sha(ROOT/(k+'.py')) for k in (KEY,'paired_space','prob_compare','selected_counts','stack_folds')}
    record=dict(tag=tag,n=len(h),ridge=RIDGE,paper=PAPER,code=deps,folds=logs,held=digest(h),fit=digest(tr),
                pairs=cand.size,candidates=digest(cand),prior=digest(prior),extra=digest(z),perm=digest(perm),
                models=proof,counts=counts,comparisons=changes,vs_shuffle=paired(top['aligned'],top['shuffle'],held),
                parents={k:sha(EXP/f'{k}_{tag}.json') for k in ('strict','window_fold')})
    path=EXP/f'{KEY}_{tag}.json'
    if path.exists():assert get(path)==record
    else:save(path,record)
    print(KEY,'DONE',tag,counts,flush=True)

if __name__=='__main__':
    test()
    if sys.argv[1:]!=['test']:
        from aligned_audit import restrict
        restrict()
        ctx=context()
        for tag in sys.argv[1:]:probe(ctx,tag)
