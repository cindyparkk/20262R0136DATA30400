"""Correlation projections on two separate training-only neighborhoods.
A candidate product never participates as a landmark or a pair in its own projection.
"""
from safe import *
from feature import get as sparse
from scipy import linalg
from sklearn.preprocessing import normalize
from nested import digest

LANDMARKS=768
NDIM=256

def mapping(x,y,dim):
    # Input columns are centered. Stabilize each within-view covariance by its mean diagonal.
    def decorrelate(z):
        s=z.T@z
        ridge=.6*np.trace(s)/len(s)
        assert ridge>0
        s.flat[::len(s)+1]+=ridge
        return linalg.cholesky(s,lower=True)
    a=decorrelate(x);b=decorrelate(y)
    w=linalg.solve_triangular(a,x.T@y,lower=True)
    w=linalg.solve_triangular(b,w.T,lower=True).T
    u,r,v=linalg.svd(w,full_matrices=False)
    assert r.min()>=0 and r.max()<=1.0001
    return (linalg.solve_triangular(a.T,u[:,:dim]),
            linalg.solve_triangular(b.T,v[:dim].T),r[:dim])

def shrink(x,labels):
    n=int(labels.max()+1)
    count=np.bincount(labels,minlength=n)
    mu=np.zeros((n,x.shape[1]),x.dtype)
    np.add.at(mu,labels,x)
    mu/=np.maximum(1,count[:,None])
    return x-mu[labels]

def embed(x,y,q,d,category,within,dim=NDIM):
    xm=x.mean(0);ym=y.mean(0)
    x=x-xm;y=y-ym
    if within:
        # Remove class means in training covariances only. No inference label is needed.
        x=shrink(x,category)
        y=shrink(y,category)
    a,b,r=mapping(x,y,dim)
    return (q-xm)@a,(d-ym)@b,r

def panels(q,d,r,ii,jj,ntrain):
    # Angular and dot-product similarity in paired directions.
    out=[]
    for power in (1,3):
        u=q*r**power
        v=d*r**power
        length=np.sum(r**(2*power))/ntrain
        assert length>0
        dot=np.empty(len(ii),np.float32)
        for pos in range(0,len(ii),4096):
            sl=slice(pos,pos+4096)
            dot[sl]=np.einsum('ij,ij->i',u[ii[sl]],v[jj[sl]])
        norms=np.linalg.norm(u,axis=1)[ii]*np.linalg.norm(v,axis=1)[jj]
        cosine=dot/norms.clip(1.e-10)
        assert np.abs(cosine).max()<1.0001
        out.extend([cosine,dot/length])
    return np.column_stack(out)

def context():
    guard()
    q=sparse('q')
    # Description, name and feature scores use the same token basis.
    d=normalize(.55*sparse('doc')+.40*sparse('title')+.05*sparse('features'))
    assert q.shape[1]==d.shape[1] and len(d.indptr)==50001
    part=np.random.default_rng(8191).permutation(50000)%3
    return q,d,part

def build(ctx,t,fit,rows,cand,emit=None):
    guard()
    assert len(fit) in (12000,16000)
    check(cand)
    assert cand.shape==(len(rows),200)
    q,d,group=ctx
    train=t['idx'][fit]
    assert not np.intersect1d(rows,train).size
    prod=t['target'][fit]
    out=np.zeros((*cand.shape,8),np.float32)
    count=np.zeros(cand.shape,np.uint8)
    proof=[]
    for fold in range(3):
        guard()
        use=np.flatnonzero(group[prod]!=fold)
        rows_fit=np.random.default_rng(15130+fold).permutation(use)
        landmarks,trainpairs=rows_fit[:LANDMARKS],rows_fit[LANDMARKS:]
        assert not np.intersect1d(landmarks,trainpairs).size
        assert len(trainpairs)>6000
        i,j=np.nonzero(group[cand]==fold)
        target,back=np.unique(cand[i,j],return_inverse=True)
        assert not np.intersect1d(target,prod[rows_fit]).size
        count[i,j]+=1
        proof.append(dict(fold=fold,anchors=digest(train[landmarks]),fit=digest(train[trainpairs]),
                          pairs=len(i),used=len(trainpairs)))
        def basis(mat,pop,required):
            m=mat[pop[landmarks]].T.tocsr()
            a=(mat[pop[trainpairs]]@m).toarray()
            b=(mat[required]@m).toarray()
            return np.ascontiguousarray(a),np.ascontiguousarray(b)
        x,qh=basis(q,train,rows)
        y,dh=basis(d,prod,target)
        cat=t['category'][fit[trainpairs]]
        for v in (0,1):
            guard()
            qe,de,r=embed(x,y,qh,dh,cat,v)
            out[i,j,4*v:4*v+4]=panels(qe,de,r,i,back,len(trainpairs))
        if emit:emit('part',fold,len(trainpairs),len(i))
    assert np.all(count==1)
    ordered=np.sort(out.astype('float64'),axis=1)
    z=(out-ordered.mean(1,keepdims=True))/(.001+ordered.std(1,keepdims=True))
    gap=out-ordered[:,[-10]]
    a=np.concatenate([out,z,gap],axis=2).astype('float32')
    assert a.shape==(*cand.shape,24) and np.isfinite(a).all()
    return a,proof

def synthetic():
    rng=np.random.default_rng(189)
    x=rng.normal(size=(450,25))
    y=x@rng.normal(size=(25,19))+rng.normal(size=(450,19))
    x-=x.mean(0);y-=y.mean(0)
    u,v,r=mapping(x,y,15)
    def reg(z):
        a=z.T@z
        return a+.6*np.eye(len(a))*np.trace(a)/len(a)
    for p,z in [(u,x),(v,y)]:assert np.allclose(p.T@reg(z)@p,np.eye(15))
    assert np.allclose((x@u).T@(y@v),np.diag(r))
    labels=rng.integers(0,14,len(x))
    centered=shrink(x,labels)
    assert np.allclose(centered,np.stack([x[j]-x[labels==k].mean(0) for j,k in enumerate(labels)]))
    q,d,s=embed(x,y,x[:64],y[:64],labels,True,15)
    i,j=np.indices((64,64)).reshape(2,-1)
    z=panels(q,d,s,i,j,len(x))
    assert np.allclose(z[:,0],(normalize(q*s)@normalize(d*s).T).ravel(),atol=2.e-6)
    assert np.allclose(z[:,2],(normalize(q*s**3)@normalize(d*s**3).T).ravel(),atol=2.e-6)
    print('paired_space synthetic whitening, cross-covariance, residuals and cosine PASS',flush=True)

def test():
    guard()
    synthetic()
    t=meta('train')
    f=np.load(V1/'cache/folds.npy')
    ix=np.flatnonzero(f==0)
    rows=t['idx'][ix]
    fit=np.flatnonzero(f!=0)
    cand=np.load(V1/'cache/fold0_cand.npy')
    def emit(*a):print('paired_space',*a,flush=True)
    x,proof=build(context(),t,fit,rows,cand,emit)
    # Fit and diagnostic are disjoint. Use training fold 0 only for the diagnostic.
    same=cand==t['target'][ix,None]
    included=same.any(1)
    counts=[]
    for a in [0,2,4,6]:
        rank=np.argsort(-x[:,:,a],axis=1,kind='stable')
        gold=np.take_along_axis(same,rank,1)
        counts.append([int(gold[:,:j].sum()) for j in [1,10,50,200]])
    assert all(c[-1]==included.sum() for c in counts)
    stamp=dict(n=len(rows),dim=NDIM,landmarks=LANDMARKS,proof=proof,source=sha(Path(__file__)),
               metrics=counts,candidate_hash=digest(cand),fit=digest(fit),overlap=0)
    p=EXP/'paired_space.json'
    if p.exists():assert get(p)==stamp
    else:save(p,stamp)
    emit('PASS',counts)

if __name__=='__main__':test()
