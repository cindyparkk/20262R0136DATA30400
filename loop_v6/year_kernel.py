"""Compare ordered review-year sets with catalog predictions. Only years, never dates or users."""
from safe import *
import trial_period as old
from trial_calendar import style
from stack_folds import parts,read,digest
from lexical_map import rotation
from prob_compare import cross,stats
from selected_counts import standard
from evaluate import paired
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.preprocessing import normalize
from scipy import linalg,sparse
from threadpoolctl import threadpool_limits

KEY='year_kernel'
PAPERS=['https://icml.cc/2012/papers/898.pdf','https://proceedings.mlr.press/v9/sugiyama10a.html']

def embed(year):
    # Symmetric in reviews. All five values are used jointly (including ties).
    y=np.sort(year.astype(np.float64),axis=1)-2019
    assert y.shape[1]==5 and np.isfinite(y).all()
    r=np.column_stack([y.mean(1),y[:,0],y[:,2],y[:,-1],np.ptp(y,axis=1)])
    w=np.random.default_rng(18732).normal(size=(5,48))/np.sqrt(5)
    a=y@w
    b=a/2.5
    return np.column_stack([r,r*r,np.cos(a),np.sin(a),np.cos(b),np.sin(b)]).astype('f4')

def catalog(x):
    guard()
    raw=get(BASE/'data/catalog.json')
    # Only catalog fields, with case preserved. Do not use any keys or identifiers.
    seq=(' '.join([item['store'],item['title'],item['features'][:260],item['description'][:260]]) for item in raw)
    h=HashingVectorizer(analyzer='char',ngram_range=(4,4),alternate_sign=False,dtype=np.float32,
                        n_features=2**19,lowercase=False,norm=None,binary=True)
    c=TfidfTransformer().fit_transform(h.transform(seq))
    del raw
    s=np.log1p(style())
    s=normalize(np.clip((s-s.mean(0))/(s.std(0)+.05),-3.,3.))
    a=normalize(sparse.hstack((x,.94*c,.62*sparse.csr_matrix(s)),format='csr',dtype=np.float32))
    assert a.shape[0]==50000
    return a

def kernel(x,y):
    k=(x@y.T).toarray(order='C')
    return k*(.65+.35*k)

def solve(k,b):
    k=k.copy(order='F')
    k.flat[::len(k)+1]+=.65
    center=b.mean(0)
    f=linalg.cho_factor(k,lower=True,overwrite_a=True,check_finite=False)
    a=linalg.cho_solve(f,b-center,check_finite=False)
    assert np.isfinite(a).all()
    return a,center

def evidence(pred,obs,i,j):
    # Aggregate similarity to one joint set, not a product of marginal likelihoods.
    z=[]
    for pos in range(0,len(i),8192):
        sl=slice(pos,pos+8192)
        p=pred[j[sl]]
        q=obs[i[sl]]
        delta=p[:,:5]-q[:,:5]
        v=np.maximum(.25,p[:,5:10]-p[:,:5]**2)
        cols=[np.abs(delta[:,0]),np.abs(delta[:,4]),np.abs(delta[:,1:4]).mean(1),
              ((delta**2/v)+np.log(v)).mean(1)]
        for a in (10,106):
            u=p[:,a:a+96]
            r=q[:,a:a+96]
            sim=(u*r).mean(1)*2
            sz=(u*u).mean(1)*2
            cols.extend((sim,sz,2*sim-sz))
        z.append(np.column_stack(cols))
    o=np.concatenate(z)
    assert o.shape==(len(i),10) and np.isfinite(o).all()
    return o

def test():
    rng=np.random.default_rng(5012)
    x=normalize(rng.normal(size=(53,16)))
    years=rng.integers(2006,2024,size=(53,5))
    y=embed(years)
    assert np.array_equal(y,embed(years[:,rng.permutation(5)]))
    assert y.shape==(53,202) and np.allclose((y[:,10:106]**2).sum(1),48)
    k=kernel(sparse.csr_matrix(x),sparse.csr_matrix(x))
    a,b=solve(k,y.astype(np.float64))
    assert np.allclose((k+.65*np.eye(len(y)))@a+b,y,atol=1.e-8)
    ii,jj=np.indices((53,53)).reshape(2,-1)
    f=evidence(y,y,ii,jj)
    for col in (4,7):
        assert np.allclose(f[ii==jj,col],1.) and f[:,col].max()<1.00001
    p=rng.permutation(len(ii))
    assert np.array_equal(f[p],evidence(y,y,ii[p],jj[p]))
    print(KEY,'order invariant, normalized embeddings, regression and alignment PASS',flush=True)

def context(train_only=True):
    guard()
    x,year,part=old.prepare()
    t=meta('train')
    if train_only:year[np.setdiff1d(np.arange(len(year)),t['idx'])]=np.nan
    d=catalog(x)
    # Cache only catalog-to-training similarities in RAM, independent of review data.
    fit=t['target']
    assert len(fit)==len(np.unique(fit))==16000
    k=np.empty((50000,16000),np.float32)
    for l in range(0,50000,1000):
        guard()
        k[l:l+1000]=kernel(d[l:l+1000],d[fit])
        if l%10000==0:print(KEY,'catalog',l,flush=True)
    assert np.isfinite(k).all() and np.allclose(k[fit,np.arange(len(fit))],1.,atol=.0002)
    return (x,year,part),k

def panel(ctx,t,tr,rows,ids):
    guard()
    (_,year,part),mat=ctx
    check(ids)
    assert not np.intersect1d(t['idx'][tr],rows).size
    assert len(tr) in (12000,16000) and ids.shape==(len(rows),200)
    q=embed(year[rows])
    out=np.empty((*ids.shape,2,10),'f4')
    count=np.zeros(ids.shape,'u1')
    proofs=[]
    for fold in range(4):
        guard()
        use=tr[part[t['target'][tr]]!=fold]
        products=t['target'][use]
        i,j=np.nonzero(part[ids]==fold)
        cand,inv=np.unique(ids[i,j],return_inverse=True)
        assert not np.intersect1d(products,cand).size and len(use)>.7*len(tr)
        p=rotation(t['category'][use],4172+fold)
        y=embed(year[t['idx'][use]])
        k=mat[np.ix_(products,use)]
        assert np.allclose(k,k.T,atol=1.e-5)
        a,b=solve(k,np.column_stack([y,y[p]]))
        del k
        pred=np.empty((len(cand),a.shape[-1]),a.dtype)
        for pos in range(0,len(cand),1024):
            guard()
            block=slice(pos,pos+1024)
            pred[block]=mat[np.ix_(cand[block],use)]@a+b
        for n,est in enumerate(np.split(pred,2,axis=1)):
            out[i,j,n]=evidence(est,q,i,inv.ravel())
        count[i,j]+=1
        proofs.append(dict(n=len(use),input=digest(use),items=len(cand),overlap=0,moved=int((p!=np.arange(len(p))).sum())))
        print(KEY,'partition',fold,len(use),len(i),flush=True)
    assert np.isfinite(out).all() and (count==1).all()
    return out,proofs

def probe(ctx,tag):
    t=meta('train')
    tr,h,ids=parts(tag)
    assert not np.intersect1d(t['target'][tr],t['target'][h]).size
    initial=[read(k,tag,tr,h,ids) for k in ('strict','window_fold')]
    from feature import pair,get as matrix
    raw=[pair(matrix('q'),matrix(k),np.ascontiguousarray(t['idx'][h],dtype='i4'),np.ascontiguousarray(ids,dtype='i4'))[:,:,0]
         for k in ('doc','title')]
    base=np.stack(initial+raw,axis=2)
    rows=t['idx'][h]
    with threadpool_limits(4,user_api='blas'):
        prior=old.features(ctx[0],t,tr,rows,ids)
        z,proof=panel(ctx,t,tr,rows,ids)
    perm=np.random.default_rng(71808).permutation(len(rows))
    y=t['target'][h]
    models={};counts={};ranks={}
    # All baseline features are shared across the two expanded arms.
    fixed=np.concatenate([base,prior[:,:,[2,5,8,11,12,15,16]]],axis=2)
    with threadpool_limits(1,user_api='blas'):
        for key,v in [('text',base),('old',fixed),('shuffled',np.concatenate([fixed,z[:,:,1]],2)),
                      ('joint',np.concatenate([fixed,z[:,:,0]],2))]:
            guard()
            pred,models[key]=cross(standard(v)[perm],ids[perm],y[perm])
            counts[key],ranks[key]=stats(pred[np.argsort(perm)],ids,y)
            print(KEY,'score',tag,key,counts[key],flush=True)
    obs=ids==y[:,None]
    ages={'original':float(np.mean(prior[:,:,2][obs])),'joint':float(np.mean(z[:,:,0,0][obs])),
          'shuffled':float(np.mean(z[:,:,1,0][obs]))}
    stamp=dict(tag=tag,papers=PAPERS,n=len(h),pairs=ids.size,fit=digest(tr),held=digest(h),candidates=digest(ids),
         source={s:sha(ROOT/(s+'.py')) for s in (KEY,'trial_period','trial_calendar','lexical_map','prob_compare','stack_folds')},
         partitions=proof,base=digest(base),old=digest(prior),extra=digest(z),models=models,covered=int(obs.sum()),
         counts=counts,mae=ages,changes={k:paired(r,ranks['old'],y) for k,r in ranks.items()},
         vs_shuffle=paired(ranks['joint'],ranks['shuffled'],y))
    dest=EXP/f'{KEY}_{tag}.json'
    if dest.exists():assert get(dest)==stamp
    else:save(dest,stamp)
    print(KEY,'DONE',tag,counts,flush=True)

if __name__=='__main__':
    guard()
    test()
    if sys.argv[1:]!=['test']:
        from aligned_audit import restrict
        restrict()
        assert sys.argv[1:] and all(s in '0123' and len(s)==1 for s in sys.argv[1:])
        ctx=context()
        for tag in sys.argv[1:]:probe(ctx,tag)
