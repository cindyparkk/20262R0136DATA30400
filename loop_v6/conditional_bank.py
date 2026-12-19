"""Does a high match score for a product simply reflect its generic appeal?

For each item, predict its four scores in a query from its scores in other
queries using a regularized kernel smoother. No target or assignment is used.
"""
from safe import *
import scipy.sparse as sp
from local_kernel import (base,saved,read,parts,digest,paired,cross,source,
                          threadpool_limits,sparse,normalize)
from complement_audit import stats
from aligned_audit import restrict
from wide_groups import training_only

KEY='conditional_bank'
MODES=('flat','shuffled','text','pool','mixed')
PAPERS=['https://arxiv.org/abs/2112.12777','https://ieeexplore.ieee.org/ielx7/6287639/6514899/10411898.pdf']
def sources():
    return dict(code=sha(Path(__file__)),kernel=source(),papers=PAPERS,
                audit=sha(ROOT/'complement_audit.py'),group=sha(ROOT/'trial_hub.py'))

def standard(a):
    a=a.astype('f8')
    return ((a-a.mean(1,keepdims=True))/a.std(1,keepdims=True).clip(.001)).clip(-6.,6.)

def grams(x,ids,seed):
    check(ids)
    n,k=ids.shape
    q=normalize(x.astype('f8'))
    text=(q@q.T).toarray()
    pool=sp.csr_matrix((np.full(ids.size,k**(-.5)),ids.ravel(),np.arange(n+1)*k),
                       shape=(n,50000),dtype='f8')
    common=(pool@pool.T).toarray()
    assert np.allclose(common.diagonal(),1.) and text.min()>=0. and text.max()<=1.00001
    mixed=.5*(text+common)
    p=np.random.default_rng(seed).permutation(n)
    return (np.zeros_like(text),mixed[p][:,p],text,common,mixed)

def loo(g):
    # Penalized intercept and Gram noise. The diagonal reduction removes
    # the current query from its own fit, even for a singleton product.
    m=g+.30
    i=np.arange(m.shape[-1])
    m[...,i,i]+=.5
    inv=np.linalg.inv(m)
    diag=inv[...,i,i]
    w=-inv/diag[...,None]
    w[...,i,i]=0.
    return w

def bank(ids,x,matrices):
    guard()
    check(ids)
    assert x.shape==(*ids.shape,4)
    n,k=ids.shape
    count=np.bincount(ids.ravel(),minlength=50000)
    sort=np.argsort(ids.ravel(),kind='stable')
    start=count.cumsum()-count
    z=standard(x).reshape(-1,4)
    moments=np.column_stack([z,z*z])
    out=np.zeros((len(matrices),ids.size,10),'f4')
    # Group by number of queries that retrieved the same item. Index labels
    # are used only for gathering observations, never as model inputs.
    for size in np.unique(count[count>1]):
        if size%16==0:guard()
        loc=sort[start[count==size,None]+np.arange(size)]
        assert (ids.ravel()[loc]==ids.ravel()[loc[:,:1]]).all()
        rows=loc//k
        v=moments[loc]
        for a,matrix in enumerate(matrices):
            g=matrix[rows[:,:,None],rows[:,None,:]]
            w=loo(g)
            out[a,loc,:8]=w@v
            out[a,loc,8]=w.sum(-1)
            out[a,loc,9]=(w*w).sum(-1)
    assert np.isfinite(out).all()
    return out.reshape(len(matrices),n,k,10)

def build(q,ids,x,tag):
    guard()
    if tag=='valid':
        assert len(ids)==2000
        order=np.arange(2000)
    else:
        assert len(ids)==4000 and tag in ('0','1','2','3')
        order=np.random.default_rng(730+int(tag)).permutation(len(ids))
    out=np.empty((len(MODES),*ids.shape,10),'f4')
    for i,ix in enumerate(order.reshape(-1,2000)):
        guard()
        out[:,ix]=bank(ids[ix],x[ix],grams(q[ix],ids[ix],30307+i))
    return out,order

def fold(tag):
    guard()
    t=meta('train')
    fit,h,ids=parts(tag)
    rows=t['idx'][h]
    y=t['target'][h]
    assert not np.intersect1d(t['target'][fit],y).size
    x=base(rows,ids,saved(tag)[0],read('window_fold',tag,fit,h,ids))
    ref=get(EXP/f'local_kernel_{tag}.json')
    assert ref['base']==digest(x) and ref['candidates']==digest(ids)
    assert ref['source']==source() and ref['held']==digest(h)
    extra,order=build(sparse('q')[rows],ids,x,tag)
    proof=dict(panel=digest(ids),data=digest(x),groups=digest(order),held=digest(h),fit=digest(fit),
               signals=[digest(m) for m in extra])
    assert len(set(proof['signals']))==len(MODES)
    result={};ranks={}
    for i,mode in enumerate(('base',*MODES)):
        guard()
        a=standard(x if i==0 else np.concatenate([x,extra[i-1]],axis=2))
        z,models=cross(a[order],ids[order],y[order])
        info,r=stats(z[np.argsort(order)],ids,y)
        ranks[mode]=r
        info.update(models=models,vs_base=paired(r,ranks['base'],y))
        if i:info.update(vs_flat=paired(r,ranks['flat'],y))
        result[mode]=info
        print(KEY,tag,mode,info['hits'],round(info['nll'],6),flush=True)
    guard()
    obj=dict(tag=tag,source=sources(),proof=proof,results=result)
    path=EXP/f'{KEY}_{tag}.json'
    if path.exists():assert get(path)==obj
    else:save(path,obj)

def test():
    guard()
    rng=np.random.default_rng(31313)
    ids=np.stack([rng.choice(81,13,replace=False) for _ in range(40)])
    x=rng.normal(size=(*ids.shape,4))
    q=sp.csr_matrix(rng.random((len(ids),16)))
    mats=grams(q,ids,71)
    a=bank(ids,x,mats)
    z=standard(x)
    for r,c in [(0,0),(10,4),(26,7)]:
        rows,cols=np.where(ids==ids[r,c])
        keep=rows!=r
        rows,cols=rows[keep],cols[keep]
        for j,m in enumerate(mats):
            g=m[rows][:,rows]+.3+.5*np.eye(len(rows))
            u=(m[r,rows]+.3)@np.linalg.solve(g,z[rows,cols])
            assert np.allclose(a[j,r,c,:4],u,atol=1.e-6)
    changed=x.copy()
    changed[0]=rng.normal(size=x[0].shape)
    b=bank(ids,changed,mats)
    assert np.array_equal(a[:,0],b[:,0]) and not np.array_equal(a,b)
    p=rng.permutation(len(ids))
    t=rng.permutation(ids.shape[1])
    names=rng.permutation(81)
    check=bank(names[ids[p][:,t]],x[p][:,t],[m[p][:,p] for m in mats])
    assert np.allclose(a[:,p][:,:,t],check,atol=1.e-6)
    print(KEY,'PASS exact refits, self exclusion, relabeling and order invariance',flush=True)

if __name__=='__main__':
    training_only()
    restrict()
    with threadpool_limits(1,user_api='blas'):
        test()
        if sys.argv[1:]!=['test']:
            assert sys.argv[1:] and all(tag in ('0','1','2','3') for tag in sys.argv[1:])
            for tag in sys.argv[1:]:fold(tag)
            print(KEY,'DONE',len(sys.argv)-1,flush=True)
