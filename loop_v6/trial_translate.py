"""Smoothed lexical conditional model fitted only on other-fold pairs."""
import ctypes as ct
from safe import *
from tree_seven import start
from feature import get as matrix
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix
import trial_joint
KEY='trial_translate'
SOURCES=trial_joint.SOURCES+['https://arxiv.org/abs/2102.06815']
HYPOTHESIS='Can learned indirect lexical links contribute after separating exact matches and corpus frequency?'
lib=ct.CDLL(str(ROOT/'translation.so'))
for f,k in [(lib.expectation,10),(lib.score_pairs,11)]:
    f.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*k
    f.restype=None

def ptr(*args):
    for a in args:
        assert a.dtype in (np.int32,np.float32) and a.flags.c_contiguous
    return [a.ctypes.data for a in args]
def arrays(x):
    assert x.dtype==np.float32 and x.indptr.dtype==x.indices.dtype==np.int32
    assert x.has_canonical_format and x.data.min()>0
    return [x.indptr,x.indices,x.data]

def em(q,d,bg,same,iterations):
    assert q.shape[0]==d.shape[0] and len(bg)==len(same)==q.shape[1]
    assert np.all(bg>0) and abs(bg.sum()-1)<1e-5
    assert same.min()>=-1 and same.max()<d.shape[1] and same.dtype==np.int32
    u=q.T.tocsr()
    v,m=q.shape[1],d.shape[1]
    t=np.broadcast_to(bg[:,None],(v,m)).copy(order='C')
    zero=np.where(same>=0)[0]
    def clear(a):a[zero,same[zero]]=0
    clear(t)
    t/=t.sum(0,dtype='float64')
    args=ptr(*arrays(u),*arrays(d),bg)
    for _ in range(iterations):
        guard()
        a=np.zeros_like(t)
        lib.expectation(v,m,*args,*ptr(t,a,same))
        # Dirichlet shrinkage suppresses associations supported by only one product.
        a+=35*bg[:,None]
        clear(a)
        a/=a.sum(0,dtype='float64')
        t=a
    assert (t[zero,same[zero]]==0).all() and np.isfinite(t).all()
    assert np.allclose(t.sum(0,dtype='float64'),1.)
    return t

def score(q,d,bg,t,same,ids):
    v,m=t.shape
    assert (q.shape[1],d.shape[1])==(v,m)
    assert len(bg)==len(same)==v and ids.shape==(q.shape[0],200)
    assert ids.min()>=0 and ids.max()<d.shape[0]
    ids=np.ascontiguousarray(ids,dtype='int32')
    out=np.zeros((*ids.shape,8),dtype=np.float32)
    lib.score_pairs(len(ids),m,*ptr(*arrays(q),*arrays(d),bg,t,same,ids,out))
    assert np.isfinite(out).all()
    return out

def test():
    q=np.array([[1,2,0,1],[2,3,1,0],[0,1,2,3]],np.float32)
    d=np.array([[.2,.8,0],[.9,.1,0],[0,.1,.9]],np.float32)
    bg=q.sum(0)/q.sum()
    same=np.array([0,1,2,-1],np.int32)
    z=np.eye(4,3,dtype=np.float32)
    truth=bg[:,None]*(1-z)
    truth/=truth.sum(0)
    for _ in range(3):
        den=.54*bg+.30*d@truth.T+.16*d@z.T
        truth=(.30*truth*((q/den).T@d)+35*bg[:,None])*(1-z)
        truth/=truth.sum(0)
    a,b=csr_matrix(q),csr_matrix(d)
    t=em(a,b,bg,same,3)
    assert np.allclose(truth,t,rtol=2e-6)
    out=score(a,b,bg,t,same,np.tile(np.arange(200)%3,(3,1)))
    ratio=np.log(.54+(.30*d@t.T+.16*d@z.T)/bg)
    assert np.allclose(out[:,:3,0],q@ratio.T,atol=2e-6)
    assert np.allclose(out[:,:3,2],q@np.log(.70+.30*(d@t.T)/bg).T,atol=2e-6)
    print('translation synthetic OK',flush=True)

def prepare():
    test()
    joint=trial_joint.prepare()
    raw,docs=joint[0]
    d=normalize(.58*normalize(docs[1],norm='l1')+.42*normalize(docs[0],norm='l1'),norm='l1')
    return joint,raw,d

def features(ctx,tr,fit,rows,ids):
    joint,raw,docs=ctx
    assert len(fit) in (12000,16000) and not np.intersect1d(tr['idx'][fit],rows).size
    x=trial_joint.features(joint,tr,fit,rows,ids)
    qraw=raw[tr['idx'][fit]]
    targets=tr['target'][fit]
    qi=np.where(qraw.getnnz(axis=0)>=10)[0]
    di=np.where(docs[targets].getnnz(axis=0)>=10)[0]
    mapping=np.full(docs.shape[1],-1,dtype=np.int32)
    mapping[di]=np.arange(len(di))
    same=mapping[qi]
    q=qraw[:,qi].tocsr()
    d=normalize(docs[:,di],norm='l1').tocsr()
    d.sort_indices()
    bg=np.asarray(q.sum(0)).ravel()
    bg/=bg.sum()
    t=em(q,d[targets],bg,same,5)
    guard()
    s=score(raw[rows][:,qi].tocsr(),d,bg,t,same,ids)
    z=(s-s.mean(1,keepdims=True))/(.10+s.std(1,keepdims=True))
    return np.concatenate([x,s,z],axis=-1)
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:start(sys.modules[__name__])
