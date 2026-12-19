"""Hierarchical compatibility of separately predicted category distributions.
Predict every catalog row with a profile that never uses its own category.
"""
from safe import *
from tree_seven import start
from feature import get as matrix, batch_sim
from sklearn.preprocessing import normalize
from scipy.special import softmax
from scipy.sparse import csr_matrix
import trial_joint
KEY='trial_category'
SOURCES=trial_joint.SOURCES+['https://aclanthology.org/C16-1051/',
    'https://nlp.stanford.edu/IR-book/pdf/14vcat.pdf']
HYPOTHESIS='Can cross-fitted product and review category evidence resolve ambiguity at different levels of the hierarchy?'
def prepare():
    guard()
    q=matrix('q')
    d=normalize(matrix('title')+.60*matrix('doc')+.20*matrix('features'))
    paths=get(BASE/'data/train_gold.json')
    t=meta('train')
    names=[tuple(k.strip() for k in paths[i]['category_path'].split('>')) for i in t['idx']]
    del paths
    assert len(set(names))==500
    return trial_joint.prepare(),q,d,names,np.random.default_rng(46296).permutation(50000)%4

def profile(a,b,y):
    membership=csr_matrix((np.ones(len(y),'float32'),(y,np.arange(len(y)))),shape=(500,len(y)))
    assert membership.getnnz(axis=1).min()>0
    return normalize(membership@a),normalize(membership@b)

def predict(x,own,other):
    # Form two centroids per class, one for each view. Penalize correlated evidence
    # shared with similarly worded classes. No per-product labels enter x.
    p=normalize(own+.50*other)
    corr=(p@p.T).toarray().astype('float64')
    reg=np.linalg.solve(corr+1.2*np.eye(500),np.eye(500)).astype('float32')
    out=np.empty((x.shape[0],500),'float32')
    for k in range(0,x.shape[0],1024):
        raw=(x[k:k+1024]@p.T).toarray()
        out[k:k+len(raw)]=raw+1.8*(raw@reg)
    return out

def summarize(q,d,ids):
    iq=q.argmax(1)
    jd=d.argmax(1)
    qmax=q.max(1)
    dmax=d.max(1)
    assert np.allclose(dmax,d[np.arange(len(d)),jd])
    diag=batch_sim(q,d,ids)
    h=batch_sim(np.sqrt(q),np.sqrt(d),ids)
    cos=batch_sim(normalize(q),normalize(d),ids)
    a=d[ids,iq[:,None]]
    b=q[np.arange(len(q))[:,None],jd[ids]]
    return [diag,np.log(.00001+diag),h,cos,a,b,iq[:,None]==jd[ids],
            dmax[ids],a/(dmax[ids]+1.e-6),b/(qmax[:,None]+1.e-6)]

def features(ctx,t,fit,rows,ids):
    guard()
    joint,q,d,names,bucket=ctx
    base=trial_joint.features(joint,t,fit,rows,ids)
    assert not np.intersect1d(t['idx'][fit],rows).size
    labels=t['category'][fit]
    products=t['target'][fit]
    table={int(c):names[i] for i,c in zip(fit,labels)}
    assert len(table)==500 and all(table[c]==names[i] for i,c in zip(fit,labels))
    train=q[t['idx'][fit]]
    p,r=profile(train,d[products],labels)
    qs=predict(q[rows],p,r)
    ds=np.full((50000,500),np.nan,'float32')
    for b in range(4):
        guard()
        keep=bucket[products]!=b
        hold=np.flatnonzero(bucket==b)
        assert not np.intersect1d(products[keep],hold).size
        p,r=profile(train[keep],d[products[keep]],labels[keep])
        ds[hold]=predict(d[hold],r,p)
    assert np.isfinite(ds).all() and np.isfinite(qs).all()
    # Temperature is fixed before examining any validation score.
    a=softmax(21.*qs,axis=1)
    b=softmax(16.*ds,axis=1)
    out=summarize(a,b,ids)
    for depth in (1,2):
        prefixes=[table[c][:depth] for c in range(500)]
        keys={s:i for i,s in enumerate(sorted(set(prefixes)))}
        bins=np.array([keys[s] for s in prefixes])
        m=csr_matrix((np.ones(500,'float32'),(np.arange(500),bins)),shape=(500,len(keys)))
        cq,cd=a@m,b@m
        assert np.allclose(cq.sum(1),1.) and np.allclose(cd.sum(1),1.)
        out.extend(summarize(cq,cd,ids))
    return np.concatenate([base,np.stack(out,axis=2).astype('float32')],axis=2)
if __name__=='__main__':start(sys.modules[__name__])
