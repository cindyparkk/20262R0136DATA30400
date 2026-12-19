"""Estimate review evidence by term using held-out training statistics and candidate context."""
from safe import *
from feature import get as sparse, pair, props
import scipy.sparse as sp
from tree_seven import start

KEY='trial_term'
SOURCES=['https://www.staff.city.ac.uk/~sbrp622/papers/RSJ76.pdf']
HYPOTHESIS='Does term-specific evidence of copying, omission and local specificity improve the OOF tree?'

def prepare():
    q=sparse('bm_q')
    assert q.data.min()>=1 and q.data.max()<=5 and np.all(q.data==np.round(q.data))
    texts=[]
    for f in ('doc','title','features','store'):
        a=sparse(f)
        a.data.fill(1)
        texts.append(a)
    return q,texts

def odds(x,d):
    # x counts distinct reviews containing a term (0..5). d is binary product incidence.
    total=x.shape[0]*5
    on=np.asarray(x.multiply(d).sum(0)).ravel().astype('float64')
    seen=np.asarray(x.sum(0)).ravel().astype('float64')
    exposure=np.asarray(d.sum(0)).ravel()*5.
    assert (on<=seen).all() and (on<=exposure).all() and (exposure<=total).all()
    # Share statistics only within catalog IDF and token-type groups.
    flag=np.maximum.reduce([np.zeros(len(props),dtype=np.int32)]+[i*(props[:,i]>0) for i in range(1,5)])
    group=(props[:,0]*2).astype('int32')*5+flag
    def grouped(v):return np.bincount(group,weights=v)[group]
    p=(grouped(on)+.5)/(grouped(exposure)+6.)
    prior=(seen+.2)/(total+1.)
    # Probability of one review mentioning a term if present / absent from a product field.
    positive=(on+25*p)/(exposure+25)
    negative=(seen-on+90*prior+.25)/(total-exposure+91)
    positive=np.clip(positive,1.e-6,.95)
    negative=np.clip(negative,1.e-6,.95)
    bonus=np.log(positive/negative)
    missing=np.log1p(-positive)-np.log1p(-negative)
    return np.maximum(0,bonus-missing).astype('float32'),np.minimum(0,missing*5).astype('float32')

def features(ctx,t,fit,rows,a):
    raw,docs=ctx
    assert len(fit) in (12000,16000)
    train=raw[t['idx'][fit]]
    q=raw[rows]
    assert not np.intersect1d(t['idx'][fit],rows).size
    idx=np.arange(len(rows),dtype='int32')
    cand=np.ascontiguousarray(a,dtype='int32')
    agg=sp.csr_matrix((np.ones(a.size,dtype='float32'),a.astype('int32').ravel(),
                      np.arange(0,a.size+1,200,dtype='int32')),shape=(len(rows),50000))
    assert np.all(agg.getnnz(axis=1)==200)
    out=[]
    for fi,d in enumerate(docs):
        guard()
        w,omit=odds(train,d[t['target'][fit]])
        hit=q.copy()
        hit.data*=w[hit.indices]
        covered=(agg@d).multiply(q.sign()).tocsr()
        covered.sum_duplicates()
        covered.sort_indices()
        assert (covered.data>0).all() and covered.data.max()<=200
        covered.data=np.log(201./(1.+covered.data)).astype('float32')
        local=(covered.multiply(q.sqrt())).tocsr()
        local.sort_indices()
        def dot(x):
            assert x.has_canonical_format
            return pair(x,d,idx,cand)[:,:,0]
        reward=dot(hit)
        penalty=(d@omit)[cand]
        specificity=dot(local)
        logodds=reward+penalty
        out.extend([reward,penalty,logodds,specificity])
        if fi<3:
            conf=local.copy()
            conf.data*=w[conf.indices]
            out.append(dot(conf))
            repeat=hit.copy()
            repeat.data[q.data<2]=0
            repeat.eliminate_zeros()
            out.append(dot(repeat))
            for z in [logodds,specificity]:
                out.append((z-z.mean(1,keepdims=True))/(.05+z.std(1,keepdims=True)))
        # Independent dense check of term weight signs and distinct-review counts.
        for u in (0,len(rows)//2):
            pos=cand[u,:5]
            expected=(d[pos]@hit[u].T).toarray().ravel()
            assert np.allclose(expected,reward[u,:5],atol=1.e-5)
    return np.stack(out,axis=-1).astype('float32')

if __name__=='__main__':start(sys.modules[__name__])
