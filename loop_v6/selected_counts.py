"""Check literal evidence on the remaining part of the first held-out training fold."""
from safe import *
import scipy.sparse as sp
import prob_masks as prep
from nested import digest
from prob_compare import stats,fit
from evaluate import paired
from threadpoolctl import threadpool_limits

def material(docs,q,cont,scale):
    _,i,w=prep.build(q,cont,scale)
    tokens=np.take_along_axis(q,i,1)
    assert tokens.shape==i.shape==w.shape
    def gather(words,mass):
        a=sp.csr_matrix((mass.ravel(),words.ravel(),np.arange(0,words.size+1,words.shape[1])),
             shape=(len(words),len(scale)))
        a.sum_duplicates()
        a.eliminate_zeros()
        a.sort_indices()
        return a
    query=gather(tokens,w)
    doc=gather(docs[:,1:].copy(),np.ones_like(docs[:,1:],dtype=np.float32))
    doc.data=np.log1p(doc.data)
    return query,doc.sign(),doc

def literal(ctx,cand):
    q,a,b=ctx
    assert q.shape[0]==len(cand)
    check(cand)
    out=np.empty((*cand.shape,2),np.float32)
    for j,d in enumerate([a,b]):
        support=d.T.tocsr()
        for i in range(0,len(cand),128):
            guard()
            s=slice(i,i+128)
            x=(q[s]@support).toarray()
            out[s,:,j]=np.take_along_axis(x,cand[s],axis=1)
    assert np.isfinite(out).all() and out.min()>=0 and out[:,:,0].max()<=1.00001
    return out

def make(q,cont,scale,docs,ids):
    return literal(material(docs,q,cont,scale),ids)

def context():
    docs,rows,cont,scale=prep.resources()
    return docs,rows,cont,scale

def standard(x):
    x=x.astype('float64')
    return ((x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(.01)).clip(-6.,6.)

def compare(x,y,candidates,train,held):
    assert not np.intersect1d(y[train],y[held]).size
    assert x.shape==(*candidates.shape,6)
    hit={};tops={};models={}
    with threadpool_limits(limits=1,user_api='blas'):
        for k,col in [('two',[0,1]),('literal',[0,1,2,3]),('tfidf',[0,1,4,5]),('full',list(range(6)))]:
            w=fit(x[train][:,:,col],candidates[train]==y[train,None])
            z=x[held][:,:,col]@w
            hit[k],tops[k]=stats(z,candidates[held],y[held])
            models[k]=digest(w)
    return dict(counts=hit,coefficients=models,
        simple=paired(tops['literal'],tops['two'],y[held]),
        controlled=paired(tops['full'],tops['tfidf'],y[held]))

def run():
    from trial_ce_oof import load_block
    from trial_relation import load
    from feature import get as sparse,pair
    guard()
    stamp=get(EXP/'prob_screen.json')
    assert stamp['sha']==sha(D/'prob_screen.npy') and stamp['audit']==sha(EXP/'prob_masks.json')
    fold,take,selected,ids=prep.split()
    rest=np.setdiff1d(np.arange(len(fold)),take)
    assert len(rest)==2976 and np.array_equal(selected,fold[take])
    docs,rows,c,s=context()
    a=make(rows[fold],c,s,docs,ids)
    gpu=np.load(D/'prob_screen.npy')
    drift=float(np.abs(a[take]-gpu[:,:,:2]).max())
    assert drift<1.e-5
    t=meta('train')
    label=t['target'][fold]
    queries=sparse('q')
    def tfidf(k):
        return pair(queries,sparse(k),t['idx'][fold],ids.astype('int32'))[:,:,0]
    full=[load_block('0',ids),load('0',ids)[0],a[:,:,0],a[:,:,1],tfidf('doc'),tfidf('title')]
    x=standard(np.stack(full,axis=2))
    metrics=compare(x,label,ids,take,rest)
    record=dict(source=sha(Path(__file__)),reference=sha(EXP/'prob_screen.json'),
        dependencies={k:sha(ROOT/(k+'.py')) for k in ['prob_masks','prob_compare','trial_ce_oof','trial_relation']},
        values=digest(a),ids=digest(ids),sample=digest(take),rest=digest(rest),training=len(take),evaluation=len(rest),
        used=int((ids[take]==label[take,None]).any(1).sum()),drift=drift,metrics=metrics)
    assert record['used']==stamp['result']['covered']
    path=EXP/'selected_counts.json'
    if path.exists():assert get(path)==record
    else:save(path,record)
    print('selected counts',drift,metrics['counts'],metrics['simple'],metrics['controlled'])

if __name__=='__main__':run()
