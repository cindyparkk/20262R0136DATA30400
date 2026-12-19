"""Query and candidate features. Never use gold IDs or paths for scored rows."""
import ctypes as ct
import time,sys,gc
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from dataio import *

lib=ct.CDLL(str(R/'paired.so'))
lib.pairs.argtypes=[ct.c_int]*3+[ct.c_void_p]*10
lib.pairs.restype=None
props=np.load(C/'stats.npy')
def get(key):
    x=sp.load_npz(C/(key+'.npz'))
    assert x.has_sorted_indices and x.has_canonical_format
    assert x.data.dtype==np.float32 and x.indptr.dtype==x.indices.dtype==np.int32
    return x

def pair(q,d,idx,cand,full=False):
    assert q.shape[1]==d.shape[1] and (not full or props.shape==(q.shape[1],5))
    idx=np.ascontiguousarray(idx,dtype=np.int32)
    assert idx.min()>=0 and idx.max()<q.shape[0] and cand.max()<d.shape[0] and cand.min()>=0
    assert cand.dtype==np.int32 and cand.shape==(len(idx),200)
    out=np.zeros(cand.shape+(12 if full else 1,),dtype=np.float32)
    arrays=[idx,cand,q.indptr,q.indices,q.data,d.indptr,d.indices,d.data,props,out]
    assert all(a.flags.c_contiguous for a in arrays)
    lib.pairs(len(idx),200,out.shape[-1],*[a.ctypes.data for a in arrays])
    # Independent SciPy reference for both top candidates and random positions.
    for i in [0,len(idx)//2,len(idx)-1]:
        ref=(q[idx[i]]@d[cand[i]].T).toarray().ravel()
        assert np.allclose(out[i,:,0],ref,rtol=1e-4,atol=1e-6)
    return out

def batch_sim(q,d,cand):
    out=np.empty_like(cand,dtype=np.float32)
    for j in range(0,len(cand),64):
        out[j:j+64]=np.einsum('ijk,ik->ij',d[cand[j:j+64]],q[j:j+64])
    return out

def features(k):
    start=time.monotonic()
    info,tr=subset(k)
    idx=info['idx']
    cand=np.ascontiguousarray(np.load(C/(k+'_cand.npy')),dtype=np.int32)
    check(cand)
    mat={}
    def add(key,x):
        assert key not in mat and x.shape==cand.shape and np.isfinite(x).all(),key
        mat[key]=np.ascontiguousarray(x,dtype='float32')
    def add_score(key,x):
        add(key,x)
        add(key+'_gap',x-x.max(1,keepdims=True))
        add(key+'_z',(x-x.mean(1,keepdims=True))/np.maximum(1e-6,x.std(1,keepdims=True)))
    def log(*a): print(k,round(time.monotonic()-start,2),len(mat),*a,flush=True)
    ranks=ranks_for(k)
    rr=np.load(C/(k+'_rrf.npy'))
    add_score('rrf',rr)
    add('rrf_rank',np.broadcast_to(np.arange(1,201),cand.shape))
    # Outside a truncated input list, rank 201 denotes a missing vote.
    ar=np.arange(50000,dtype=np.int32)
    for tag,a in ranks.items():
        rv=np.empty_like(cand)
        tmp=np.full(50000,201,dtype=np.int32)
        for j,row in enumerate(a):
            tmp[row]=ar[:200]+1
            rv[j]=tmp[cand[j]]
            tmp[row]=201
        add(tag+'_rank',rv)
    votes=np.stack([mat[t+'_rank'] for t in ('word',*M)])
    for t in (1,3,10,30,50,100,200):
        add('votes'+str(t),(votes<=t).sum(0))
    add('rank_min',votes.min(0))
    add('rank_max',votes.max(0))
    add('rank_sd',votes.std(0))
    add('dense_rrf',((votes[1:]<=200)/(60.+votes[1:])).mean(0))
    for m in M:
        if k.startswith('fold'):
            vec=np.load(RUN/m/(k+'_vec.npy'),mmap_mode='r')
            q,d=vec[50000:],vec[:50000]
        else:
            q=np.load(RUN/m/'valid_q.npy' if k=='valid' else F/'runs'/m/'tuned_test_q.npy')
            d=np.load(F/'runs'/m/'best_catalog.npy',mmap_mode='r')
        s=batch_sim(q,d,cand)
        add_score(m+'_cos',s)
        agreement=[]
        for i in range(0,len(cand),109):
            x=q[i]@d.T
            top=np.argpartition(x,-10)[-10:]
            agreement.append(len(set(top)&set(ranks[m][i,:10])))
        assert np.mean(agreement)>9.5,(m,k,agreement)
    add('cos_mean',np.mean([mat[t+'_cos'] for t in M],axis=0))
    add('cos_sd',np.std([mat[t+'_cos'] for t in M],axis=0))
    log('dense')
    q=get('q')
    d=get('doc')
    single=get('single')
    for doc in ('doc','title','store','features','description'):
        field=d if doc=='doc' else get(doc)
        values=pair(q,field,idx,cand,doc in ('doc','title','store'))
        add_score('word_'+doc,values[:,:,0])
        if values.shape[-1]>1:
            for j,col in enumerate(('common','q_mass','d_mass','max_idf','rare','sum_idf','coverage','num','color','unit','material')):
                add(doc+'_'+col,values[:,:,j+1])
        add(doc+'_size',np.diff(field.indptr)[cand])
        if doc in ('doc','title','store'):
            sim=np.stack([pair(single,field,idx*5+j,cand)[:,:,0] for j in range(5)])
            for label,op in [('min',np.min),('max',np.max),('mean',np.mean),('sd',np.std),('median',np.median)]:
                add(doc+'_review_'+label,op(sim,axis=0))
            add(doc+'_mentioned',(sim>0).sum(0))
            add(doc+'_best_reviews',(sim==sim.max(axis=2,keepdims=True)).sum(0))
        log(doc)
    add_score('bm_score',pair(get('bm_q'),get('bm_doc'),idx,cand)[:,:,0])
    for model in ('bigram','char'):
        query=get(model+'_q')
        for label in (['d','title'] if model=='char' else ['d']):
            add_score(model+'_'+label,pair(query,get(model+'_'+label),idx,cand)[:,:,0])
        log(model)
        del query
        gc.collect()
    # Class prototypes use only the other three folds or the original train partition.
    group=tr['category']
    mapper=sp.csr_matrix((np.ones(len(group),np.float32),(group,np.arange(len(group)))),shape=(500,len(group)))
    proto=normalize(mapper@(q[tr['idx']]+d[tr['target']]))
    qs=(q[idx]@proto.T).toarray()
    ds=np.vstack([(d[j:j+1024]@proto.T).toarray() for j in range(0,50000,1024)])
    cq=qs.argmax(1)
    cd=ds.argmax(1)
    add('cat_same',cq[:,None]==cd[cand])
    add('cat_query_on_doc',ds[cand,cq[:,None]])
    add('cat_doc_on_query',qs[np.arange(len(qs))[:,None],cd[cand]])
    add('cat_similarity',batch_sim(normalize(qs),normalize(ds),cand))
    log('category')
    p=C/(k+'_features.npy')
    array=np.stack(list(mat.values()),axis=2)
    assert np.isfinite(array).all()
    np.save(p,array)
    write(C/(k+'_features.json'),dict(features=list(mat),rows=len(idx),candidates=cand.shape[1]))
    log('DONE',array.shape)
if __name__=='__main__':
    for key in sys.argv[1:]: features(key)
