"""Score the updated hybrid pool with all 126 v1 LambdaRank features."""
from feature import *
import lightgbm as lgb
from evaluate import paired,predict,fused_order
from rankers import STORE as D,OUT,NEW,models,rankings,rrf,ranks_for
def features(k,variant='joint'):
    assert variant in ('one','four','joint')
    start=time.monotonic()
    info,tr=subset(k)
    idx=info['idx']
    ranks=rankings(k)
    if variant=='one':
        orig=ranks_for(k)
        ranks.update({m:orig[m] for m in ('mlm','dlm','ltg')})
    cand,rr=rrf(ranks,variant=='joint')
    a=np.load(D/f'{k}_hybrid.npz')
    assert np.array_equal(cand,a[dict(joint='cand',one='one',four='plain')[variant]])
    if variant=='joint':assert np.array_equal(rr,a['rrf'])
    ranks.pop('multi')  # contributes to RRF; no separate column in the old tree model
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
        home=NEW/models()[m]
        if variant=='one' and m!='nomic':
            home=F/'runs'/m
            q=np.load(RUN/m/'valid_q.npy' if k=='valid' else home/'tuned_test_q.npy')
        else:
            q=np.load(home/('valid_q.npy' if k=='valid' else 'test_select_q.npy'))
        d=np.load(home/'best_catalog.npy',mmap_mode='r')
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
    for lexical in ('bigram','char'):
        query=get(lexical+'_q')
        for label in (['d','title'] if lexical=='char' else ['d']):
            add_score(lexical+'_'+label,pair(query,get(lexical+'_'+label),idx,cand)[:,:,0])
        log(lexical)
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
    lm=lgb.Booster(model_file=str(RUN/'lambda.txt'))
    assert lm.num_trees()==112 and list(mat)==lm.feature_name() and len(mat)==126
    x=np.stack(list(mat.values()),axis=-1)
    scores=lm.predict(x.reshape(-1,126),num_threads=8).reshape(len(cand),200)
    order=np.argsort(-scores,axis=1,kind='stable')
    lam=np.take_along_axis(cand,order,axis=1)
    check(lam)
    prefix='' if variant=='joint' else variant+'_'
    np.savez(D/f'{prefix}{k}_stage.npz',cand=cand,lam=lam,pos=order[:,:50]+1)
    log('READY',variant,k)


if __name__=='__main__':
    for arg in sys.argv[1:]:features(*arg.split('/'))
