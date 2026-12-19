"""Replace the NomicBERT retrieval system. Reuse v1 ranks, all 126 features,
the LambdaRank checkpoint, Cross-Encoder and rank fusion unchanged."""
from feature import *
import lightgbm as lgb
from evaluate import paired,predict,fused_order
ROOT=Path(__file__).resolve().parent
import os
V=os.environ['BUDGET']
assert V in ('short','long')
CACHE=ROOT/'cache'
D=CACHE/V
D.mkdir(exist_ok=True)
OUT=ROOT/'exports'

def vectors(k,model,kind):
    if model=='baseline' or model.startswith('all_'):ds=F/'runs/nomic'
    else:ds=ROOT/'runs'/model
    query=CACHE/f'{k}_{model}_{kind}_q.npy'
    if query.exists():
        return np.load(query),np.load(ds/'best_catalog.npy',mmap_mode='r'),np.load(CACHE/f'{k}_{model}_{kind}_rank.npy')
    assert k=='valid'
    path=ROOT/'runs'/model
    ep=read(path/'result.json')['best_epoch']
    return np.load(path/'valid_q.npy'),np.load(ds/'best_catalog.npy',mmap_mode='r'),np.load(path/f'valid_{ep}.npy')

def blend(ranks):
    lists=['word',*M]
    weights=np.array([1.,.375,.375,.375,.375])
    val=(weights[:,None]/(60.+np.arange(1,201))).ravel()
    mat=np.concatenate([ranks[m] for m in lists],axis=1)
    cand=np.empty_like(ranks['word'])
    score=np.empty_like(cand,dtype='float64')
    for i,row in enumerate(mat):
        items,inv=np.unique(row,return_inverse=True)
        sc=np.bincount(inv,weights=val)
        top=np.argsort(-sc,kind='stable')[:200]
        cand[i]=items[top]
        score[i]=sc[top]
    check(cand)
    return np.ascontiguousarray(cand,dtype=np.int32),score
def features(k,model,kind):
    start=time.monotonic()
    info,tr=subset(k)
    idx=info['idx']
    ranks=ranks_for(k)
    ori,_=blend(ranks)
    assert np.array_equal(ori,np.load(C/(k+'_cand.npy')))
    qnew,dnew,pnew=vectors(k,model,kind)
    check(pnew)
    ranks['nomic']=pnew
    cand,rr=blend(ranks)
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
        if m=='nomic':
            q,d=qnew,dnew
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
    np.savez(D/f'{k}_stage.npz',cand=cand,lam=lam,pos=order[:,:50]+1,nomic=pnew)
    log('READY',model,kind)

def report(k,ce):
    cfg=read(E/'selected.json')
    assert cfg['epochs']['cascade']==2 and cfg['weights']==[2,4,4]
    a=np.load(D/f'{k}_stage.npz')
    y=split(k)['target']
    prev=predict(k,cfg);prev['nomic']=ranks_for(k)['nomic']
    ix=fused_order(a['pos'],np.argsort(-ce,axis=1,kind='stable'),cfg['weights'])
    fused=a['lam'].copy()
    fused[:,:50]=np.take_along_axis(fused[:,:50],ix,axis=1)
    check(fused)
    res={}
    for name,current in [('nomic',a['nomic']),('retriever',a['cand']),('lambda',a['lam']),('fusion',fused)]:
        res[name]=dict(old=hits(prev[name],y),new=hits(current,y),paired=paired(current,prev[name],y))
    np.save(D/f'{k}_fusion.npy',fused)
    write(OUT/f'cascade_{V}_{k}.json',res)
    print(k,[(name,z['old']['10'],z['new']['10']) for name,z in res.items()],flush=True)

if __name__=='__main__':
    c=read(OUT/f'choice_{V}.json')
    for k in sys.argv[1:]:features(k,c['model'],c['input'])
