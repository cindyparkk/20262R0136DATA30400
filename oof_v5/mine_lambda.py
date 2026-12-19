"""Cross-fitted lexical LambdaRank for mining on the 4-way OOF neural candidate set.
Train features and candidate selection depend only on unlabeled data and a frozen, untuned encoder.
Predictions use all 200 OOF candidates for each held-out training row."""
from feature import *
from common5 import CACHE,OUT,export_groups,digest
import lightgbm as lgb

def lexical_pool(ids):
    arrays=[np.load(LEX/f'{name}.npy',mmap_mode='r')[ids] for name in ('word','bm25','char4','concat_mean')]
    weight=(np.array([1.,1.,.7,1.1])[:,None]/(60.+np.arange(1,201))).ravel()
    pool=np.empty((len(ids),200),np.int32)
    for j,row in enumerate(np.column_stack(arrays)):
        items,rev=np.unique(row,return_inverse=True)
        pool[j]=items[np.argsort(-np.bincount(rev,weights=weight),kind='stable')[:200]]
    check(pool)
    return pool

def build():
    start=time.monotonic()
    idx=split('train')['idx']
    cand=lexical_pool(idx)
    np.save(CACHE/'fixed_pool.npy',cand)
    mat={}
    def add(key,x):
        assert key not in mat and x.shape==cand.shape and np.isfinite(x).all(),key
        mat[key]=np.ascontiguousarray(x,dtype='float32')
    def add_score(key,x):
        add(key,x)
        add(key+'_gap',x-x.max(1,keepdims=True))
        add(key+'_z',(x-x.mean(1,keepdims=True))/np.maximum(1e-6,x.std(1,keepdims=True)))
    def log(*a): print("build",round(time.monotonic()-start,2),len(mat),*a,flush=True)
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

    names=read(C/'fold0_features.json')['features'][36:122]
    assert list(mat)==names
    x=np.stack(list(mat.values()),axis=-1)
    np.save(CACHE/'fixed_features.npy',x)
    log('DONE',x.shape)

def train():
    start=time.monotonic()
    t=split('train')['target']
    folds=np.load(C/'folds.npy')
    cand=np.load(CACHE/'fixed_pool.npy')
    feats=np.load(CACHE/'fixed_features.npy',mmap_mode='r')
    names=read(C/'fold0_features.json')['features'][36:122]
    assert feats.shape==(16000,200,len(names)) and names[0]=='word_doc'
    y=(cand==t[:,None]).astype('float32')
    rank=np.empty_like(cand)
    scores=np.empty_like(cand,dtype='float32')
    log=[]
    raw=np.load(CACHE/'oof.npy')
    for f in range(4):
        key='fold'+str(f)
        train=(folds!=f)&(y.sum(1)>0)
        held=folds==f
        assert not (train&held).any() and len(set(t[train])&set(t[held]))==0
        assert np.array_equal(raw[held],np.load(C/f'{key}_cand.npy'))
        assert names==read(C/f'{key}_features.json')['features'][36:122]
        # Preserve the whole candidate distribution, including the low lexical similarity tail.
        rows=np.flatnonzero(train)
        x=np.ascontiguousarray(feats[rows])
        labels=y[rows]
        assert (labels.sum(1)==1).all()
        ds=lgb.Dataset(x.reshape(-1,len(names)),label=labels.ravel(),group=[200]*len(x),feature_name=names)
        params=dict(objective='lambdarank',metric='None',label_gain=[0,1],num_leaves=31,
             min_data_in_leaf=100,lambda_l2=1.,learning_rate=.06,feature_fraction=.85,max_bin=127,
             lambdarank_truncation_level=13,deterministic=True,force_col_wise=True,
             num_threads=10,seed=304,verbosity=-1)
        model=lgb.train(params,ds,112)
        model.save_model(str(CACHE/f'{key}_lambda.txt'))
        val=np.load(C/f'{key}_features.npy',mmap_mode='r')[:,:,36:122]
        pred=model.predict(val.reshape(-1,len(names)),num_threads=10).reshape(4000,200)
        assert np.isfinite(pred).all()
        scores[held]=pred
        order=np.argsort(-pred,kind='stable',axis=1)
        rank[held]=np.take_along_axis(raw[held],order,axis=1)
        log.append(dict(fold=f,train_rows=int(train.sum()),train_row_sha=digest(rows),exclude=int(held.sum()),hits=hits(rank[held],t[held])))
        print('fold',f,round(time.monotonic()-start,1),len(rows),log[-1]['hits'],flush=True)
        del ds,x,model
        gc.collect()
    check(rank)
    assert np.array_equal(np.sort(raw,axis=1),np.sort(rank,axis=1))
    assert hits(rank,t)['10']>6400
    np.save(CACHE/'lam.npy',rank)
    np.save(CACHE/'lam_scores.npy',scores)
    write(OUT/'lambda_folds.json',dict(folds=log,features=names,parameters=params,trees=112))
    export_groups(rank,'lam')
    export_groups(rank,'mixed')
if __name__=='__main__':
    if not (CACHE/'fixed_features.npy').exists():build()
    train()
