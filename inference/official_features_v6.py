"""Official input variants of the trained ranking features, ordered as in validation."""
from safe import *
from feature import pair,batch_sim,props,RUN,M
from rankers import NEW,models
from sklearn.preprocessing import normalize
import scipy.sparse as sp
import lightgbm as lgb
from trial_term import odds
from trial_period import describe,ridge
from trial_translate import em,score
import gc

def base_features(get,idx,tr,ranks,cand,rr,vectors):
    assert 'multi' not in ranks
    check(cand)
    mat={}
    def add(key,x):
        assert key not in mat and x.shape==cand.shape and np.isfinite(x).all(),key
        mat[key]=np.ascontiguousarray(x,dtype='float32')
    def add_score(key,x):
        add(key,x)
        add(key+'_gap',x-x.max(1,keepdims=True))
        add(key+'_z',(x-x.mean(1,keepdims=True))/np.maximum(1e-6,x.std(1,keepdims=True)))
    def log(*a): pass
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
        q=vectors[m]
        d=np.load(home/'best_catalog.npy',mmap_mode='r')
        s=batch_sim(q,d,cand)
        add_score(m+'_cos',s)
        agreement=[]
        for i in range(0,len(cand),109):
            x=q[i]@d.T
            top=np.argpartition(x,-10)[-10:]
            agreement.append(len(set(top)&set(ranks[m][i,:10])))
        assert np.mean(agreement)>9.5,(m,len(agreement))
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
    return x,order

def evidence(sparse,ids,p):
    guard()
    q=sparse('single')
    fields=['doc','title','features','description','store']
    docs=[sparse(n) for n in fields]
    check(p)
    a={};sv=[]
    def add(name,val):
        assert name not in a and np.isfinite(val).all() and val.shape==p.shape
        a[name]=val.astype('float32')
    start=time.monotonic()
    for name,doc in zip(fields,docs):
        z=np.stack([pair(q,doc,5*ids+i,p)[:,:,0] for i in range(5)])
        sv.append(z)
        # A review should contribute less when many candidates explain it equally well.
        mean=z.mean(-1,keepdims=True)
        normalized=(z-mean)/(z.std(-1,keepdims=True)+.018)
        rel=z/(.018+z.max(-1,keepdims=True))
        ordered=np.sort(normalized,axis=0)
        add(name+'_second',ordered[-2])
        add(name+'_top3',ordered[-3:].mean(0))
        add(name+'_trim',ordered[1:-1].mean(0))
        add(name+'_peers',np.log1p(4*rel).sum(0))
        add(name+'_two',np.sum(rel>.65,0))
        add(name+'_per_review',z.mean(0))
    z=np.stack(sv)
    mix=z[0]+.7*z[1]+.45*z[2]+.22*z[3]+.25*z[4]
    add('coherent',np.log1p(8*mix).mean(0))
    add('best_field',z.max(0).mean(0))
    add('multi_field',((z[1:]>0).sum(0)>1).sum(0))
    add('support',np.sort(mix,axis=0)[-3:].mean(0))
    # Token votes count distinct reviews. Do not learn any dictionary on evaluation labels.
    one=q.copy()
    one.data.fill(1)
    votes=sum(one[ids*5+i] for i in range(5)).tocsr()
    n=len(ids)
    for minimum in [2,3]:
        sel=votes.copy()
        sel.data[sel.data<minimum]=0;sel.eliminate_zeros()
        sel.data*=props[sel.indices,0]
        sel.sort_indices()
        for label,doc in zip(fields[:3],docs[:3]):
            z=pair(sel,doc,np.arange(n,dtype=np.int32),p)[:,:,0]
            add(label+'_repeat'+str(minimum),z)
    assert get(EXP/'evidence.json')['features']==list(a.keys())
    return np.stack(list(a.values()),axis=-1)

def view_features(values):
    def norm(a):return (a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+.001)
    z=norm(values)
    scores=z[:, :, 1:]
    a=np.sort(scores,axis=2)
    other=values[:,:,1:]
    avg=scores.mean(2)
    top=np.partition(scores,190,axis=1)[:,190:191,:]
    close=scores-scores.max(1,keepdims=True)
    features=[values[:,:,0],z[:,:,0],avg,scores.std(2),a[:,:,2],a[:,:,0],a[:,:,3],a[:,:,4],
        other.mean(2),other.max(2),other.std(2),np.abs(z[:,:,0]-avg),avg+z[:,:,0],
        (scores>=top).sum(2),close.min(2),close.mean(2),np.log1p(np.exp(close)*5.).sum(2)]
    for col in [z[:,:,0],avg,avg+z[:,:,0]]:
        rank=np.sort(col,axis=1)
        features.extend([col-rank[:,-1:],col-rank[:,-10:-1][:,:1]])
    return np.stack(features,axis=2).astype('float32')

def year_predictions(ctx,t,fit):
    x,year,part=ctx
    products=t['target'][fit]
    response=describe(year[t['idx'][fit]])
    assert np.isfinite(response).all()
    pred=np.full((50000,10),np.nan,dtype='float32')
    for b in range(4):
        guard()
        keep=part[products]!=b
        hold=np.flatnonzero(part==b)
        assert not np.intersect1d(products[keep],hold).size
        pred[hold]=ridge(x[products[keep]],response[keep],x[hold])
    assert np.isfinite(pred).all()
    return pred

def year_features(year,pred,rows,a):
    obs=describe(year[rows])
    p=pred[a]
    z=obs[:,None,:]-p
    res=[]
    for j in [0,1,2,3]:
        res.extend([p[:,:,j],z[:,:,j],np.abs(z[:,:,j])])
    res.extend([np.linalg.norm(z[:,:,4:],axis=2),np.abs(z[:,:,4:]).sum(2),
                np.maximum(z[:,:,2],0)+np.maximum(-z[:,:,1],0)])
    def prob(c):
        u=np.maximum.accumulate(np.clip(c[...,4:],0,1),axis=-1)
        return np.diff(u,axis=-1,prepend=0.,append=1.).astype('float32')
    prob_q=prob(obs)[:,None]
    prob_p=prob(p)
    res.extend([(prob_q*np.log(.025+prob_p)).sum(-1),np.sqrt(prob_q*prob_p).sum(-1),
                (prob_q*prob_p).sum(-1)])
    return np.stack(res,axis=-1).astype('float32')

def translation_tables(raw,docs,tr,fit):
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
    return qi,d,bg,t,same

def translation_features(params,raw,rows,ids):
    qi,d,bg,t,same=params
    s=score(raw[rows][:,qi].tocsr(),d,bg,t,same,ids)
    z=(s-s.mean(1,keepdims=True))/(.10+s.std(1,keepdims=True))
    return np.concatenate([s,z],axis=-1)

def consistency(single,raw,docs,t,fit,rows,cand):
    per=[single[rows*5+i] for i in range(5)]
    assert (sum(per)!=raw[rows]).nnz==0
    train=raw[t['idx'][fit]]
    idx=np.arange(len(rows),dtype=np.int32)
    output=[]
    for d in docs[:2]:
        guard()
        weight,omission=odds(train,d[t['target'][fit]])
        penalty=(d@omission)[cand]/5.
        values=[]
        for one in per:
            weighted=one.copy()
            weighted.data*=weight[weighted.indices]
            val=pair(weighted,d,idx,cand)[:,:,0]
            values.append(val+penalty)
        scores=np.stack(values,axis=0)
        z=((scores-scores.mean(2,keepdims=True))/(.5+scores.std(2,keepdims=True))).clip(-6.,6.)
        ordered=np.sort(z,axis=0)
        # Avoid input-order effects at ties by crediting all tied scores at fixed thresholds.
        top10=np.partition(z,190,axis=2)[:,:,190:191]
        top30=np.partition(z,170,axis=2)[:,:,170:171]
        live=z.std(2,keepdims=True)>.02
        centered=scores-scores.max(2,keepdims=True)
        mass=np.exp(centered)
        prob=mass/mass.sum(2,keepdims=True)
        output.extend([ordered[-1],ordered[-2],ordered[2],ordered[0],
            ordered[1:4].mean(0),np.maximum(z,0).sum(0),np.minimum(z,0).sum(0),
            np.sum((z>=top10)&live,0),np.sum((z>=top30)&live,0),
            np.log1p(100.*prob).sum(0),prob.mean(0),np.sort(prob,axis=0)[-2],
            (scores.sum(0)-scores.max(0)),np.maximum(scores,0.).sum(0)])
        # Model query ambiguity by dropping any one review and checking the remaining four.
        missing=scores.sum(0,keepdims=True)-scores
        close=missing-missing.max(2,keepdims=True)
        output.extend([close.max(0),close.min(0),close.std(0)])
    return np.stack(output,axis=-1).astype('float32')
