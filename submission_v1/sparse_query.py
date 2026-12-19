"""Use the original catalog vocabulary and lexical transforms with official queries."""
from source_data import *
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from concurrent.futures import ThreadPoolExecutor
import scipy.sparse as sp
import sys,time

def save(name,x):
    x=x.tocsr(copy=True).astype(np.float32)
    x.sum_duplicates()
    x.sort_indices()
    if name in ('doc','char_d','bigram_d','bm_doc'):
        ref=sp.load_npz(RR/'cache'/(name+'.npz'))
        assert ref.shape==x.shape and (ref!=x).nnz==0
    else:
        sp.save_npz(CACHE/(name+'.npz'),x,compressed=False)
    print(name, x.shape,x.nnz,flush=True)

def retrieve(q,d,key):
    wt=d.T.tocsr()
    def get(j):
        end=min(j+32,N)
        if key=='bm25':
            x=(q[5*j:5*end]@wt).toarray().reshape(-1,5,50000).sum(1)
        else:
            x=(q[j:end]@wt).toarray()
        assert np.isfinite(x).all()
        result=[]
        for s in x:
            top=np.argpartition(s,-200)[-200:]
            low=s[top].min()
            strong=top[s[top]>low]
            picked=np.r_[strong,np.flatnonzero(s==low)[:200-len(strong)]]
            result.append(picked[np.lexsort((picked,-s[picked]))])
        if j%4096==0:
            assert np.array_equal(np.argsort(-x[0],kind='stable')[:200],result[0])
            print(key,j,round(time.monotonic()-start,1),flush=True)
        return np.asarray(result,dtype=np.int32)
    with ThreadPoolExecutor(max_workers=6) as pool:
        result=np.vstack(list(pool.map(get,range(0,N,32))))
    assert result.shape==(N,200)
    np.save(CACHE/(key+'_rank.npy'),result)

if __name__=='__main__':
    key=sys.argv[1]
    start=time.monotonic()
    items=catalog()
    rows=queries()
    docs=[' '.join(x[k] for k in ('title','store','features','description')) for x in items]
    query=[' '.join(r['text'] for r in q['reviews']) for q in rows]
    singles=[r['text'] for q in rows for r in q['reviews']]
    cfg=dict(stop_words='english',token_pattern=r'(?u)\b\w+\b')
    if key in ('word','char4','bigram'):
        opts={'word':cfg,'char4':dict(analyzer='char_wb',ngram_range=(4,4),max_df=.1),'bigram':dict(**cfg,ngram_range=(2,2))}[key]
        vectorizer=TfidfVectorizer(dtype=np.float32,sublinear_tf=True,norm='l2',**opts)
        d=vectorizer.fit_transform(docs)
        q=vectorizer.transform(query)
        dest={'word':'doc','char4':'char_d','bigram':'bigram_d'}[key]
        save(dest,d)
        save({'word':'q','char4':'char_q','bigram':'bigram_q'}[key],q)
        if key=='word': save('single',vectorizer.transform(singles))
        if key!='bigram':retrieve(q,d,key)
    elif key=='bm25':
        vectorizer=CountVectorizer(**cfg,dtype=np.float32)
        d=vectorizer.fit_transform(docs)
        df=np.bincount(d.indices,minlength=d.shape[1])
        idf=np.log1p((len(docs)-df+.5)/(df+.5)).astype(np.float32)
        lengths=np.asarray(d.sum(1)).ravel()
        norm=1.2*(.25+.75*lengths/lengths.mean())
        d.data*=2.2*idf[d.indices]/(d.data+np.repeat(norm,np.diff(d.indptr)))
        save('bm_doc',d)
        q=vectorizer.transform(singles)
        q.data.fill(1)
        agg=sp.csr_matrix((np.ones(len(singles),np.float32),(np.arange(len(singles))//5,np.arange(len(singles)))),shape=(N,len(singles)))
        save('bm_q',agg@q)
        retrieve(q,d,key)
    else: raise ValueError(key)
    print('DONE',key,round(time.monotonic()-start,2),flush=True)
