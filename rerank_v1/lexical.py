"""Catalog lexicon. All IDF statistics use product documents alone."""
from dataio import *
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.preprocessing import normalize
import re,time,gc

def save(name,x):
    x=x.tocsr().astype('float32')
    x.sum_duplicates()
    x.sort_indices()
    assert x.indptr.dtype==np.int32 and x.indices.dtype==np.int32
    sp.save_npz(C/(name+'.npz'),x,compressed=False)
    print(name,x.shape,x.nnz,flush=True)

def main():
    raw=BASE/'data'
    for path,h in read(F/'split.json')['input_hash'].items():
        assert hashlib.sha256((BASE/path).read_bytes()).hexdigest()==h
    cat=read(raw/'catalog.json')
    qs=read(raw/'train_gold.json')
    fields=('title','store','features','description')
    docs=[' '.join(r[f] for f in fields) for r in cat]
    query=[' '.join(u['text'] for u in q['reviews']) for q in qs]
    singles=[u['text'] for q in qs for u in q['reviews']]
    cfg=dict(stop_words='english',token_pattern=r'(?u)\b\w+\b')
    word=TfidfVectorizer(**cfg,dtype=np.float32,sublinear_tf=True)
    d=word.fit_transform(docs)
    save('doc',d)
    save('q',word.transform(query))
    save('single',word.transform(singles))
    for f in fields:
        save(f,word.transform(r[f] for r in cat))
    terms=word.get_feature_names_out()
    colors=set('red blue white black green brown navy orange yellow pink purple grey gray silver gold cyan cream beige tan dark teal bronze ivory turquoise lilac burgundy maroon charcoal clear coral indigo khaki lavender mauve multicolor natural olive plum rainbow rose taupe violet'.split())
    units=set('inch inches in cm mm ft feet foot yard yards oz ounce ounces lbs lb pound pounds gram grams g kg ml liter liters gallon gallons qt quart quarts count pack pcs pieces piece size sizes small medium large extra xl xxl xs king queen twin full'.split())
    materials=set('wood wooden metal steel stainless aluminum brass copper iron silver glass ceramic porcelain plastic rubber foam silicone resin bamboo paper cotton microfiber polyester velvet leather linen wool fabric satin silk nylon mesh vinyl cork stone marble acrylic latex fabric faux flannel'.split())
    flags=np.array([[bool(re.search(r'[0-9]',t)), t in colors,t in units, t in materials] for t in terms],dtype=np.float32)
    np.save(C/'stats.npy',np.ascontiguousarray(np.column_stack((word.idf_,flags)),dtype=np.float32))
    cv=CountVectorizer(**cfg,vocabulary=word.vocabulary_,dtype=np.float32)
    counts=cv.transform(docs)
    df=np.bincount(counts.indices,minlength=counts.shape[1])
    idf=np.log1p((len(docs)-df+.5)/(df+.5)).astype(np.float32)
    lengths=np.asarray(counts.sum(1)).ravel()
    norm=1.2*(.25+.75*lengths/lengths.mean())
    counts.data*=2.2*idf[counts.indices]/(counts.data+np.repeat(norm,np.diff(counts.indptr)))
    save('bm_doc',counts)
    s=cv.transform(singles)
    s.data.fill(1)
    agg=sp.csr_matrix((np.ones(len(singles),dtype=np.float32),(np.arange(len(singles))//5,np.arange(len(singles)))),shape=(len(qs),len(singles)))
    save('bm_q',agg@s)
    del agg,s,counts,d,word,cv,terms,flags
    gc.collect()
    for key,params in [('bigram',dict(**cfg,ngram_range=(2,2))),('char',dict(analyzer='char_wb',ngram_range=(4,4),max_df=.1))]:
        vec=TfidfVectorizer(**params,dtype=np.float32,sublinear_tf=True)
        save(key+'_d',vec.fit_transform(docs))
        save(key+'_q',vec.transform(query))
        if key=='char':save('char_title',vec.transform(r['title'] for r in cat))
        del vec
        gc.collect()
    print('DONE lexical',flush=True)
if __name__=='__main__':main()
