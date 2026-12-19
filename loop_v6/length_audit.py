"""Quantify truncation on training data only. No per-pair diagnostic is written."""
from safe import *
from clean import normalize,pack_lists
from tokenizers import Tokenizer
from mlm_fields import inputs

def tokenizer():
    p=BASE/'model/tokenizer.json'
    assert sha(p)==sha(BASE/'frozen_compare/mlm/model/tokenizer.json')
    t=Tokenizer.from_file(str(p))
    t.no_padding();t.no_truncation()
    return t

def encode(tok,rows):
    out=[]
    for j in range(0,len(rows),512):
        guard()
        out.extend(a.ids for a in tok.encode_batch(rows[j:j+512],add_special_tokens=False))
    return out

def catalog(tok):
    raw=get(BASE/'data/catalog.json')
    return encode(tok,[' '.join(d[k] for k in ('title','store','features','description')).strip() for d in raw])

def queries(tok,ix):
    raw=get(BASE/'data/train_gold.json')
    x=encode(tok,[normalize(r['text']) for j in ix for r in raw[j]['reviews']])
    assert len(x)==len(ix)*5
    return [x[j:j+5] for j in range(0,len(x),5)]

def summarize(length,n):
    return dict(mean=float(length.mean()),median=float(np.median(length)),p90=float(np.percentile(length,90)),
           n_truncated=int((length>n).sum()),retained=float(np.minimum(length,n).sum()/length.sum()))

def audit():
    guard()
    t=tokenizer()
    docs=catalog(t)
    data=meta('train')
    qs=queries(t,data['idx'])
    x,y=inputs()
    assert len(qs)==16000 and len(docs)==50000
    short=np.zeros_like(x)
    df=np.zeros(30528,np.int32)
    for j,d in enumerate(docs):
        val=[101]+d[:190]+[102]
        short[j,:len(val)]=val
        df[np.unique(d)]+=1
    assert np.array_equal(short,x)
    assert np.array_equal(np.stack([pack_lists(row,384)[0] for row in qs]),y[:len(qs)])
    guard()
    valid={i for i in np.flatnonzero((df>1)&(df<=500)) if i>103 and any(c.isalnum() for c in t.id_to_token(int(i)))}
    totals=[]
    for i,j in enumerate(data['target']):
        u=set(sum(qs[i],[]))&valid
        v=set(docs[j])&valid
        a=set(y[i])&u
        b=set(x[j])&v
        totals.append([len(u&v),len(a&b),len(a&v),len(u&b)])
    z=np.asarray(totals)
    dl=np.array([len(d) for d in docs])
    ql=np.array([sum(map(len,q)) for q in qs])
    assert np.all(z[:,0]>=z[:,1:].max(1))
    result=dict(n=len(qs),docs=summarize(dl,190),train_docs=summarize(dl[data['target']],190),reviews=summarize(ql,378),
           shared=z.sum(0).tolist(),lost=int((z[:,0]>z[:,1]).sum()),all_lost=int(((z[:,0]>0)&(z[:,1]==0)).sum()),
           solely_q=int(((z[:,0]>z[:,2])&(z[:,0]==z[:,3])).sum()),
           solely_d=int(((z[:,0]>z[:,3])&(z[:,0]==z[:,2])).sum()),source=sha(Path(__file__)))
    out=EXP/'length_audit.json'
    assert not out.exists()
    save(out,result)
    print('length audit',result)
if __name__=='__main__':audit()
