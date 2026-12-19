"""Train each query with a score table computed leaving out its own gold link.

Validation and test use the unmodified table fitted on all 16k training pairs.
All text stays on the lab host, and the only diagnostic outputs are counts.
"""
from pathlib import Path
import hashlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from salience import weights,binary,BASE,F,read,write,split,CACHE as V3
from clean import Tokenizer,transform,pack_lists
from compress import retain
ROOT=Path(__file__).resolve().parent
DEST=ROOT/'cache'

def rowsets(x):
    return [x.indices[a:b] for a,b in zip(x.indptr[:-1],x.indptr[1:])]
def terms():
    global Q,X,AT,CLASSIC,IDF,BG,FREQ,MATCH,KEEP
    q=split('train')
    a=binary(np.load(V3/'train_clean_384.npz')['x'])
    d=binary(np.load(F/'cache/mlm_ids.npy')[:50000])
    x=a.multiply(d[q['target']]).tocsr()
    Q=rowsets(a);X=rowsets(x)
    df=np.asarray(d.sum(0)).ravel()
    BG=df/50000;IDF=np.minimum(np.log(50001/(1+df)),6)
    FREQ=np.asarray(a.sum(0)).ravel();MATCH=np.asarray(x.sum(0)).ravel()
    KEEP=df>=3; KEEP[:103]=False
    CLASSIC=np.load(V3/'term_weights.npy')
    assert np.array_equal(CLASSIC,weights())
    assert np.array_equal(np.clip((MATCH+1)/(FREQ+12)-BG,0,1)*IDF*KEEP,CLASSIC)
    AT=read(BASE/'data/train_gold.json')
    assert len(q['idx'])==16000
    for k in ['valid','test']:
        assert not np.intersect1d(q['idx'],split(k)['idx']).size
        assert not np.intersect1d(q['target'],split(k)['target']).size

def worker(bounds):
    a,b=bounds
    ix=split('train')['idx']
    tok=Tokenizer.from_file(str(BASE/'model/tokenizer.json'))
    tok.no_padding();tok.no_truncation()
    cont=np.zeros(len(CLASSIC),bool)
    for key,i in tok.get_vocab().items():cont[i]=key.startswith('##')
    rows=[transform(u['text'],'clean') for j in ix[a:b] for u in AT[j]['reviews']]
    w=CLASSIC.copy()
    outputs={n:[] for n in (192,384)}
    for j in range(0,len(rows),200):
        batch=[t.ids for t in tok.encode_batch(rows[j:j+200],add_special_tokens=False)]
        for r in range(0,len(batch),5):
            k=a+(j+r)//5
            ids=Q[k]; matches=X[k]
            m=MATCH[ids]-np.isin(ids,matches).astype(np.float32)
            w[ids]=np.clip((m+1)/(FREQ[ids]-1+12)-BG[ids],0,1)*IDF[ids]*KEEP[ids]
            if k%1024==0:
                nf=FREQ.copy();nm=MATCH.copy()
                nf[ids]-=1;nm[matches]-=1
                assert np.array_equal(w,np.clip((nm+1)/(nf+12)-BG,0,1)*IDF*KEEP)
            seq=batch[r:r+5]
            for n in outputs:
                take=[0]*5;left=n-6
                for g,p in enumerate(sorted(range(5),key=lambda p:len(seq[p]))):
                    take[p]=min(len(seq[p]),left//(5-g));left-=take[p]
                z=[retain(t,num,w,cont) for t,num in zip(seq,take)]
                outputs[n].append(pack_lists(z,n))
            w[ids]=CLASSIC[ids]
    return outputs
def main():
    terms()
    report={'hash':hashlib.sha256(CLASSIC.tobytes()).hexdigest(),'fit_pairs_per_train_row':15999,'fit_pairs_at_eval':16000}
    with ProcessPoolExecutor(max_workers=5) as ex:
        chunks=list(ex.map(worker,[(a,a+1000) for a in range(0,16000,1000)]))
    for width in (192,384):
        pairs=[v for c in chunks for v in c[width]]
        x=np.stack([v[0] for v in pairs])
        l=np.array([v[1] for v in pairs],np.int32)
        ref=np.load(V3/f'train_clean_{width}.npz')
        assert x.shape==(16000,width) and (x[:,0]==101).all() and (x[np.arange(len(x)),l-1]==102).all()
        assert (l<=ref['l']).all() and (l>=6).all()
        file=DEST/f'train_select_{width}.npz'
        assert not file.exists()
        np.savez(file,x=x,l=l)
        report[str(width)]=dict(mean=l.mean(),changed=int(np.any(x!=ref['x'],axis=1).sum()),sha=hashlib.sha256(x.tobytes()).hexdigest())
    write(ROOT/'exports/prepare.json',report)
    print(report,flush=True)
if __name__=='__main__':main()
