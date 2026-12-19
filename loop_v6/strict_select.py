"""Per-outer-fold word importance. Label inputs are restricted before counting.
Training examples also exclude their own match from both sufficient statistics.
"""
from safe import *
from salience import binary
from compress import retain
from clean import pack_lists
from length_audit import tokenizer,queries,catalog
from long_check import generate
from nested import digest
import long_windows as lw

def sources():
    return dict(here={n:sha(ROOT/(n+'.py')) for n in ('strict_select','length_audit','long_check')},
            preprocessing={n:sha(BASE/'contrast_v3'/(n+'.py')) for n in ('salience','compress','clean')},
            raw=sha(BASE/'contrast_v3/cache/train_clean_384.npz'),catalog=sha(BASE/'model/tokenizer.json'))

def build(q,d,fit,products):
    # This function never takes a label for a held query.
    assert len(fit)==len(products)==len(np.unique(fit))==len(np.unique(products))
    a=binary(q[fit])
    docs=binary(d)
    x=a.multiply(docs[products]).tocsr()
    df=docs.sum(0).A1
    bg=df/50000.
    keep=df>=3;keep[:103]=False
    scale=np.minimum(np.log(50001./(1.+df)),6)*keep
    freq=a.sum(0).A1
    match=x.sum(0).A1
    global_w=np.clip((match+1.)/(freq+12.)-bg,0.,1.)*scale
    assert (match<=freq).all() and (freq<=len(fit)).all() and np.isfinite(global_w).all()
    return a,x,freq,match,bg,scale,global_w

def single(state,j,weights):
    a,x,freq,match,bg,scale,global_w=state
    if j<0:
        assert np.array_equal(weights,global_w)
        return np.empty(0,np.int32)
    cols=a.indices[a.indptr[j]:a.indptr[j+1]]
    same=x.indices[x.indptr[j]:x.indptr[j+1]]
    m=match[cols]-np.isin(cols,same).astype('float32')
    weights[cols]=np.clip((m+1.)/(freq[cols]+11.)-bg[cols],0.,1.)*scale[cols]
    return cols

def choose(seq,w,cont):
    quota=[0]*5;left=378
    for p in sorted(range(5),key=lambda p:len(seq[p])):
        quota[p]=min(len(seq[p]),left//(5-p));left-=quota[p]
    return pack_lists([retain(a,b,w,cont) for a,b in zip(seq,quota)],384)[0]

def inputs():
    t=meta('train')
    cache=BASE/'finetune_v1/cache/mlm_ids.npy'
    assert sha(cache)==get(BASE/'finetune_v1/split.json')['mlm']['ids_sha']
    d=np.load(cache,mmap_mode='r')[:50000]
    q=np.load(BASE/'contrast_v3/cache/train_clean_384.npz')['x']
    tok=tokenizer()
    seq=queries(tok,t['idx'])
    assert np.array_equal(np.stack([pack_lists(s,384)[0] for s in seq]),q)
    cont=np.zeros(30528,bool)
    for word,i in tok.get_vocab().items():cont[i]=word.startswith('##')
    return q,d,seq,cont

def fold(fit,held,products,ctx):
    guard()
    assert len(fit)==12000 and len(held)==4000 and np.array_equal(np.sort(np.r_[fit,held]),np.arange(16000))
    q,d,seq,cont=ctx
    stats=build(q,d,fit,products)
    lookup=np.full(len(q),-1,np.int32)
    lookup[fit]=np.arange(len(fit))
    assert np.all(lookup[held]==-1)
    w=stats[-1].copy()
    selected=np.empty(q.shape,np.int32)
    for i,g in enumerate(seq):
        if i%512==0:guard()
        cols=single(stats,lookup[i],w)
        selected[i]=choose(g,w,cont)
        w[cols]=stats[-1][cols]
    lengths=(selected!=0).sum(1)
    assert (lengths<=(q!=0).sum(1)).all() and (lengths>=6).all()
    assert ((selected==102).sum(1)==5).all() and np.all(selected[np.arange(len(q)),lengths-1]==102)
    assert np.array_equal(w,stats[-1])
    p=dict(fit=digest(fit),held=digest(held),training=11999,evaluation=12000,weights=digest(w),
           xfit=digest(selected[fit]),xheld=digest(selected[held]),all=digest(selected))
    return selected,p

def panel(ctx,selected):
    q,_,seq,_=ctx
    tok=tokenizer()
    docs=catalog(tok)
    df=np.zeros(30528,np.int32)
    for d in docs:df[np.unique(d)]+=1
    active=np.zeros(len(df),bool)
    for k in np.flatnonzero(df):
        if k>103 and any(c.isalnum() for c in tok.id_to_token(int(k))):active[k]=True
    w=np.zeros(30528,np.float32)
    w[active]=5.*np.rint(20.*np.maximum(0.,np.log(50001./(1.+df[active]))-1.5))
    raw=np.load(V1/'cache/input.npz')
    d=raw['d']
    assert np.array_equal(raw['dlen'],(d!=0).sum(1)) and d.shape==(50000,256)
    for j,words in enumerate(docs):
        m=min(len(words),255)
        assert np.array_equal(d[j,:m],words[:m]) and d[j,m]==102
    return lw.Blocks(seq,docs,w),q,selected,np.pad(d,((0,0),(1,0)),constant_values=101)

def test():
    guard()
    from view_dual import parts
    ctx=inputs()
    q,d,seq,cont=ctx
    t=meta('train')
    # Diagnostic comparison only. The original full-data table is never read by fit or inference.
    prior=np.load(V4/'cache/train_select_384.npz')['x']
    rec={}
    for tag in '0123':
        fit,held,cand=parts(tag)
        y=t['target'].copy()
        permitted=y[fit].copy()
        y[held]=-1
        st=build(q,d,fit,y[fit])
        sel,p=fold(fit,held,permitted,ctx)
        assert digest(st[-1])==p['weights']
        for j in (0,2345,len(fit)-1):
            w=st[-1].copy()
            single(st,j,w)
            other=build(q,d,np.delete(fit,j),np.delete(permitted,j))[-1]
            assert np.array_equal(w,other)
            assert np.array_equal(choose(seq[fit[j]],other,cont),sel[fit[j]])
        for i in held[::637]:
            assert np.array_equal(choose(seq[i],st[-1],cont),sel[i])
        if tag=='0':
            sample=panel(ctx,sel)
            a=held[:36]
            b=cand[:36,:12]
            x,l,*_=generate(sample,np.repeat(a,12),b.ravel(),'both')
            assert np.array_equal((x!=0).sum(1),l.sum(1))
            del sample
        counts=[int((sel[rows]!=prior[rows]).any(1).sum()) for rows in (fit,held)]
        rec[tag]=dict(proof=p,different=counts)
        print('strict selection',tag,len(fit),len(held),counts,flush=True)
    assert len({v['proof']['weights'] for v in rec.values()})==4
    proof=dict(splits=rec,sources=sources(),original=sha(EXP/'cascade_0.json'),excluded='cascade_0')
    file=EXP/'strict_select.json'
    if not file.exists():save(file,proof)
    assert get(file)==proof
if __name__=='__main__':
    assert sys.argv[1:]==['test']
    test()
