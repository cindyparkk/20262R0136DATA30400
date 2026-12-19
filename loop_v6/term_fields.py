"""Memory-only term/candidate evidence, using no vocabulary identifiers as neural inputs."""
from safe import *
from trial_term import prepare, odds, props
import scipy.sparse as sp
from sets_data import build
WIDTH=96
NFEAT=31

def block(ctx,train,fit,rows,ids,x):
    raw,docs=ctx
    guard()
    assert not np.intersect1d(rows,train['idx'][fit]).size
    q=raw[rows]
    w=[];omit=[]
    for d in docs:
        a,b=odds(raw[train['idx'][fit]],d[train['target'][fit]])
        w.append(a)
        omit.append(b)
    # Catalog-wide priors, training-only conditional estimates and local specificity.
    fixed=np.column_stack([props[:,0]/6.,props[:,1:],np.stack(w,axis=1)/6.,
                     np.log1p(-np.stack(omit,axis=1))])
    assert fixed.shape[1]==13
    bag=sp.csr_matrix((np.ones(ids.size,'float32'),ids.astype('int32').ravel(),
                       np.arange(0,ids.size+1,200,dtype='int32')),shape=(len(ids),50000))
    exposed=(bag@docs[0]).multiply(q.sign()).tocsr()
    exposed.sort_indices()
    prob=x[:,:,[0,34,36,58,119]].astype('float32')
    prob=(prob-prob.mean(1,keepdims=True))/(prob.std(1,keepdims=True)+.00001)
    prob=np.exp(1.5*prob.clip(-5,5))
    prob/=prob.sum(1,keepdims=True)
    out=np.zeros((len(ids),WIDTH,NFEAT),np.float32)
    flags=np.zeros((len(ids),WIDTH,200),np.uint8)
    for i in range(len(ids)):
        if i%512==0:guard()
        u=slice(exposed.indptr[i],exposed.indptr[i+1])
        terms=exposed.indices[u]
        if not len(terms):continue
        hits=exposed.data[u]
        s=slice(q.indptr[i],q.indptr[i+1])
        pos=np.searchsorted(q.indices[s],terms)
        assert np.array_equal(q.indices[s][pos],terms)
        freq=q.data[s][pos]
        rel=(.3*props[terms,0]+w[0][terms]+.5*w[1][terms])*np.sqrt(freq)
        select=np.argsort(-rel,kind='stable')[:WIDTH]
        terms=terms[select]
        freq=freq[select]
        size=len(terms)
        extra=[freq/5.,np.sqrt(freq)/2.,np.ones_like(freq)]
        for j,d in enumerate(docs):
            m=d[ids[i]][:,terms].toarray().T
            assert m.shape==(size,200)
            flags[i,:size]|=m.astype('uint8')<<j
            count=m.sum(1)
            if not j:assert np.array_equal(count,hits[select])
            extra.extend([count/200.,np.log(201./(1.+count))/5.])
            if j==0:extra.extend((m@prob[i]).T)
            if j==1:extra.extend((m@prob[i][:,:2]).T)
        out[i,:size]=np.column_stack([fixed[terms],*extra])
    assert np.isfinite(out).all() and np.all((flags==0)|((flags&1)==1))
    return out,flags

def setup():
    guard()
    tr=meta('train')
    fold=np.load(V1/'cache/folds.npy')
    ctx=prepare()
    x,y,v,order=build()
    score=np.empty((len(x),WIDTH,NFEAT),np.float32)
    fields=np.empty((len(x),WIDTH,200),np.uint8)
    p=0
    for j in range(4):
        guard()
        ix=fold==j
        a=np.load(V1/'cache'/f'fold{j}_cand.npy')
        keep=(a==tr['target'][ix,None]).any(1)
        cols=a[keep]
        n=p+len(cols)
        rows=tr['idx'][ix][keep]
        assert np.array_equal(cols[np.arange(len(cols)),y[p:n]],tr['target'][ix][keep])
        score[p:n],fields[p:n]=block(ctx,tr,np.flatnonzero(~ix),rows,cols,x[p:n])
        p=n
        print('term OOF',j,n,flush=True)
    assert p==len(y)
    vs,vf=block(ctx,tr,np.arange(16000),meta('valid')['idx'],stage()['cand'],v)
    print('term prepared',len(y),len(v),int((fields>0).sum()),flush=True)
    return x,y,v,order,score,fields,vs,vf

def main():
    guard()
    path=R/'sets_terms'
    path.mkdir(exist_ok=False)
    data=setup()
    (path/'ready').touch()
    stop=time.monotonic()+1200
    while not (path/'device.json').exists():
        guard()
        if time.monotonic()>stop:raise SystemExit('release idle buffers')
        time.sleep(3)
    launch=get(path/'device.json')
    assert launch['code']==sha(ROOT/'term_deep.py')
    import term_deep
    term_deep.fit(data,launch)
if __name__=='__main__':main()
