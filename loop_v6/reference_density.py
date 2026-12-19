"""Debias similarity to training examples using only their nonself neighborhoods.
No product in the candidate's catalog block can affect the reference statistics.
"""
from relative_pairs import (guard,training_only,restrict,check,context,meta,R,EXP,Path,get,sha,
    np,sp,clean,normalize,labels,support,products,parts,saved,read,base,standard,paired,logsumexp,
    threadpool_limits,shuffle,save,digest,cross_save,r10,os,sys,time,gc)
import relative_pairs as rel
KEY='reference_density'
PAPERS=['https://arxiv.org/abs/2112.12777','https://aclanthology.org/2023.emnlp-main.652/']
K=96
LOCAL=10
TEMP=25.
MODES=('text','plain','shuffle','placebo','local','dual','inverse','joint','combined','category','residual')

def origin():
    return dict(code=sha(Path(__file__)),relative=rel.origin(),k=K,nearest=LOCAL,
                temperature=TEMP,papers=PAPERS)
def estimate(x,y,k=LOCAL):
    assert x.shape==y.shape and x.shape[0]>k
    # The corresponding pair is excluded for both within-side and opposite-side banks.
    trans=y.T.tocsr()
    result=[]
    for i in range(0,x.shape[0],192):
        guard()
        a=(x[i:i+192]@trans).toarray()
        assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1.001
        r=np.arange(len(a))
        a[r,i+r]=-np.inf
        assert np.isneginf(a).sum()==len(a)
        top=np.partition(a,-k,axis=1)[:,-k:]
        z=logsumexp(TEMP*a,axis=1)-np.log(a.shape[1]-1)
        result.append(np.column_stack([top.mean(1),z]))
    out=np.vstack(result)
    assert np.isfinite(out).all() and out.shape==(x.shape[0],2)
    return out
def banks(x,d):
    return [np.hstack([estimate(u,u),estimate(u,v)]) for u,v in ((x,d),(d,x))]
def scaled(x,pen,mode):
    w=x.copy()
    if mode=='plain':return clean(normalize(w))
    u,v,l,m=pen[w.indices].T
    if mode=='local':w.data=np.maximum(0,w.data-.5*u)
    elif mode=='dual':w.data=np.maximum(0,w.data-.25*(u+l))
    elif mode=='inverse':w.data*=np.exp(-.5*(v+m))
    else:raise AssertionError(mode)
    return clean(normalize(clean(w)))
def features(u,v,left,right,cls,ii,jj):
    proj,p=labels(cls)
    out=[]
    # Keep the same 96 references in all arms so only the weights differ.
    for mode in ('plain','placebo','local','dual','inverse'):
        f='dual' if mode=='placebo' else mode
        a=scaled(u,left[p] if mode=='placebo' else left,f)
        b=scaled(v,right[p] if mode=='placebo' else right,f)
        score=products(a,b,ii,jj)
        out.append(score)
        if mode=='plain':
            out.append(products(rel.project(u,3),rel.project(v,3),ii,jj))
        if mode=='dual':
            cat=products(clean(a@proj),clean(b@proj),ii,jj)
            out.extend([cat,score-cat])
    data=np.stack(out,1)
    assert data.shape==(len(ii),8) and np.isfinite(data).all()
    return data
def build(ctx,t,fit,rows,cand,emit):
    guard()
    q,d,group=ctx
    train=t['idx'][fit]
    prod=t['target'][fit]
    check(cand)
    assert len(fit) in (12000,16000) and cand.shape==(len(rows),200)
    assert not np.intersect1d(rows,train).size and len(np.unique(prod))==len(prod)
    result=np.zeros((*cand.shape,16),'f4')
    seen=np.zeros(cand.shape,'i1')
    proof=[]
    for b in range(3):
        guard()
        use=np.flatnonzero(group[prod]!=b)
        ii,jj=np.nonzero(group[cand]==b)
        docs,inv=np.unique(cand[ii,jj],return_inverse=True)
        inv=inv.ravel()
        assert not np.intersect1d(docs,prod[use]).size and np.array_equal(docs[inv],cand[ii,jj])
        y=t['category'][fit[use]]
        x=q[train[use]]
        z=d[prod[use]]
        emit('reference',b,len(use),len(ii),len(docs))
        penalty=banks(x,z)
        for j,(qa,da) in enumerate([(x,z),(z,x)]):
            u=support(q[rows],qa)
            v=support(d[docs],da)
            emit('links',b,j,u.nnz,v.nnz)
            result[ii,jj,8*j:8*j+8]=features(u,v,penalty[j],penalty[1-j],y,ii,inv)
            del u,v
        seen[ii,jj]+=1
        proof.append(dict(block=b,fit=len(use),pairs=len(ii),assignment=digest(fit[use]),
                         categories=digest(y),banks=[digest(w) for w in penalty]))
        gc.collect()
    assert (seen==1).all() and np.isfinite(result).all()
    return result,proof
def select(z):
    def cols(*keys):
        return z[:,:,[k+side for side in (0,8) for k in keys]]
    plain=cols(0,1)
    return [None,plain,np.dstack([plain,shuffle(cols(3,4,7))]),cols(0,1,2),cols(0,1,3),cols(0,1,4),
            cols(0,1,7),cols(0,1,3,4,7),cols(0,1,3,4,5,6,7),cols(0,1,5),cols(0,1,6)]
def test():
    guard()
    rng=np.random.default_rng(382)
    q,d=[normalize(rng.random((27,15))) for _ in range(2)]
    x,z=[sp.csr_matrix(w) for w in (q,d)]
    a,b=banks(x,z)
    for j,matrix in enumerate((q@q.T,q@d.T)):
        ref=np.stack([np.delete(row,i) for i,row in enumerate(matrix)])
        assert np.allclose(a[:,2*j],np.sort(ref,1)[:,-10:].mean(1))
        assert np.allclose(a[:,1+2*j],np.log(np.exp(TEMP*ref).mean(1)))
    i,j=np.indices((7,8)).reshape(2,-1)
    u=support(x[:7],x,8)
    v=support(z[7:15],z,8)
    y=np.repeat([0,1,2],9)
    g=features(u,v,a,b,y,i,j)
    plain=rel.related(u,v,y,i,j)
    assert np.array_equal(g[:,:2],plain[:,[2,6]])
    assert np.allclose(g[:,4],g[:,5]+g[:,6])
    p=rng.permutation(len(i))
    assert np.allclose(g[p],features(u,v,a,b,y,i[p],j[p]))
    empty=u*0.
    for k in ('local','dual','inverse'):assert not scaled(empty,a,k).nnz
    print(KEY,'synthetic PASS',flush=True)

def fold(ctx,tag):
    guard()
    start=time.monotonic()
    key=KEY+'_'+tag
    dest=EXP/(key+'.json')
    assert not dest.exists() and not (R/key).exists()
    (R/key).mkdir(mode=0o700)
    def emit(*v):print(key,round(time.monotonic()-start,1),*v,flush=True)
    t=meta('train')
    tr,h,ids=parts(tag)
    rows=t['idx'][h]
    y=t['target'][h]
    assert not np.intersect1d(t['target'][tr],y).size
    u=saved(tag)[0]
    v=read('window_fold',tag,tr,h,ids)
    a=base(rows,ids,u,v)
    parent=get(EXP/f'local_kernel_{tag}.json')
    assert digest(a)==parent['base'] and digest(ids)==parent['candidates']
    z,proof=build(ctx,t,tr,rows,ids,emit)
    order=np.random.default_rng(71808).permutation(len(y))
    ranks={}
    summary={}
    truth=ids==y[:,None]
    kept=truth.any(1)
    reference=get(EXP/f'relative_pairs_{tag}.json')
    assert all({k:v for k,v in x.items() if k!='banks'}==r for x,r in zip(proof,reference['structure']))
    for k,e in zip(MODES,select(z),strict=True):
        guard()
        b=a if e is None else np.concatenate((a,e),axis=2)
        pred,info=cross_save(standard(b)[order],ids[order],y[order],R/key,k)
        pred=pred[np.argsort(order)]
        assert np.isfinite(pred).all()
        nll=logsumexp(pred[kept],axis=1)-pred[truth]
        ranks[k]=np.take_along_axis(ids,np.argsort(-pred,axis=1,kind='stable')[:,:10],1)
        hits=r10(ranks[k],y)
        if k=='text':assert hits==parent['counts']['text'] and info==parent['models']['text']
        if k=='plain':
            exact=reference['arms']['paired']
            assert hits==exact['hits'] and info==exact['models'] and digest(pred)==exact['score']
        summary[k]=dict(hits=hits,nll=float(nll.mean()),width=b.shape[2],models=info,score=digest(pred))
        emit('fold',tag,k,hits,round(float(nll.mean()),6))
    for k in MODES:
        for m in ('text','plain','placebo'):summary[k]['vs_'+m]=paired(ranks[k],ranks[m],y)
    save(dest,dict(n=len(y),kept=int(kept.sum()),source=origin(),structure=proof,fit=digest(tr),held=digest(h),
       tag=tag,parent=sha(EXP/f'relative_pairs_{tag}.json'),signals=digest(z),arms=summary))
    emit('DONE',len(summary))

if __name__=='__main__':
    training_only();restrict()
    test()
    if sys.argv[1:]!=['test']:
        assert 1<=len(sys.argv[1:])<=4 and all(k in ('0','1','2','3') for k in sys.argv[1:])
        with threadpool_limits(limits=1,user_api='blas'):
            ctx=context()
            for tag in sys.argv[1:]:fold(ctx,tag)
