"""Cross-fitted relative representations, separating category consensus from paired alignment."""
from safe import *
from paired_space import context
from variant_fields import (parts,digest,read,saved,base,standard,paired,logsumexp,
                         threadpool_limits,training_only,restrict,shuffle,normalize,sp,clean)
from slot_mask import cross_save
import gc
KEY='relative_pairs'
K=96
PAPERS=['https://arxiv.org/abs/2209.15430','https://arxiv.org/abs/2210.01738']
MODES=('text','shuffled','category','placebo','paired','within','crossed','joined','all')

def origin():
    return dict(code={n:sha(ROOT/(n+'.py')) for n in (KEY,'paired_space','slot_mask','variant_fields','local_kernel',
                'selected_counts','prob_compare','stack_folds')},papers=PAPERS,k=K,blocks=3,lexical=sha(V1/'feature.py'))

def support(x,ref,k=K):
    guard()
    assert x.shape[1]==ref.shape[1] and 0<k<ref.shape[0]
    basis=ref.T.tocsr()
    blocks=[]
    for pos in range(0,x.shape[0],256):
        if pos%2048==0:guard()
        a=(x[pos:pos+256]@basis).toarray()
        assert np.isfinite(a).all() and a.min()>=0 and a.max()<1.001
        # Keep all ties exactly at the threshold, independent of source order.
        v=np.partition(a,-k,axis=1)[:,-k:]
        a[a<v.min(1,keepdims=True)]=0
        blocks.append(sp.csr_matrix(a))
    return clean(sp.vstack(blocks,format='csr'))

def project(a,power):
    x=a.copy()
    x.data**=power
    return clean(normalize(x))

def products(x,y,ii,jj):
    out=np.empty(len(ii),'f4')
    for j in range(0,len(ii),8192):
        if j%(8192*16)==0:guard()
        s=slice(j,j+8192)
        out[s]=x[ii[s]].multiply(y[jj[s]]).sum(1).A1
    return out

def labels(y):
    _,index,count=np.unique(y,return_inverse=True,return_counts=True)
    index=index.ravel()
    mat=sp.csr_matrix(((1/np.sqrt(count[index])).astype('f4'),(np.arange(len(y)),index)),shape=(len(y),len(count)))
    rng=np.random.default_rng(12355)
    order=np.arange(len(y))
    for k in range(len(count)):
        rows=rng.permutation(np.flatnonzero(index==k))
        order[rows]=np.roll(rows,1)
    assert np.array_equal(np.sort(order),np.arange(len(y))) and np.array_equal(y[order],y)
    return mat,order

def related(u,v,y,ii,jj):
    cas,sh=labels(y)
    assert u.shape[1]==v.shape[1]==len(y)
    out=[]
    for power in (1,3):
        x=project(u,power)
        d=project(v,power)
        # Project onto category means with A A^T, then normalize the within-category residual.
        q=clean(x@cas)
        r=clean(d@cas)
        same=products(x,d,ii,jj)
        cat=products(q,r,ii,jj)
        null=products(x,clean(d[:,sh]),ii,jj)
        def scale(a,b):
            w=a.multiply(a).sum(1).A1-b.multiply(b).sum(1).A1
            return np.sqrt(w.clip(.001))
        within=(same-cat)/(scale(x,q)[ii]*scale(d,r)[jj])
        assert np.isfinite(within).all() and np.abs(within).max()<=1.001
        out.extend([cat,null,same,within])
    return np.stack(out,1)

def build(ctx,t,fit,rows,cand,emit):
    guard()
    assert len(fit) in (12000,16000) and cand.shape==(len(rows),200)
    q,d,group=ctx
    train=t['idx'][fit]
    prod=t['target'][fit]
    check(cand)
    assert not np.intersect1d(rows,train).size and len(np.unique(prod))==len(prod)
    result=np.zeros((*cand.shape,16),'f4')
    visited=np.zeros(cand.shape,'i1')
    proof=[]
    for b in range(3):
        guard()
        use=np.flatnonzero(group[prod]!=b)
        ii,jj=np.nonzero(group[cand]==b)
        docs,inv=np.unique(cand[ii,jj],return_inverse=True)
        inv=inv.ravel()
        assert not np.intersect1d(docs,prod[use]).size
        assert np.array_equal(docs[inv],cand[ii,jj])
        y=t['category'][fit[use]]
        left=q[train[use]]
        right=d[prod[use]]
        emit('block',b,len(use),len(ii),len(docs))
        for j,(qa,da) in enumerate([(left,right),(right,left)]):
            u=support(q[rows],qa)
            v=support(d[docs],da)
            emit('links',b,j,u.nnz,v.nnz)
            result[ii,jj,8*j:8*j+8]=related(u,v,y,ii,inv)
            del u,v
        visited[ii,jj]+=1
        proof.append(dict(block=b,fit=len(use),pairs=len(ii),assignment=digest(fit[use]),categories=digest(y)))
        gc.collect()
    assert (visited==1).all() and np.isfinite(result).all()
    return result,proof

def test():
    guard()
    g=np.random.default_rng(1121)
    x=normalize(g.random((7,8)).astype('f4'))
    y=normalize(g.random((12,8)).astype('f4'))
    m=normalize(g.random((8,8)).astype('f4'))
    n=normalize(g.random((8,8)).astype('f4'))
    cls=np.repeat([0,1,2,3],[1,2,2,3])
    i,j=np.indices((7,12)).reshape(2,-1)
    u=support(sp.csr_matrix(x),sp.csr_matrix(m),4)
    v=support(sp.csr_matrix(y),sp.csr_matrix(n),4)
    out=related(u,v,cls,i,j)
    A,_=labels(cls)
    P=(A@A.T).toarray()
    assert np.allclose(P@P,P,atol=1.e-6)
    for offset,power in ((0,1),(4,3)):
        l=normalize(u.toarray()**power);r=normalize(v.toarray()**power)
        assert np.allclose((l@r.T)[i,j],out[:,offset+2],atol=1.e-6)
        assert np.allclose((l@P@r.T)[i,j],out[:,offset],atol=1.e-6)
        s=l-l@P;t=r-r@P
        a=lambda z:z/np.linalg.norm(z,axis=1,keepdims=True).clip(np.sqrt(.001))
        assert np.allclose((a(s)@a(t).T)[i,j],out[:,offset+3],atol=2.e-5)
    perm=g.permutation(len(i))
    assert np.allclose(related(u,v,cls,i[perm],j[perm]),out[perm])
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
    extras=(None,shuffle(z),z[:,:,::4],z[:,:,1::4],z[:,:,2::4],z[:,:,3::4],z[:,:,8:],
            z[:,:,[0,2,3,4,6,7,8,10,11,12,14,15]],z)
    for k,e in zip(MODES,extras):
        guard()
        b=a if e is None else np.concatenate((a,e),axis=2)
        pred,info=cross_save(standard(b)[order],ids[order],y[order],R/key,k)
        pred=pred[np.argsort(order)]
        assert np.isfinite(pred).all()
        nll=logsumexp(pred[kept],axis=1)-pred[truth]
        ranks[k]=np.take_along_axis(ids,np.argsort(-pred,axis=1,kind='stable')[:,:10],1)
        hits=r10(ranks[k],y)
        if k=='text':assert hits==parent['counts']['text'] and info==parent['models']['text']
        summary[k]=dict(hits=hits,nll=float(nll.mean()),width=b.shape[2],models=info,score=digest(pred))
        emit('fold',tag,k,hits,round(float(nll.mean()),6))
    for k in MODES:
        for m in ('text','category','placebo'):summary[k]['vs_'+m]=paired(ranks[k],ranks[m],y)
    save(dest,dict(n=len(y),kept=int(kept.sum()),source=origin(),structure=proof,fit=digest(tr),held=digest(h),
       tag=tag,parent=sha(EXP/f'local_kernel_{tag}.json'),signals=digest(z),arms=summary))
    emit('DONE',len(summary))

if __name__=='__main__':
    training_only();restrict()
    test()
    if sys.argv[1:]!=['test']:
        assert len(sys.argv)==2 and sys.argv[1] in ('0','1','2','3')
        with threadpool_limits(limits=1,user_api='blas'):
            fold(context(),sys.argv[1])
