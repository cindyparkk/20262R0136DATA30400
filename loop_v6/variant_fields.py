"""Does a word distinguish an item from its closest catalog alternatives?
Compute a separate neighborhood kernel with each tested word removed from the dot.
"""
from safe import *
from local_kernel import (sparse,pair,normalize,sp,digest,parts,saved,read,standard,cross,
                          threadpool_limits,base,paired)
from seller_language import shuffle
from scipy.special import logsumexp
from wide_groups import training_only
from aligned_audit import restrict
import gc
KEY='variant_fields'
PAPERS=['https://arxiv.org/abs/2410.02779','https://nlp.stanford.edu/IR-book/html/htmledition/inverse-document-frequency-1.html']
MODES=('text','direct','random','context','hidden','both')
CUTOFF=.24
PRIOR=.05

def source():
    return dict(code={k:sha(ROOT/(k+'.py')) for k in (KEY,'seller_language','local_kernel',
            'stack_folds','selected_counts','prob_compare')},lexical=sha(V1/'feature.py'),papers=PAPERS)

def clean(a):
    a=a.tocsr()
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    assert a.has_canonical_format and np.isfinite(a.data).all()
    return a

def field(a):
    a=clean(a.astype('f4'))
    assert a.indices.dtype==a.indptr.dtype==np.int32
    return a

def links(a,batch=128):
    # One-sided kernel support only shrinks when a term is masked. Do not renormalize.
    n=a.shape[0]
    assert a.min()>=0
    r=a.T.tocsr()
    blocks=[]
    for l in range(0,n,batch):
        if l%(batch*8)==0:guard()
        z=(a[l:l+batch]@r).tocsr()
        z.data=np.maximum(0.,z.data-CUTOFF)
        z.eliminate_zeros()
        z.setdiag(0,l)
        blocks.append(clean(z))
    e=clean(sp.vstack(blocks))
    assert e.shape==(n,n) and not e.diagonal().any() and not (e!=e.T).nnz
    return e

def corrections(a,fields,e):
    # For a given item and word, compute the exact decrease in kernel mass
    # and its part contributed by neighbors containing the word in each field.
    n=a.shape[0]
    out=[[] for _ in range(1+len(fields))]
    for l in range(0,n,128):
        if l%1024==0:guard()
        s=e[l:l+128]
        src,dst=s.nonzero()
        pieces=[[] for _ in out]
        for i in range(0,len(dst),8192):
            k=slice(i,i+8192)
            x=src[k];y=dst[k]
            val=clean(a[x+l].multiply(a[y]))
            gain=np.repeat(s.data[k],np.diff(val.indptr))
            val.data=gain**2-np.maximum(0.,gain-val.data)**2
            reduce=sp.csr_matrix((np.ones(len(x)),(x,np.arange(len(x)))),shape=(s.shape[0],len(x)))
            pieces[0].append(reduce@val)
            for j,f in enumerate(fields):pieces[j+1].append(reduce@val.multiply(f[y]))
        for p,b in zip(out,pieces):
            p.append(sum(b,sp.csr_matrix((s.shape[0],a.shape[1]),dtype='f8')))
    return [clean(sp.vstack(p)) for p in out]

def scores(f,m,p,loss,part):
    # A match is most informative when it is absent in most alternatives.
    # Missing a near-universal word carries independent negative evidence.
    # A product without neighbors receives zero for both features.
    assert f.shape==p.shape==loss.shape==part.shape
    o=clean(p-part)
    o.data=np.maximum(o.data,0.)
    o.eliminate_zeros()
    missed=clean(o-o.multiply(f))
    own=clean(o.multiply(f))
    remainder=clean(loss-part)
    mass=clean(own+remainder.multiply(f))
    surplus=clean(f.multiply(m[:,None])-mass)
    assert surplus.min()>-1.e-7 and remainder.min()>-1.e-7
    own.data=np.log1p(own.data/PRIOR)
    total=clean(f.multiply(m[:,None])-loss.multiply(f))
    total.data=np.log1p(np.maximum(0.,total.data)/PRIOR)
    novelty=clean(total-own)
    ix,jx=missed.nonzero()
    if len(ix):
        other=m[ix]-missed.data-loss[ix,jx].A1
        assert other.min()>-1.e-7
        missed.data=np.log1p(missed.data/(PRIOR+np.maximum(0.,other)))
    assert novelty.min()>-1.e-7
    novelty.data=np.maximum(0.,novelty.data)
    return field(novelty),field(missed)

def context(emit):
    guard()
    fields=[sparse(k).astype('f8') for k in ('doc','title')]
    a=clean(normalize(fields[1]+.55*fields[0]))
    mask=[clean(f.sign()) for f in fields]
    assert a.shape[0]==50000
    e=links(a)
    g=e.power(2)
    mass=g.sum(1).A1
    proof=dict(n=len(mass),nonempty=int((mass>0).sum()),edges=int(e.nnz),
            weights=digest(g.data),links=digest(g.indices),threshold=CUTOFF,prior=PRIOR)
    emit('structure',proof['nonempty'],proof['edges'])
    loss,*part=corrections(a,mask,e)
    emit('corrections',loss.nnz)
    assert loss.nnz>0 and all(u.nnz>0 for u in part)
    return sparse('q'),mask,g,mass,loss,part,proof

def collect(ctx,sets,emit):
    guard()
    q,mask,g,mass,loss,part,proof=ctx
    output={k:np.empty((*cand.shape,12),'f4') for k,(_,cand) in sets.items()}
    for k,(rows,cand) in sets.items():
        output[k][:,:,0]=np.log1p(mass[cand])
        output[k][:,:,1]=np.log1p(np.diff(g.indptr)[cand])
    def compute(j,d):
        for k,(rows,cand) in sets.items():
            guard()
            output[k][:,:,j]=pair(q,d,rows,cand)[:,:,0]
        emit('field',j)
    empty=sp.csr_matrix(loss.shape,dtype='f8')
    for j,f in enumerate(mask):
        compute(j+2,field(f))
        present=clean(g@f)
        for h,(subtract,word) in enumerate(((empty,empty),(loss,part[j]))):
            pos,neg=scores(f,mass,present,subtract,word)
            compute(4+4*h+2*j,pos)
            compute(5+4*h+2*j,neg)
            del pos,neg
        del present
        gc.collect()
    assert all(np.isfinite(v).all() and v.min()>=0 and not np.array_equal(v[:,:,4:8],v[:,:,8:]) for v in output.values())
    return output

def fold(tag,z,proof,emit):
    guard()
    t=meta('train')
    tr,h,ids=parts(tag)
    rows=t['idx'][h]
    y=t['target'][h]
    assert not np.intersect1d(t['target'][tr],y).size
    u=saved(tag)[0]
    v=read('window_fold',tag,tr,h,ids)
    data=base(rows,ids,u,v)
    parent=get(EXP/f'local_kernel_{tag}.json')
    assert digest(data)==parent['base'] and digest(ids)==parent['candidates']
    order=np.random.default_rng(71808).permutation(len(y))
    ranks={}
    summary={}
    controls=np.concatenate((data,z[:,:,:4]),axis=2)
    extras=[None,None,shuffle(z[:,:,4:]),z[:,:,4:8],z[:,:,8:],z[:,:,4:]]
    truth=ids==y[:,None]
    kept=truth.any(1)
    for k,e in zip(MODES,extras):
        guard()
        a=data if k=='text' else controls if k=='direct' else np.concatenate([controls,e],axis=2)
        pred,fits=cross(standard(a)[order],ids[order],y[order])
        pred=pred[np.argsort(order)]
        assert np.isfinite(pred).all()
        nll=logsumexp(pred[kept],axis=1)-pred[truth]
        ranks[k]=np.take_along_axis(ids,np.argsort(-pred,axis=1,kind='stable')[:,:10],axis=1)
        hits=r10(ranks[k],y)
        if k=='text':assert hits==parent['counts']['text'] and fits==parent['models']['text']
        summary[k]=dict(hits=hits,nll=float(nll.mean()),width=a.shape[2],models=fits,score=digest(pred))
        emit('fold',tag,k,hits,round(float(nll.mean()),6))
    for k in MODES:
        for m in ('text','direct','random'):summary[k]['vs_'+m]=paired(ranks[k],ranks[m],y)
    p=EXP/(KEY+'_'+tag+'.json')
    obj=dict(n=len(y),kept=int(kept.sum()),source=source(),structure=proof,fit=digest(tr),held=digest(h),
             tag=tag,parent=sha(EXP/f'local_kernel_{tag}.json'),signals=digest(z),arms=summary)
    if p.exists():assert get(p)==obj
    else:save(p,obj)

def test():
    guard()
    rng=np.random.default_rng(9716)
    x=rng.random((42,55))*(rng.random((42,55))<.37)
    x[-1]=0.
    x[1]=x[0]
    h=normalize(x)
    a=sp.csr_matrix(h)
    e=links(a,7)
    target=np.maximum(h@h.T-CUTOFF,0.)
    np.fill_diagonal(target,0.)
    assert np.allclose(e.toarray(),target)
    flags=[a.sign(),sp.csr_matrix((x>.58).astype('f8'))]
    loss,*part=corrections(a,flags,e)
    g=e.power(2)
    mass=g.sum(1).A1
    for j,f in enumerate(flags):
        hit,missing=scores(f,mass,clean(g@f),loss,part[j])
        one,zero=hit.toarray(),missing.toarray()
        for t in range(h.shape[1]):
            tmp=h.copy()
            tmp[:,t]=0.
            weights=np.maximum(tmp@tmp.T-CUTOFF,0.)**2
            np.fill_diagonal(weights,0.)
            u=f[:,t].toarray().ravel()
            pos=weights@u
            neg=weights@(1.-u)
            assert np.allclose(one[:,t],u*np.log1p(neg/(PRIOR+pos)),atol=1.e-6)
            assert np.allclose(zero[:,t],(1.-u)*np.log1p(pos/(PRIOR+neg)),atol=1.e-6)
        no=sp.csr_matrix(f.shape,dtype='f8')
        one,zero=scores(f,mass,clean(g@f),no,no)
        y=f.toarray()
        assert np.allclose(one.toarray(),y*np.log1p((target**2@(1.-y))/(PRIOR+target**2@y)),atol=1.e-6)
        assert np.allclose(zero.toarray(),(1.-y)*np.log1p((target**2@y)/(PRIOR+target**2@(1.-y))),atol=1.e-6)
    p=rng.permutation(len(x))
    assert np.allclose(links(a[p]).toarray(),target[p][:,p])
    assert links(a[-1:]).nnz==0
    print(KEY,'PASS masked and unmasked algebra, exclusion, empty rows, duplicates and permutation',flush=True)

if __name__=='__main__':
    guard()
    training_only()
    restrict()
    test()
    tags=sys.argv[1:]
    if tags!=['test']:
        assert tags and len(tags)==len(set(tags)) and set(tags)<=set('0123')
        now=time.monotonic()
        def emit(*args):print(KEY,round(time.monotonic()-now,1),*args,flush=True)
        with threadpool_limits(1,user_api='blas'):
            ctx=context(emit)
            t=meta('train')
            sets={}
            for tag in tags:
                _,h,ids=parts(tag)
                sets[tag]=(t['idx'][h],ids)
            out=collect(ctx,sets,emit)
            proof=ctx[-1]
            del sets,ctx
            gc.collect()
            for tag in tags:fold(tag,out[tag],proof,emit)
        emit('DONE',len(tags))
