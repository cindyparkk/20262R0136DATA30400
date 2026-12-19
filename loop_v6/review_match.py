"""Test review-level alignment of sparse and dense scores inside training folds."""
from safe import *
from local_kernel import (context,parts,standard,source,graphs,ridge,fields,threadpool_limits,
    saved,read,base,paired,cross,digest)
from complement_audit import stats
from aligned_audit import restrict
from wide_groups import training_only
from feature import get as sparse,pair
from trial_views import read as views
KEY='review_match'
PAPERS=['https://papers.nips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html',
        'https://proceedings.mlr.press/v97/lee19d.html']

def sources():
    return dict(code={k:sha(ROOT/(k+'.py')) for k in (KEY,'view_dual','trial_views','mlm_fields',
                'complement_audit')},lexical=sha(V1/'lexical.py'),clean=sha(BASE/'contrast_v3/clean.py'),
                kernel=source(),views=sha(EXP/'view_audit.json'),papers=PAPERS)

def dictionaries():
    one=sparse('single')
    agg=sparse('bm_q')
    assert one.shape==(agg.shape[0]*5,agg.shape[1])
    return one,agg,sparse('doc'),sparse('title')

def gather(ctx,tag):
    guard()
    one,total,doc,title=ctx
    fit,h,cand=parts(tag)
    t=meta('train')
    assert not np.intersect1d(fit,h).size
    v,rec=views(tag,cand)
    assert rec['held']==digest(h) and rec['trained']==digest(fit) and rec['candidates']==digest(cand)
    if tag=='valid':
        rows=meta('valid')['idx']
        ids=stage()['cand']
        order=np.take_along_axis(np.argsort(cand,axis=1),np.argsort(np.argsort(ids,axis=1),axis=1),axis=1)
        assert np.array_equal(np.take_along_axis(cand,order,1),ids)
        v=np.take_along_axis(v,order[:,:,None],1)
    else:
        assert tag in ('0','1','2','3')
        rows=t['idx'][h]
        ids=cand
    assert not np.intersect1d(rows,t['idx'][fit]).size
    assert (sum(one[5*rows+j].sign() for j in range(5))!=total[rows]).nnz==0
    # clean.pack_lists computes allocation by length, then emits reviews in input order.
    # view_dual.separate and the lexical 'single' rows preserve this same order.
    feats=[]
    for a in (doc,title):
        guard()
        z=np.stack([pair(one,a,(5*rows+j).astype('i4'),ids)[:,:,0] for j in range(5)],axis=2)
        feats.append(z)
    raw=np.stack([*feats,v[:,:,1:]],axis=-1)
    assert raw.shape==(*ids.shape,5,3) and np.isfinite(raw).all()
    return raw,dict(views=sha(EXP/('view_'+tag+'.json')),tag=tag,fit=digest(fit),held=digest(h),
                    n=len(h),scores=digest(raw),candidates=digest(ids))

def derange(n,seed):
    rng=np.random.default_rng(seed)
    idx=np.arange(5)
    # Random nonzero cyclic shift of a random ordering, preserving entire columns.
    order=np.argsort(rng.random((n,5)),1)
    b=np.take_along_axis(order,(idx[None]+rng.integers(1,5,(n,1)))%5,1)
    p=np.take_along_axis(b,np.argsort(order,1),1)
    assert np.all(p!=idx) and np.all(np.sort(p,axis=1)==idx)
    return p

def scramble(a,p):
    c=a.copy()
    c[:,:,:,2]=np.take_along_axis(a[:,:,:,2],p[:,None,:],2)
    return c

def scale(x):
    return ((x-x.mean(1,keepdims=True))/np.maximum(.01,x.std(1,keepdims=True))).clip(-6,6)

def separate(z):
    return np.concatenate((z.mean(2),z.std(2),z.max(2),z.min(2)),axis=2)

def linked(z):
    sparse=(z[...,0]+z[...,1])*.5
    dense=z[...,2]
    joint=.5*(sparse+dense)
    return np.stack([np.mean(sparse*dense,2),np.minimum(sparse,dense).mean(2),
                     np.minimum(sparse,dense).max(2),joint.max(2),joint.min(2),
                     np.mean(np.tanh(sparse)*np.tanh(dense),2)],axis=2)

def features(ctx,tag,rows,ids,x,raw):
    guard()
    q,d=ctx
    normalized=scale(raw)
    residual=np.empty_like(raw)
    z=np.empty((*ids.shape,14),'f4')
    for i,c in enumerate(ids):
        if i%128==0:guard()
        if i%1000==0:print(KEY,tag,'panel',i,flush=True)
        r=rows[i]
        g,_=graphs(d[c],q.indices[q.indptr[r]:q.indptr[r+1]])
        a=ridge(g)
        z[i]=fields(a,x[i].astype('f8'))
        v=normalized[i].reshape(200,-1).astype('f8')
        residual[i]=(v-a@v).reshape(200,5,3)
    p=derange(len(ids),12887+int(tag))
    base0=np.concatenate([x,z],axis=2)
    margins=np.concatenate([base0,separate(normalized),separate(residual)],axis=2)
    return dict(full=base0,marginal=margins,
                shuffled=np.concatenate([margins,linked(scramble(normalized,p)),linked(scramble(residual,p))],axis=2),
                aligned=np.concatenate([margins,linked(normalized),linked(residual)],axis=2))

def run(ctx,tokens,tag):
    guard()
    fit,h,ids=parts(tag)
    t=meta('train')
    rows=t['idx'][h]
    y=t['target'][h]
    assert not np.intersect1d(t['target'][fit],y).size
    source0=get(EXP/('local_kernel_'+tag+'.json'))
    assert source0['source']==source() and source0['candidates']==digest(ids)
    x=base(rows,ids,saved(tag)[0],read('window_fold',tag,fit,h,ids))
    assert digest(x)==source0['base']
    raw,proof=gather(tokens,tag)
    p=np.random.default_rng(71808).permutation(len(y))
    tables=features(ctx,tag,rows,ids,x,raw)
    scores={}
    ranks={}
    for name,a in tables.items():
        guard()
        z,models=cross(standard(a)[p],ids[p],y[p])
        rec,r=stats(z[np.argsort(p)],ids,y)
        if name=='full':
            assert models==source0['models']['full'] and rec['hits']==source0['counts']['full']
        ranks[name]=r
        rec.update(models=models,features=digest(a),vs_full=paired(r,ranks['full'],y))
        scores[name]=rec
        print(KEY,tag,name,rec['hits'],round(rec['nll'],6),flush=True)
    result=dict(tag=tag,source=sources(),proof=proof,results=scores,
        vs_marginal=paired(ranks['aligned'],ranks['marginal'],y),
        vs_shuffled=paired(ranks['aligned'],ranks['shuffled'],y))
    guard()
    path=EXP/(KEY+'_'+tag+'.json')
    if path.exists():assert get(path)==result
    else:save(path,result)

def test():
    guard()
    rng=np.random.default_rng(411)
    a=rng.normal(size=(39,200,5,3))
    p=derange(len(a),51)
    b=scramble(a,p)
    assert np.array_equal(b[:,:,:,:2],a[:,:,:,:2])
    assert np.allclose(separate(b),separate(a)) and not np.allclose(linked(b),linked(a))
    perm=rng.permutation(5)
    idx=rng.permutation(200)
    assert np.allclose(linked(a[:,idx][:,:,perm]),linked(a)[:,idx])
    assert np.isfinite(scale(a*0.)).all()
    assert sources()['kernel']==get(EXP/'local_kernel_0.json')['source']
    print(KEY,'paired shuffle, review invariance, item permutation PASS',flush=True)

if __name__=='__main__':
    guard()
    training_only()
    restrict()
    with threadpool_limits(1,user_api='blas'):
        test()
        tokens=dictionaries()
        if sys.argv[1:]==['test']:
            scores,proof=gather(tokens,'0')
            print(KEY,'OOF alignment PASS',scores.shape,flush=True)
        else:
            assert sys.argv[1:] and all(s in ('0','1','2','3') for s in sys.argv[1:])
            ctx=context()
            for tag in sys.argv[1:]:run(ctx,tokens,tag)
            print(KEY,'DONE',len(sys.argv)-1,flush=True)
