"""Use held-out item embeddings to build a second, lexical-independent kernel."""
from safe import *
from local_kernel import (standard,ridge,base,parts,digest,saved,read,paired,fields,
    graphs,context,threadpool_limits,source,cross)
from aligned_audit import restrict
from wide_groups import training_only
from complement_audit import stats
from dataio import M,RUN
from scipy import linalg
KEY='latent_links'
METHODS=('full','shuffled','dense','mixed','white','joint')
PAPER='https://aclanthology.org/2021.findings-emnlp.23/'
def dependencies():
    return dict(script=sha(Path(__file__)),oof=sha(V1/'oof.py'),folds=sha(V1/'cache/folds.npy'),
                text=source(),audit=sha(ROOT/'complement_audit.py'),paper=PAPER)

def centered(x):
    return x-x.mean(axis=0)

def unit(x):
    d=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.min(d)>1.e-10 and np.isfinite(d).all()
    return x/d

def whiten(x):
    # Catalog only. Shrink covariance to limit amplification of noise.
    x=centered(x.astype('f8'))
    a=x.T@x/len(x)
    s,u=linalg.eigh(a,driver='evd')
    assert s.min()>-1.e-9 and s.mean()>0
    scale=.10*s.mean()
    op=(u*(s+scale)**(-.5))@u.T
    return unit(x@op)

def catalog(tag):
    guard()
    assert tag in ('0','1','2','3','valid')
    train,held,ids=parts(tag)
    t=meta('train')
    if tag!='valid':
        m=np.load(V1/'cache/folds.npy')
        assert np.array_equal(held,np.flatnonzero(m==int(tag)))
        assert np.array_equal(train,np.flatnonzero(m!=int(tag)))
        assert not np.intersect1d(t['target'][train],t['target'][held]).size
        proof=get(V1/'exports/folds.json')[int(tag)]
        assert proof['held_sha']==digest(t['target'][held]) and proof['intersection']==0
    else:assert np.array_equal(train,np.arange(16000))
    assert tuple(M)==('mlm','dlm','ltg','nomic')
    sources={}
    vectors=np.empty((2,50000,len(M)*768),np.float32)
    for j,name in enumerate(M):
        guard()
        if tag=='valid':
            root=BASE/'finetune_v1/runs'/name
            rec=root/'result.json'
            vec=root/'best_catalog.npy'
        else:
            root=RUN/name
            rec=root/('fold'+tag+'.json')
            vec=root/('fold'+tag+'_vec.npy')
            report=get(rec)
            assert report['name']==name and report['fold']==int(tag)
            assert (report['train'],report['heldout'])==(12000,4000)
            rank=np.load(root/('fold'+tag+'_pred.npy'))
            check(rank)
            assert report['hits10']==r10(rank,t['target'][held])
        v=np.load(vec,mmap_mode='r')
        assert v.shape==((50000 if tag=='valid' else 54000),768)
        d=v[:50000]
        assert np.isfinite(d).all()
        if tag!='valid':
            ix=np.arange(0,4000,281)
            pred=(v[50000+ix]@d.T)
            pick=np.argpartition(-pred,10,axis=1)[:,:10]
            assert np.mean([len(set(a)&set(b)) for a,b in zip(pick,rank[ix,:10])])>9.5
        sl=slice(j*768,j*768+768)
        vectors[0,:,sl]=unit(centered(d.astype('f8')))*.5
        vectors[1,:,sl]=whiten(d)*.5
        sources[name]=dict(catalog=digest(d),record=sha(rec))
    assert np.allclose(np.linalg.norm(vectors,axis=2),1.,atol=1.e-5)
    return vectors,dict(inputs=sources,fit=digest(train),held=digest(held),catalog=digest(vectors))

def ops(text,d,w,p):
    raw=(d@d.T).astype('f8')
    white=(w@w.T).astype('f8')
    return (ridge(text),ridge((text+raw[p][:,p])*.5),ridge(raw),
            ridge((text+raw)*.5),ridge((text+white)*.5),ridge(text*raw))

def fold(ctx,tag):
    guard()
    fit,h,ids=parts(tag)
    t=meta('train')
    rows=t['idx'][h]
    y=t['target'][h]
    old=get(EXP/('local_kernel_'+tag+'.json'))
    assert old['source']==source() and old['candidates']==digest(ids)
    assert old['held']==digest(h) and old['fit']==digest(fit)
    x=base(rows,ids,saved(tag)[0],read('window_fold',tag,fit,h,ids))
    assert old['base']==digest(x)
    vec,rec=catalog(tag)
    out=np.empty((len(METHODS),len(h),200,14),dtype='f4')
    q,d=ctx
    rng=np.random.default_rng(3650+int(tag))
    for i,c in enumerate(ids):
        if i%128==0:guard()
        if i%1000==0:print(KEY,'panel',tag,i,flush=True)
        r=rows[i]
        g,_=graphs(d[c],q.indices[q.indptr[r]:q.indptr[r+1]])
        for j,a in enumerate(ops(g,vec[0,c],vec[1,c],rng.permutation(200))):
            out[j,i]=fields(a,x[i].astype('f8'))
    assert np.isfinite(out).all()
    p=np.random.default_rng(71808).permutation(len(y))
    results={}
    for mode,v in zip(METHODS,out):
        guard()
        x0=standard(np.concatenate((x,v),axis=2))
        z,models=cross(x0[p],ids[p],y[p])
        info,rank=stats(z[np.argsort(p)],ids,y)
        if mode=='full':
            before=rank
            assert info['hits']==old['counts']['full'] and models==old['models']['full']
        info.update(fit=models,vs_text=paired(rank,before,y),features=digest(v))
        results[mode]=info
        print(KEY,tag,mode,info['hits'],round(info['nll'],6),flush=True)
    guard()
    path=EXP/(KEY+'_'+tag+'.json')
    summary=dict(source=dependencies(),tag=tag,record=rec,panels=digest(ids),results=results,
                 baseline=sha(EXP/('local_kernel_'+tag+'.json')))
    if path.exists():assert get(path)==summary
    else:save(path,summary)

def test():
    rng=np.random.default_rng(291)
    a=rng.standard_normal((200,25))
    a[:,-1]=a[:,0]
    d=unit(centered(a))
    w=whiten(a)
    assert np.allclose(w,whiten(3.5*a+2.))
    assert np.linalg.norm(d-w)>.01
    f=unit(rng.random((200,70)))
    g=f@f.T
    p=rng.permutation(200)
    k=rng.permutation(200)
    z=ops(g,d,w,p)
    other=ops(g[k][:,k],d[k],w[k],np.argsort(k)[p[k]])
    assert len(z)==len(METHODS)
    for b,c in zip(z,other):
        assert np.allclose(b[k][:,k],c) and not b.diagonal().any()
        assert np.allclose(b.sum(1),1.)
    assert not np.allclose(z[1],z[3])
    print(KEY,'rank deficient whitening, permutation and diagonal PASS',flush=True)

if __name__=='__main__':
    guard()
    restrict()
    training_only()
    with threadpool_limits(1,user_api='blas'):
        test()
        if sys.argv[1:]==['test']:
            _,rec=catalog('0')
            print(KEY,'fold provenance PASS',len(rec['inputs']),flush=True)
        else:
            assert sys.argv[1:] and all(k in ('0','1','2','3') for k in sys.argv[1:])
            ctx=context()
            for t in sys.argv[1:]:fold(ctx,t)
            print(KEY,'DONE',len(sys.argv)-1,flush=True)
