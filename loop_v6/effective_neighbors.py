"""Factor the density feature into product and query effects and audit neighborhood shapes."""
from relative_pairs import (guard,training_only,restrict,check,context,meta,R,EXP,Path,get,sha,
    np,sp,clean,normalize,labels,support,products,parts,saved,read,base,standard,paired,logsumexp,
    threadpool_limits,shuffle,save,digest,cross_save,r10,os,sys,time,gc)
import relative_pairs as rel
import reference_density as rd
from taxonomy_fit import tree
from safe import ROOT

import category_reference as cr
KEY='effective_neighbors'
PAPERS=['https://arxiv.org/abs/1907.07387',*cr.PAPERS]
NEAR=(8,32,96)
FIELDS=cr.FIELDS+('count','qcount','uncorrected','entropy','maxmass','avg','near8','near32','near96',
               'spacing8','spacing32','spacing96','matchcount')
MODES=('text','plain','global','both','product','uncorrected','concentration','distances','match',
       'shuffled','extra','shape','complete','same','crossed')
def origin():
    return dict(code=sha(Path(__file__)),prior=cr.origin(),papers=PAPERS,fields=list(FIELDS),k=list(NEAR))

def shape(x):
    assert x.data.min(initial=0)>=0 and x.data.max(initial=0)<1.001
    # Use all ties for mass, and only distances for the order statistics.
    # Each row is zero padded when fewer than 96 entries have any overlap.
    mat=np.zeros((x.shape[0],NEAR[-1]),dtype=np.float32)
    for j in range(len(mat)):
        a=x.data[x.indptr[j]:x.indptr[j+1]]
        n=min(len(a),mat.shape[1])
        if n:mat[j,:n]=np.sort(a)[::-1][:n]
    radius=np.sqrt(np.maximum(2.*(1.-mat),1.e-6))
    # The inverse local dimension avoids singularities for a tied neighborhood.
    diff=[np.log(radius[:,k-1:k]/radius[:,:k]).mean(1) for k in NEAR]
    return np.column_stack([mat.mean(1),*[mat[:,k-1] for k in NEAR],*diff])

def counts(x):
    # For a unit L2 vector, squared L1 is inverse Simpson concentration.
    return x.sum(1).A1.astype('f8')**2

def features(u,v,left,right,cls,parents,ii,jj):
    basic=cr.features(u,v,left,right,cls,parents,ii,jj)
    a=rd.scaled(u,left,'dual')
    b=rd.scaled(v,right,'dual')
    cs=counts(a)[ii]
    ds=counts(b)[jj]
    assert np.allclose(basic[:,3],np.sqrt(cs*ds)/len(cls),atol=1e-6)
    norm=normalize(b,norm='l1')
    entropy=norm.copy()
    entropy.data*=-np.log(entropy.data)
    h=np.exp(entropy.sum(1).A1)*(b.getnnz(1)>0)
    peak=norm.max(axis=1).toarray().ravel()
    dist=shape(v)
    out=np.column_stack([basic,np.sqrt(ds),np.sqrt(cs),np.sqrt(counts(rel.project(v,1)))[jj],
                         np.sqrt(h[jj]),peak[jj],dist[jj],np.abs(np.sqrt(cs)-np.sqrt(ds))])
    assert out.shape==(len(ii),len(FIELDS)) and np.isfinite(out).all()
    return out
def select(z):
    assert z.shape[-1]==2*len(FIELDS)
    def cols(names,sides=(0,1)):
        return z[:,:,[side*len(FIELDS)+FIELDS.index(k) for side in sides for k in names]]
    first=('linear','cubic')
    strong=first+('leaf','global','cosine','exclusive')
    mass=('count','uncorrected','entropy','maxmass')
    gaps=('avg','near8','near32','near96','spacing8','spacing32','spacing96')
    more=mass+gaps+('matchcount',)
    return [None,cols(first),cols(first+('global',)),cols(strong),cols(first+('count',)),cols(first+('uncorrected',)),
            cols(first+mass),cols(first+gaps),cols(first+('count','matchcount')),
            np.dstack((cols(strong),shuffle(cols(more)))),cols(strong+mass),cols(strong+gaps),cols(strong+more),
            np.dstack((cols(strong),cols(more,(0,)))),np.dstack((cols(strong),cols(more,(1,))))]

def test():
    guard()
    rng=np.random.default_rng(5842)
    y=np.repeat(np.arange(6),5)
    parents=np.array([[0,0,0,0,1,1],[0,0,1,1,2,2]])
    x,d=[sp.csr_matrix(normalize(rng.random((30,22)))) for _ in range(2)]
    left,right=rd.banks(x,d)
    u=support(x[:8],x,9)
    v=support(d[8:15],d,9)
    ii,jj=np.indices((8,7)).reshape(2,-1)
    z=features(u,v,left,right,y,parents,ii,jj)
    basic=cr.features(u,v,left,right,y,parents,ii,jj)
    assert np.array_equal(z[:,:len(cr.FIELDS)],basic)
    p=rng.permutation(len(ii))
    assert np.allclose(z[p],features(u,v,left,right,y,parents,ii[p],jj[p]))
    out=select(np.tile(z.reshape(8,7,len(FIELDS)),(1,1,2)))
    assert len(out)==len(MODES)
    prev=cr.select(np.tile(basic.reshape(8,7,-1),(1,1,2)))
    for k in ('plain','global','both'):assert np.array_equal(out[MODES.index(k)],prev[cr.MODES.index(k)])
    trial=sp.csr_matrix(np.vstack([np.ones(125),np.eye(1,125),np.zeros(125)]))
    assert np.allclose(counts(normalize(trial)),[125,1,0])
    shape0=shape(trial)
    assert np.isfinite(shape0).all() and np.allclose(shape0[[0,2],4:],0.)
    assert np.allclose(shape(trial[:,rng.permutation(125)]),shape0)
    print(KEY,'synthetic PASS',flush=True)

def build(ctx,t,fit,rows,cand,emit):
    guard()
    q,d,group=ctx
    parents=tree(fit)
    train=t['idx'][fit]
    prod=t['target'][fit]
    check(cand)
    assert len(fit) in (12000,16000) and cand.shape==(len(rows),200)
    assert not np.intersect1d(rows,train).size and len(np.unique(prod))==len(prod)
    result=np.zeros((*cand.shape,2*len(FIELDS)),'f4')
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
        penalty=rd.banks(x,z)
        for j,(qa,da) in enumerate([(x,z),(z,x)]):
            u=support(q[rows],qa)
            v=support(d[docs],da)
            emit('links',b,j,u.nnz,v.nnz)
            result[ii,jj,j*len(FIELDS):(j+1)*len(FIELDS)]=features(u,v,penalty[j],penalty[1-j],y,parents,ii,inv)
            del u,v
        seen[ii,jj]+=1
        proof.append(dict(block=b,fit=len(use),pairs=len(ii),assignment=digest(fit[use]),
                         categories=digest(y),banks=[digest(w) for w in penalty]))
        gc.collect()
    assert (seen==1).all() and np.isfinite(result).all()
    return result,proof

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
    reference=get(EXP/f'category_reference_{tag}.json')
    assert proof==reference['structure']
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
        if k in ('plain','global','both'):
            exact=reference['arms'][k]
            assert hits==exact['hits'] and info==exact['models'] and digest(pred)==exact['score']
        summary[k]=dict(hits=hits,nll=float(nll.mean()),width=b.shape[2],models=info,score=digest(pred))
        emit('fold',tag,k,hits,round(float(nll.mean()),6))
    for k in MODES:
        for m in ('text','plain','global','both','shuffled'):summary[k]['vs_'+m]=paired(ranks[k],ranks[m],y)
    save(dest,dict(n=len(y),kept=int(kept.sum()),source=origin(),structure=proof,fit=digest(tr),held=digest(h),
       tag=tag,parent=sha(EXP/f'category_reference_{tag}.json'),signals=digest(z),arms=summary))
    emit('DONE',len(summary))

if __name__=='__main__':
    training_only();restrict()
    test()
    if sys.argv[1:]!=['test']:
        assert 1<=len(sys.argv[1:])<=4 and all(k in ('0','1','2','3') for k in sys.argv[1:])
        with threadpool_limits(limits=1,user_api='blas'):
            ctx=context()
            for tag in sys.argv[1:]:fold(ctx,tag)
