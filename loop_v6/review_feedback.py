"""Measure how well a catalog predicts review-level feedback distributions."""
from safe import *
from year_kernel import (old,solve,digest,rotation,threadpool_limits,parts,read,
                         standard,cross,paired,embed,evidence)
from local_kernel import base
from complement_audit import stats,training_only,restrict
import year_kernel

KEY='review_feedback'
PAPER='https://aisel.aisnet.org/misq/vol34/iss1/11/'
def sources():
    return dict(code={k:sha(ROOT/(k+'.py')) for k in
                (KEY,'year_kernel','trial_period','trial_calendar','lexical_map','prob_compare',
                 'stack_folds','complement_audit','local_kernel')},papers=[PAPER,*year_kernel.PAPERS])


def observations(year,rows):
    guard()
    raw=get(BASE/'data/train_gold.json')
    v=np.full((*year.shape,4),np.nan,'f8')
    for i in rows:
        for j,r in enumerate(raw[i]['reviews']):
            v[i,j]=((float(r['rating'])-4)/1.4,float(r['verified_purchase']),
                    np.log1p(r['helpful_vote']),np.log1p(len(r['text'].split())))
    assert np.isfinite(v[rows]).all() and v[rows].shape==(len(rows),5,4)
    return v

def nuisance(year,a,fit):
    # Predict votes and probability of receiving any vote from review properties.
    # Calendar and text-length effects can vary with polarity and purchase status.
    assert a.shape==(*year.shape,4) and year.shape[1]==5
    s,v,h,w=a.transpose(2,0,1)
    l=(w-4)/1.25
    d=((year.astype('f8')-2019)/4).clip(-3,3)
    x=np.stack([np.ones_like(s),d,d*d,l,l*l,l*d,s,s*s,v,v*d,v*l,v*s,s*d,s*l,
                (s<0).astype('f8'),np.abs(s),np.maximum(0,d),np.maximum(0,l)],-1)
    y=np.stack([h,h>0],axis=2)
    u=x[fit].reshape(-1,x.shape[2])
    b=y[fit].reshape(-1,2)
    coef=np.linalg.solve(u.T@u+np.eye(u.shape[1])*5,u.T@b)
    r=y-x@coef
    return np.stack([s,v*2-1,h,l,r[:,:,0],2*r[:,:,1]],2),coef

def moments(z):
    # All review statistics are invariant to the order of the five records.
    assert z.ndim==3 and z.shape[1:]==(5,6) and np.isfinite(z).all()
    mu=z.mean(1)
    centered=z-mu[:,None]
    cov=(centered.transpose(0,2,1)@centered)/5.
    basic=np.column_stack([mu[:,:4],np.sqrt(np.diagonal(cov[:,:4,:4],axis1=1,axis2=2).clip(min=0))])
    adj=np.column_stack([mu[:,4:],np.sqrt(np.diagonal(cov[:,4:,4:],axis1=1,axis2=2).clip(min=0)),
                         cov[:,0,4],cov[:,1,4],cov[:,3,4],cov[:,0,1]])
    assert basic.shape==adj.shape==(len(z),8)
    return np.column_stack((basic,basic**2,adj,adj**2)).astype('f4')

def fields(p,q,i,j):
    parts=[]
    for lo in (0,16):
        u=p[j,lo:lo+8]
        v=q[i,lo:lo+8]
        var=(p[j,lo+8:lo+16]-u*u).clip(.05,20.)
        diff=(u-v)**2
        dev=diff/var+np.log(var)
        parts.append(np.column_stack([diff[:,:2].mean(1),diff[:,2:4].mean(1),diff[:,4:].mean(1),
                     dev[:,:4].mean(1),dev[:,4:].mean(1),(u*v).mean(1)]))
    return np.column_stack(parts)

def panel(ctx,events,t,tr,rows,ids):
    guard()
    (_,year,part),mat=ctx
    check(ids)
    assert not np.intersect1d(t['idx'][tr],rows).size
    assert len(tr) in (12000,16000) and ids.shape==(len(rows),200)
    q=embed(year[rows])
    out=np.empty((*ids.shape,34),'f4')
    count=np.zeros(ids.shape,'u1')
    proofs=[]
    for fold in range(4):
        guard()
        use=tr[part[t['target'][tr]]!=fold]
        products=t['target'][use]
        i,j=np.nonzero(part[ids]==fold)
        cand,inv=np.unique(ids[i,j],return_inverse=True)
        assert not np.intersect1d(products,cand).size and len(use)>.7*len(tr)
        p=rotation(t['category'][use],4172+fold)
        row=t['idx'][use]
        chosen=np.r_[row,rows]
        z,_=nuisance(year[chosen],events[chosen],np.arange(len(use)))
        f=moments(z[:len(use)])
        obs=moments(z[len(use):])
        y=embed(year[row])
        k=mat[np.ix_(products,use)]
        assert np.allclose(k,k.T,atol=1.e-5)
        a,b=solve(k,np.column_stack([y,f,f[p]]))
        del k
        pred=np.empty((len(cand),a.shape[-1]),a.dtype)
        for pos in range(0,len(cand),1024):
            guard()
            block=slice(pos,pos+1024)
            pred[block]=mat[np.ix_(cand[block],use)]@a+b
        out[i,j,:10]=evidence(pred[:,:202],q,i,inv.ravel())
        for n,est in enumerate(np.split(pred[:,202:],2,axis=1)):
            out[i,j,10+n*12:22+n*12]=fields(est,obs,i,inv.ravel())
        count[i,j]+=1
        proofs.append(dict(n=len(use),input=digest(use),items=len(cand),overlap=0,
                           moved=int((p!=np.arange(len(p))).sum())))
        print(KEY,'partition',fold,len(use),len(i),flush=True)
    assert np.isfinite(out).all() and (count==1).all()
    return out,proofs

def probe(ctx,events,tag):
    guard()
    t=meta('train')
    tr,h,ids=parts(tag)
    assert not np.intersect1d(t['target'][tr],t['target'][h]).size
    rows=t['idx'][h]
    signal=base(rows,ids,*[read(k,tag,tr,h,ids) for k in ('strict','window_fold')])
    ref=get(EXP/('year_kernel_'+tag+'.json'))
    assert digest(signal)==ref['base'] and digest(ids)==ref['candidates']
    with threadpool_limits(4,user_api='blas'):
        prior=old.features(ctx[0],t,tr,rows,ids)
        assert digest(prior)==ref['old']
        z,proof=panel(ctx,events,t,tr,rows,ids)
        assert proof==ref['partitions']
    perm=np.random.default_rng(71808).permutation(len(rows))
    y=t['target'][h]
    fixed=np.concatenate([signal,prior[:,:,[2,5,8,11,12,15,16]]],axis=2)
    values={'year':z[:,:,:10],'shuffled':np.concatenate((z[:,:,:10],z[:,:,22:]),axis=2),
            'basic':z[:,:,:16],'adjusted':np.concatenate((z[:,:,:10],z[:,:,16:22]),axis=2),
            'joint':z[:,:,:22]}
    result={};ranks={}
    with threadpool_limits(1,user_api='blas'):
        for k,v in values.items():
            guard()
            x=standard(np.concatenate([fixed,v],2))
            pred,models=cross(x[perm],ids[perm],y[perm])
            info,rank=stats(pred[np.argsort(perm)],ids,y)
            if k=='year':assert info['hits']==ref['counts']['joint']
            ranks[k]=rank
            info.update(models=models,vs_year=paired(rank,ranks['year'],y))
            result[k]=info
            print(KEY,tag,k,info['hits'],round(info['nll'],6),flush=True)
    obj=dict(source=sources(),tag=tag,dependency=sha(EXP/('year_kernel_'+tag+'.json')),
             candidates=digest(ids),data=digest(signal),prior=digest(prior),proof=proof,
             extra=digest(z),results=result,vs_shuffle=paired(ranks['joint'],ranks['shuffled'],y))
    path=EXP/(KEY+'_'+tag+'.json')
    guard()
    if path.exists():assert get(path)==obj
    else:save(path,obj)


def test():
    guard()
    rng=np.random.default_rng(50314)
    y=rng.integers(2004,2024,(96,5))
    a=rng.normal(size=(96,5,4))
    a[:,:,1]=a[:,:,1]>0
    a[:,:,2]=np.abs(a[:,:,2])
    fit=np.arange(72)
    z,c=nuisance(y,a,fit)
    p=rng.permutation(5)
    assert np.allclose(moments(z),moments(nuisance(y[:,p],a[:,p],fit)[0]),atol=1e-6)
    a[72:]=0
    zz,cc=nuisance(y,a,fit)
    assert np.array_equal(c,cc) and np.array_equal(z[:72],zz[:72]) and not np.allclose(z,zz)
    i,j=np.indices((len(z),len(z))).reshape(2,-1)
    v=moments(z)
    b=fields(v,v,i,j)
    assert b.shape==(len(i),12) and np.isfinite(b).all()
    assert np.all(b[i==j][:,[0,1,2,6,7,8]]==0)
    print(KEY,'PASS exchangeability, held-out isolation and finite scores',flush=True)

if __name__=='__main__':
    training_only()
    restrict()
    test()
    if sys.argv[1:]!=['test']:
        assert sys.argv[1:] and all(s in ('0','1','2','3') for s in sys.argv[1:])
        ctx=year_kernel.context()
        q=observations(ctx[0][1],meta('train')['idx'])
        for tag in sys.argv[1:]:probe(ctx,q,tag)
        print(KEY,'DONE',len(sys.argv)-1,flush=True)
