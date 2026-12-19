"""Compact train-only test of whether conditional token scores add information."""
from safe import *
from nested import digest
from evaluate import paired
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import prob_masks

def fit(x,target):
    # Fit a conditional choice model for this query panel, penalizing coefficients.
    assert x.shape[:2]==target.shape and target.max()==1
    good=target.any(1)
    x=np.ascontiguousarray(x[good],np.float64)
    y=target[good].astype('float64')
    assert (y.sum(1)==1).all()
    def objective(w):
        z=x@w
        l=logsumexp(z,axis=1,keepdims=True)
        r=np.exp(z-l)-y
        g=np.einsum('ij,ijk->k',r,x)+2*w
        return l.sum()-np.sum(z*y)+w@w,g
    params=minimize(objective,np.zeros(x.shape[-1]),method='L-BFGS-B',jac=True,
        options={'ftol':1.e-11,'maxiter':250})
    assert params.success and np.isfinite(params.x).all()
    return params.x

def cross(x,ids,y):
    n=len(ids)//2
    out=np.zeros(ids.shape,np.float64)
    fitted=[]
    for first in (True,False):
        held=np.arange(len(ids))<n if first else np.arange(len(ids))>=n
        tr=~held
        assert not np.intersect1d(y[held],y[tr]).size
        truth=ids[tr]==y[tr,None]
        w=fit(x[tr],truth)
        out[held]=x[held]@w
        fitted.append(dict(n=int(truth.any(1).sum()),width=len(w),hash=digest(w)))
    return out,fitted

def stats(score,ids,y):
    pred=np.take_along_axis(ids,np.argsort(-score,axis=1,kind='stable')[:,:10],1)
    assert np.isfinite(score).all()
    return r10(pred,y),pred

def evidence(z):
    from trial_ce_oof import load_block
    from trial_relation import load
    _,take,select,candidates=prob_masks.split()
    y=meta('train')['target'][select]
    ids=candidates[take]
    assert ids.shape==(1024,200) and z.shape==(*ids.shape,6)
    assert np.isfinite(z).all()
    one=load_block('0',candidates)[take]
    two=load('0',candidates)[0][take]
    def scale(v):
        v=v.astype('float64')
        return ((v-v.mean(1,keepdims=True))/v.std(1,keepdims=True).clip(.01)).clip(-6.,6.)
    x=scale(np.concatenate((one[:,:,None],two[:,:,None],z),axis=2))
    hits={};top={};models={}
    for k,v in [('coverage',z[:,:,0]),('logprob',z[:,:,2]),('noncopy',z[:,:,4])]:
        hits[k],top[k]=stats(v,ids,y)
    with threadpool_limits(limits=1,user_api='blas'):
        for width,name in [(2,'two'),(4,'literal'),(8,'conditional')]:
            q,info=cross(x[:,:,:width],ids,y)
            hits[name],top[name]=stats(q,ids,y)
            models[name]=info
    return dict(counts=hits,covered=int((ids==y[:,None]).any(1).sum()),models=models,
            vs_literal=paired(top['conditional'],top['literal'],y),
            vs_ce=paired(top['conditional'],top['two'],y),
            vs_copy=paired(top['logprob'],top['coverage'],y),n=len(y),pairs=ids.size)

def synthetic():
    rng=np.random.default_rng(39)
    ids=np.arange(200*80).reshape(80,200)
    y=ids[:,0].copy();y[::8]=-1-np.arange(len(y[::8]))
    x=rng.normal(size=(*ids.shape,5))
    x[:,0,0]+=5
    with threadpool_limits(limits=1,user_api='blas'):
        z,r=cross(x,ids,y)
        assert all(a['n']==35 for a in r)
        p=rng.permutation(200)
        z2,_=cross(x[:,p],ids[:,p],y)
        assert np.allclose(z[:,p],z2,atol=1.e-7)
        c=y.copy();c[:40]=ids[:40,1]
        z3,_=cross(x,ids,c)
        assert np.array_equal(z3[:40],z[:40])
        assert stats(z,ids,y)[0]>60

def check():
    guard()
    synthetic()
    path=D/'prob_screen.npy'
    cfg=get(EXP/'prob_screen.json')
    assert cfg['sha']==sha(path) and cfg['audit']==sha(EXP/'prob_masks.json')
    assert cfg['source']==sha(ROOT/'prob_screen.py') and cfg['scorer']==sha(Path(__file__))
    assert cfg['result']==evidence(np.load(path))
    print('probability check',cfg['result']['counts'],cfg['result']['vs_literal'])
if __name__=='__main__':
    if sys.argv[1:]==['test']:
        synthetic()
        print('train-only split, missing targets, held-out independence and permutation PASS')
    elif sys.argv[1:]==['check']:check()
    else:raise ValueError()
