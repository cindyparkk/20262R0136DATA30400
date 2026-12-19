"""Can a catalog's language and formatting predict the years of its reviews?

Every product, including a training product, is predicted out of sample.
Only review years enter the model. No date or item identifier is used as a key for matching.
"""
from safe import *
from feature import get as matrix
from tree_seven import start
from sklearn.preprocessing import normalize
import scipy.sparse as sp
import re

KEY='trial_period'
SOURCES=['https://ciir.cs.umass.edu/pubfiles/ir-277.pdf']
HYPOTHESIS='Does a cross-fitted model of review year given catalog wording improve retrieval?'

def prepare():
    raw=get(BASE/'data/train_gold.json')
    # Extract years only for the training and development partitions.
    ix=np.concatenate([meta('train')['idx'],meta('valid')['idx']])
    year=np.full((len(raw),5),np.nan)
    for i in ix:
        year[i]=[np.datetime64(int(u['timestamp']),'ms').astype('datetime64[Y]').astype(int)+1970
                 for u in raw[i]['reviews']]
    del raw
    assert np.isfinite(year[ix]).all()
    cat=get(BASE/'data/catalog.json')
    def format_stats(s):
        n=len(s)
        return [np.log1p(n),np.log1p(len(s.split())),float(not n),
            np.log1p(sum(ch.isupper() for ch in s)),np.log1p(sum(ch.isdigit() for ch in s)),
            np.log1p(sum(ord(ch)>127 for ch in s)),np.log1p(s.count('|')),
            np.log1p(s.count('-')),np.log1p(s.count(':')),np.log1p(s.count('!')),
            np.log1p(s.count(',')),np.log1p(s.count('(')),np.log1p(s.count('/')),
            np.log1p(s.count('\n')),np.log1p(len(re.findall(r'\b[A-Z]{3,}\b',s)))]
    form=np.asarray([sum((format_stats(o[f]) for f in ('title','features','description','store')),[])
                     for o in cat],dtype='float32')
    form=np.clip((form-form.mean(0))/(form.std(0)+.1),-4.,4.)*.085
    x=sp.hstack([matrix('title'),.8*matrix('doc'),.75*matrix('store'),
                  .50*matrix('description'),.55*matrix('features'),sp.csr_matrix(form)],format='csr')
    x=normalize(x)
    folds=np.random.default_rng(67501).permutation(50000)%4
    return x,year,folds

def ridge(x,y,test,lam=1.65):
    # Independent parallel conjugate-gradient solves for centered ridge predictions.
    center=y.mean(0)
    resid=y-center
    search=resid.copy()
    coeff=np.zeros_like(resid)
    norm0=(resid**2).sum(0)
    xt=x.T.tocsr()
    for i in range(19):
        v=x@(xt@search)+lam*search
        step=norm0/(search*v).sum(0).clip(1.e-12)
        coeff+=search*step
        resid-=v*step
        n=(resid**2).sum(0)
        search=resid+search*(n/norm0.clip(1.e-12))
        norm0=n
    return test@(xt@coeff)+center

def describe(year):
    y=year-2019.
    cut=np.array([2015,2017,2019,2020,2021,2022])
    return np.column_stack([np.mean(y,axis=1),np.min(y,axis=1),np.max(y,axis=1),
                         np.log1p(np.ptp(y,axis=1)),(year[:,:,None]<=cut).mean(1)]).astype('float32')

def features(ctx,t,fit,rows,a):
    x,year,part=ctx
    assert len(fit) in (12000,16000)
    assert not np.intersect1d(t['idx'][fit],rows).size
    products=t['target'][fit]
    response=describe(year[t['idx'][fit]])
    assert np.isfinite(response).all()
    pred=np.full((50000,10),np.nan,dtype='float32')
    for b in range(4):
        guard()
        keep=part[products]!=b
        hold=np.flatnonzero(part==b)
        assert not np.intersect1d(products[keep],hold).size
        pred[hold]=ridge(x[products[keep]],response[keep],x[hold])
    assert np.isfinite(pred).all()
    obs=describe(year[rows])
    p=pred[a]
    z=obs[:,None,:]-p
    res=[]
    for j in [0,1,2,3]:
        res.extend([p[:,:,j],z[:,:,j],np.abs(z[:,:,j])])
    res.extend([np.linalg.norm(z[:,:,4:],axis=2),np.abs(z[:,:,4:]).sum(2),
                np.maximum(z[:,:,2],0)+np.maximum(-z[:,:,1],0)])
    def prob(c):
        u=np.maximum.accumulate(np.clip(c[...,4:],0,1),axis=-1)
        return np.diff(u,axis=-1,prepend=0.,append=1.).astype('float32')
    prob_q=prob(obs)[:,None]
    prob_p=prob(p)
    res.extend([(prob_q*np.log(.025+prob_p)).sum(-1),np.sqrt(prob_q*prob_p).sum(-1),
                (prob_q*prob_p).sum(-1)])
    return np.stack(res,axis=-1).astype('float32')

if __name__=='__main__':start(sys.modules[__name__])
