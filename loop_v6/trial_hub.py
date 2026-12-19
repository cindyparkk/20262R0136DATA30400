"""Group-level query-bank normalization. All peer inputs are unlabelled scores only.
Use equal-sized inference groups in each training fold and validation, with no assignments.
"""
from safe import *
import trial_joint
from tree_seven import start
from compact_cache import arr
KEY='trial_hub'
SOURCES=trial_joint.SOURCES+['https://arxiv.org/abs/2112.12777']
HYPOTHESIS='Can learned query-bank features distinguish generally attractive products from specific matches?'
def prepare():return trial_joint.prepare()

def compare(ids,x):
    assert ids.shape==(2000,200) and x.shape[:2]==ids.shape
    check(ids)
    ptr=ids.ravel()
    n=np.bincount(ptr,minlength=50000)[ptr].astype(np.float64)-1.
    out=[]
    for j in (0,34,36,58,53,75,110,119):
        z=x[:,:,j].astype(np.float64)
        z=((z-z.mean(1,keepdims=True))/z.std(1,keepdims=True).clip(.0001)).clip(-5,5)
        z=z.ravel()
        def others(v):return np.bincount(ptr,weights=v,minlength=50000)[ptr]-v
        avg=others(z)/(n+3)
        mass=np.exp(1.5*z)
        lse=np.log((others(mass).clip(0)+3.)/(n+3.))/1.5
        out.extend([z-avg,z-lse,lse])
        for i in [1,100107,len(ptr)-2]:
            mask=ptr==ptr[i]
            mask[i]=False
            assert mask.sum()==n[i]
            assert np.isclose(avg[i],z[mask].sum()/(n[i]+3))
            assert np.isclose(lse[i],np.log((mass[mask].sum()+3)/(n[i]+3))/1.5)
    return np.stack(out,axis=-1).reshape(2000,200,-1).astype('float32')

def features(ctx,t,fit,rows,cand):
    guard()
    joint=trial_joint.features(ctx,t,fit,rows,cand)
    if len(rows)==2000:
        assert np.array_equal(cand,stage()['cand'])
        extra=compare(cand,arr(D/'valid_base.npy'))
    else:
        folds=np.load(V1/'cache/folds.npy')
        seen=np.unique(folds[fit])
        f=int(np.setdiff1d(np.arange(4),seen).item())
        assert np.array_equal(t['idx'][folds==f],rows)
        assert np.array_equal(cand,np.load(V1/'cache'/f'fold{f}_cand.npy'))
        x=np.load(V1/'cache'/f'fold{f}_features.npy',mmap_mode='r')
        order=np.random.default_rng(730+f).permutation(len(rows))
        extra=np.empty((len(rows),200,24),dtype='float32')
        for perm in order.reshape(2,2000):extra[perm]=compare(cand[perm],x[perm])
    return np.concatenate([joint,extra],axis=2)

if __name__=='__main__':start(sys.modules[__name__])
