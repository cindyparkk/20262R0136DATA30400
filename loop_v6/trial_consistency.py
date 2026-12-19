"""Peer review likelihoods from training-only term statistics, ordered by evidence rather than input position."""
from safe import *
from tree_seven import start
from feature import get as sparse,pair
from trial_term import odds
import trial_joint
KEY='trial_consistency'
SOURCES=trial_joint.SOURCES+['https://arxiv.org/abs/1711.09174']
HYPOTHESIS='Separate likelihood and agreement of five reviews can distinguish isolated from shared evidence.'

def prepare():
    joint=trial_joint.prepare()
    single=sparse('single')
    single.data.fill(1.)
    return joint,single

def features(ctx,t,fit,rows,cand):
    guard()
    joint,single=ctx
    base=trial_joint.features(joint,t,fit,rows,cand)
    (raw,docs),_=joint
    per=[single[rows*5+i] for i in range(5)]
    assert (sum(per)!=raw[rows]).nnz==0
    train=raw[t['idx'][fit]]
    idx=np.arange(len(rows),dtype=np.int32)
    output=[]
    for d in docs[:2]:
        guard()
        weight,omission=odds(train,d[t['target'][fit]])
        penalty=(d@omission)[cand]/5.
        values=[]
        for one in per:
            weighted=one.copy()
            weighted.data*=weight[weighted.indices]
            val=pair(weighted,d,idx,cand)[:,:,0]
            values.append(val+penalty)
        scores=np.stack(values,axis=0)
        z=((scores-scores.mean(2,keepdims=True))/(.5+scores.std(2,keepdims=True))).clip(-6.,6.)
        ordered=np.sort(z,axis=0)
        # Avoid input-order effects at ties by crediting all tied scores at fixed thresholds.
        top10=np.partition(z,190,axis=2)[:,:,190:191]
        top30=np.partition(z,170,axis=2)[:,:,170:171]
        live=z.std(2,keepdims=True)>.02
        centered=scores-scores.max(2,keepdims=True)
        mass=np.exp(centered)
        prob=mass/mass.sum(2,keepdims=True)
        output.extend([ordered[-1],ordered[-2],ordered[2],ordered[0],
            ordered[1:4].mean(0),np.maximum(z,0).sum(0),np.minimum(z,0).sum(0),
            np.sum((z>=top10)&live,0),np.sum((z>=top30)&live,0),
            np.log1p(100.*prob).sum(0),prob.mean(0),np.sort(prob,axis=0)[-2],
            (scores.sum(0)-scores.max(0)),np.maximum(scores,0.).sum(0)])
        # Model query ambiguity by dropping any one review and checking the remaining four.
        missing=scores.sum(0,keepdims=True)-scores
        close=missing-missing.max(2,keepdims=True)
        output.extend([close.max(0),close.min(0),close.std(0)])
    return np.concatenate([base,np.stack(output,axis=-1).astype('float32')],axis=-1)
if __name__=='__main__':start(sys.modules[__name__])
