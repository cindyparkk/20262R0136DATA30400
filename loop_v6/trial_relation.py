"""Compare contextual token interactions and a conventional CE, both cross-fitted."""
from safe import *
from tree_seven import start
import trial_ce_oof
KEY='trial_relation'
SOURCES=trial_ce_oof.SOURCES+['https://arxiv.org/abs/1904.07094','https://arxiv.org/abs/1706.06613']
HYPOTHESIS='Can a differently trained cross-encoder contribute after CE logit and lexical conditioning?'
def load(tag,ids):
    key='relation_'+tag
    p=D/(key+'.npy')
    a=get(EXP/(key+'.json'))
    assert a['which']==tag and a['sha']==sha(p) and a['script']==sha(ROOT/'relation.py')
    assert a['parameters']==1662817 and len(a['history'])==3
    assert a['mining']==sha(ROOT/'nested.py')
    assert a['cand']==hashlib.sha256(ids.tobytes()).hexdigest()
    assert (a['fit'],a['q'])==((16000,2000) if tag=='valid' else (12000,4000))
    if tag=='valid':assert sha(R/key/'weights.pt')==a['saved']
    z=np.load(p).astype('float32')
    assert z.shape==ids.shape and np.isfinite(z).all()
    return z,a

def audit():
    guard()
    from nested import data,digest,hard,PAIRS
    from small_ce import split_data
    folds,pool,t=data()
    for c in PAIRS+list('0123'):
        excl=np.isin(folds,[int(k) for k in c])
        used=np.flatnonzero(~excl&(pool==t['target'][:,None]).any(1))
        stamp=get(EXP/f'nested_{c}.json')
        assert stamp['fit']==digest(used) and stamp['held']==digest(np.flatnonzero(excl))
        assert not np.intersect1d(t['target'][used],t['target'][excl]).size
    seen=np.zeros(len(folds),np.int32)
    result=[]
    for tag in ['0','1','2','3','valid']:
        tr,y,q,ids=split_data(tag)
        z,a=load(tag,ids)
        assert digest(hard(tag))==a['negative_sha']
        if tag=='valid':
            assert np.all(seen==1)
            target=meta('valid')['target']
        else:
            ix=folds==int(tag)
            assert np.array_equal(q,t['idx'][ix])
            seen[ix]+=1
            target=t['target'][ix]
        assert not np.intersect1d(tr,q).size and not np.intersect1d(y,target).size
        top=np.take_along_axis(ids,np.argsort(-z,axis=1,kind='stable')[:,:10],1)
        result.append(dict(tag=tag,hits=r10(top,target),n=len(target),skips=sum(b['skips'] for b in a['history'])))
    assert not (EXP/'relation_audit.json').exists()
    save(EXP/'relation_audit.json',dict(results=result,covered=int(seen.sum()),src=sha(ROOT/'relation.py')))
    print('relation audit',result)

def prepare():
    a=get(EXP/'relation_audit.json')
    assert a['covered']==16000 and a['src']==sha(ROOT/'relation.py')
    return trial_ce_oof.prepare()

def features(ctx,t,fit,rows,cand):
    x=trial_ce_oof.features(ctx,t,fit,rows,cand)
    if len(rows)==2000:
        ids=stage()['lam']
        scores,_=load('valid',ids)
        order=np.take_along_axis(np.argsort(ids,axis=1),np.argsort(np.argsort(cand,axis=1),axis=1),1)
        assert np.array_equal(np.take_along_axis(ids,order,1),cand)
        z=np.take_along_axis(scores,order,1)
    else:
        folds=np.load(V1/'cache/folds.npy')
        n=np.setdiff1d(np.arange(4),np.unique(folds[fit])).item()
        assert np.array_equal(rows,t['idx'][folds==n])
        z,_=load(str(n),cand)
    def norm(s):return (s-s.mean(1,keepdims=True))/s.std(1,keepdims=True).clip(.001)
    a=norm(z)
    b=norm(x[:,:,46])
    rank=np.sort(z,axis=1)
    gap=z-rank[:,-1:]
    p=np.exp(gap)
    added=[z,a,gap,z-rank[:,-10:-9],z-rank[:,-30:-29],p/p.sum(1,keepdims=True),a-b,a+b,
           np.minimum(a,b),np.maximum(a,b),np.abs(a-b)]
    return np.concatenate([x,np.stack(added,2).astype('float32')],axis=2)
if __name__=='__main__':
    if sys.argv[1:]==['audit']:audit()
    else:start(sys.modules[__name__])
