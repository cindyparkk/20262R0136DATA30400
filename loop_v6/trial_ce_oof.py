"""Feed cross-fitted adapter scores into the ranking learner. No full-train scores on train rows."""
from safe import *
from tree_seven import start
from compact_cache import arr
import trial_joint
KEY='trial_ce_oof'
SOURCES=trial_joint.SOURCES+['https://arxiv.org/abs/2106.09685',
  'https://cs.uwaterloo.ca/~jimmylin/publications/Pradeep_etal_ECIR2022.pdf']
HYPOTHESIS='Can the ranker learn when to use a cross-encoder by using strictly OOF logits?'

def load_block(which,ids):
    key='crossfit_'+which
    path=D/(key+'.npy')
    cfg=get(EXP/(key+'.json'))
    assert cfg['which']==which and cfg['sha']==sha(path) and cfg['script']==sha(ROOT/'small_ce.py')
    assert cfg['parameters']==1585920 and len(cfg['history'])==3
    assert cfg['cand']==hashlib.sha256(ids.tobytes()).hexdigest()
    assert (cfg['fit'],cfg['q'])==((16000,2000) if which=='valid' else (12000,4000))
    if which=='valid':assert sha(R/key/'weights.pt')==cfg['saved']
    z=np.load(path).astype('float32')
    assert z.shape==ids.shape and np.isfinite(z).all()
    return z

def audit():
    guard()
    from small_ce import split_data, negatives
    from evaluate import paired
    t=meta('train')
    folds=np.load(V1/'cache/folds.npy')
    seen=np.zeros(len(t['idx']),np.int32)
    reports=[]
    for name in ['0','1','2','3','valid']:
        guard()
        iq,y,q,ids=split_data(name)
        z=load_block(name,ids)
        cfg=get(EXP/('crossfit_'+name+'.json'))
        assert cfg['negative_sha']==hashlib.sha256(negatives(iq,y).tobytes()).hexdigest()
        assert not np.intersect1d(iq,q).size
        if name=='valid':
            truth=meta('valid')['target']
            assert np.all(seen==1)
        else:
            sel=folds==int(name)
            assert np.array_equal(t['idx'][sel],q)
            seen[sel]+=1
            truth=t['target'][sel]
        assert not np.intersect1d(y,truth).size
        top=np.take_along_axis(ids,np.argsort(-z,axis=1,kind='stable')[:,:10],axis=1)
        reports.append(dict(which=name,train=len(iq),n=len(q),hits=r10(top,truth),overlap=0,
                            covered=int((ids==truth[:,None]).sum()),skips=sum(u['skips'] for u in cfg['history'])))
    print('crossfit audit',reports,flush=True)
    assert not (EXP/'crossfit_audit.json').exists()
    save(EXP/'crossfit_audit.json',dict(reports=reports,source=sha(ROOT/'small_ce.py'),rows=int(seen.sum())))

def prepare():
    stamp=get(EXP/'crossfit_audit.json')
    assert stamp['source']==sha(ROOT/'small_ce.py') and stamp['rows']==16000
    return trial_joint.prepare()

def features(ctx,t,fit,rows,cand):
    guard()
    if len(rows)==2000:
        assert len(fit)==16000 and np.array_equal(rows,meta('valid')['idx'])
        a=stage()
        z=load_block('valid',a['lam'])
        order=np.take_along_axis(np.argsort(a['lam'],axis=1),np.argsort(np.argsort(cand,axis=1),axis=1),1)
        assert np.array_equal(np.take_along_axis(a['lam'],order,1),cand)
        z=np.take_along_axis(z,order,axis=1)
        base=arr(D/'valid_base.npy')
    else:
        folds=np.load(V1/'cache/folds.npy')
        f=int(np.setdiff1d(np.arange(4),np.unique(folds[fit])).item())
        assert np.array_equal(rows,t['idx'][folds==f]) and np.array_equal(fit,np.flatnonzero(folds!=f))
        z=load_block(str(f),cand)
        base=np.load(V1/'cache'/f'fold{f}_features.npy',mmap_mode='r')
    def standard(x):return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1.e-6)
    rank=np.sort(z,axis=1)
    rel=standard(z)
    gap=z-rank[:,-1:]
    prob=np.exp(gap)
    prob=prob/prob.sum(1,keepdims=True)
    new=[z,gap,rel,z-rank[:,-10:-9],z-rank[:,-30:-29],prob,
         (z-np.median(z,axis=1,keepdims=True))/(rank[:,-50:-49]-rank[:,49:50]).clip(.05)]
    for col in [0,34,36,58]:
        a=standard(base[:,:,col])
        new.extend([rel-a,rel+a])
    joint=trial_joint.features(ctx,t,fit,rows,cand)
    return np.concatenate([joint,np.stack(new,axis=-1).astype('float32')],axis=-1)

if __name__=='__main__':
    if sys.argv[1:]==['audit']:audit()
    else:start(sys.modules[__name__])
