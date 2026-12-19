"""Retrain the fixed 335-column ranker with near-negative cross-fitted scores."""
from safe import *
from tree_seven import start
from first_swap import first,load_logits
from window_shift import block
from nested import digest
import trial_dualce as old
KEY='trial_close'
SOURCES=old.SOURCES+['https://aclanthology.org/2022.emnlp-industry.56/']
HYPOTHESIS='Does training the ranker on nested near-negative logits improve the fixed dual-CE system?'

def read_fold(i,a):
    assert i in range(4)
    key='near_fold'+str(i)
    p=D/(key+'.npy')
    rec=get(EXP/(key+'.json'))
    assert rec['sha']==sha(p) and rec['cand']==digest(a)
    assert rec['audit']==sha(EXP/'near_audit.json') and rec['tag']==str(i)
    assert all(sha(ROOT/(k+'.py'))==v for k,v in rec['sources'].items())
    assert rec['negative_sha']==get(EXP/'near_audit.json')['profiles'][str(i)]['sha']
    f=np.load(V1/'cache/folds.npy')
    t=meta('train')
    assert rec['fit']==digest(t['idx'][f!=i]) and rec['held']==digest(t['idx'][f==i])
    assert not np.intersect1d(t['target'][f==i],t['target'][f!=i]).size
    assert len(rec['history'])==3 and np.array_equal(a,np.load(V1/'cache'/f'fold{i}_cand.npy'))
    scores=np.load(p).astype('float32')
    assert scores.shape==a.shape==(4000,200) and np.isfinite(scores).all()
    return scores

def audit():
    from near_fold import plan,groups,results
    guard()
    reports=[]
    for tag in '0123':
        tr,gold,q,cand,cfg=plan(tag)
        groups(tag,gold,cfg)
        scores=read_fold(int(tag),cand)
        r=results(tag,cand,scores)
        rec=get(EXP/f'near_fold{tag}.json')
        assert all(rec[k]==v for k,v in r.items())
        reports.append((r['hits'],*r['prior']))
    z,sig=load_logits('near',stage()['lam'])
    report=dict(folds=reports,counts=np.sum(reports,axis=0).tolist(),n=16000,source=sha(Path(__file__)),
                validation=sig,dependencies=[sha(EXP/f'near_fold{k}.json') for k in '0123'])
    target=EXP/'close_audit.json'
    if target.exists():assert get(target)==json.loads(json.dumps(report))
    else:save(target,report)
    print('close audit',len(reports),report['counts'])

def prepare():
    a=get(EXP/'close_audit.json')
    assert a['source']==sha(Path(__file__)) and a['n']==16000
    assert a['dependencies']==[sha(EXP/f'near_fold{k}.json') for k in '0123']
    assert a['validation']==get(EXP/'near_cls.json')['sha']
    return old.prepare()

def validation(cand):
    ids=stage()['lam']
    z,_=load_logits('near',ids)
    order=np.take_along_axis(np.argsort(ids,axis=1),np.argsort(np.argsort(cand,axis=1),axis=1),1)
    assert np.array_equal(np.take_along_axis(ids,order,1),cand)
    return np.take_along_axis(z,order,1)

def change(base,extra,z):
    # All other fields, including the second CE, stay fixed.
    assert extra.shape==(*z.shape,169) and base.shape[:-1]==z.shape and base.shape[-1]>=126
    for start in range(0,len(z),256):
        guard()
        sel=slice(start,start+256)
        x=extra[sel]
        ref=x[:,:,46].copy()
        other=x[:,:,158].copy()
        assert np.array_equal(first(base[sel],ref),x[:,:,46:61])
        assert np.array_equal(block(other,ref),x[:,:,158:])
        x[:,:,46:61]=first(base[sel],z[sel])
        x[:,:,158:]=block(other,z[sel])
    assert np.array_equal(extra[:,:,46],z)

def features(ctx,t,fit,rows,ids):
    extra=old.features(ctx,t,fit,rows,ids)
    if len(rows)==2000:
        assert np.array_equal(rows,meta('valid')['idx']) and len(fit)==16000
        i=-1
        z=validation(ids)
    else:
        f=np.load(V1/'cache/folds.npy')
        i=int(np.setdiff1d(np.arange(4),np.unique(f[fit])).item())
        assert np.array_equal(rows,t['idx'][f==i])
        z=read_fold(i,ids)
    # As in trial_ce_oof, use original precision for standardization.
    if i<0:
        from compact_cache import arr
        base=arr(D/'valid_base.npy')
    else:base=np.load(V1/'cache'/f'fold{i}_features.npy',mmap_mode='r')
    change(base,extra,z)
    return extra

if __name__=='__main__':
    if sys.argv[1:]==['audit']:audit()
    else:start(sys.modules[__name__])
