"""Evaluate OOF multi-view encoders on top of the cross-encoder tree."""
from safe import *
from tree_seven import start
import trial_ce_oof
KEY='trial_views'
SOURCES=trial_ce_oof.SOURCES+['https://arxiv.org/abs/2112.09118','https://aclanthology.org/2022.findings-naacl.114/']
HYPOTHESIS='Can a jointly learned review-set, peer and product model improve the CE tree?'

def read(tag,ids):
    key='view_'+tag
    a=get(EXP/(key+'.json'))
    assert a['source']==sha(ROOT/'view_dual.py') and a['scores']==sha(D/(key+'.npy'))
    assert a['scripts']==[sha(ROOT/f) for f in ('small_ce.py','mlm_fields.py')]
    assert a['candidates']==hashlib.sha256(ids.tobytes()).hexdigest()
    assert a['tag']==tag and a['parameters']==12312576 and len(a['history'])==3
    if tag=='valid':assert sha(R/key/'update.pt')==a['stored']
    v=np.load(D/(key+'.npy')).astype('float32')
    assert v.shape==(*ids.shape,6) and np.isfinite(v).all()
    assert np.abs(v).max()<1.001
    return v,a

def audit():
    guard()
    from view_dual import parts,batches,digest
    t=meta('train')
    seen=np.zeros(16000,np.int32)
    results=[]
    for tag in ['0','1','2','3','valid']:
        fit,hold,ids=parts(tag)
        s,a=read(tag,ids)
        assert len(fit)==a['fit'] and len(hold)==a['n'] and digest(hold)==a['held'] and digest(fit)==a['trained']
        assert not np.intersect1d(fit,hold).size
        if tag!='valid':
            seen[hold]+=1
            target=t['target'][hold]
        else:
            assert np.all(seen==1)
            target=meta('valid')['target']
        assert not np.intersect1d(t['target'][fit],target).size
        for j,e in enumerate(a['history'],1):
            assert e['epoch']==j and e['skips']<5
            assert digest(batches(t['category'][fit],j))==e['order']
            assert e['pairs']==digest(np.argsort(np.random.default_rng(3317+j).random((len(fit),5)),axis=1)[:,:2])
        results.append(dict(tag=tag,n=len(hold),metrics=a['metrics'],overlap=0))
    dest=EXP/'view_audit.json'
    assert not dest.exists()
    save(dest,dict(rows=int(seen.sum()),runs=results,source=sha(ROOT/'view_dual.py')))
    print('view audit',results)

def prepare():
    audit=get(EXP/'view_audit.json')
    assert audit['source']==sha(ROOT/'view_dual.py') and audit['rows']==16000
    return trial_ce_oof.prepare()

def features(ctx,t,fit,rows,cand):
    base=trial_ce_oof.features(ctx,t,fit,rows,cand)
    if len(rows)==2000:
        ids=stage()['lam']
        values,_=read('valid',ids)
        order=np.take_along_axis(np.argsort(ids,axis=1),np.argsort(np.argsort(cand,axis=1),axis=1),axis=1)
        assert np.array_equal(np.take_along_axis(ids,order,1),cand)
        values=np.take_along_axis(values,order[:,:,None],1)
    else:
        folds=np.load(V1/'cache/folds.npy')
        fold=int(np.setdiff1d(np.arange(4),np.unique(folds[fit])).item())
        assert np.array_equal(rows,t['idx'][folds==fold])
        values,_=read(str(fold),cand)
    def norm(a):return (a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+.001)
    z=norm(values)
    scores=z[:, :, 1:]
    a=np.sort(scores,axis=2)
    other=values[:,:,1:]
    avg=scores.mean(2)
    top=np.partition(scores,190,axis=1)[:,190:191,:]
    close=scores-scores.max(1,keepdims=True)
    features=[values[:,:,0],z[:,:,0],avg,scores.std(2),a[:,:,2],a[:,:,0],a[:,:,3],a[:,:,4],
        other.mean(2),other.max(2),other.std(2),np.abs(z[:,:,0]-avg),avg+z[:,:,0],
        (scores>=top).sum(2),close.min(2),close.mean(2),np.log1p(np.exp(close)*5.).sum(2)]
    for col in [z[:,:,0],avg,avg+z[:,:,0]]:
        rank=np.sort(col,axis=1)
        features.extend([col-rank[:,-1:],col-rank[:,-10:-1][:,:1]])
    return np.concatenate([base,np.stack(features,axis=2).astype('float32')],axis=2)
if __name__=='__main__':
    if sys.argv[1:]==['audit']:audit()
    else:start(sys.modules[__name__])
