"""Evaluate sparse and dense agreement and disagreement on cross-fitted scores."""
from safe import *
from tree_seven import start
import trial_ce_oof as base

KEY='trial_hybrid'
SOURCES=base.SOURCES+['https://arxiv.org/abs/2106.14807','https://arxiv.org/abs/2402.03216']
HYPOTHESIS='Are learned contextual term weights useful alongside a contextual dense score?'

def read(tag,ids):
    key='hybrid_'+tag
    info=get(EXP/(key+'.json'))
    assert info['tag']==tag and info['parameters']==1660706 and len(info['history'])==3
    assert info['cache']==sha(D/(key+'.npy')) and info['script']==sha(ROOT/'hybrid.py')
    assert info['scripts']==[sha(ROOT/n) for n in ('small_ce.py','view_dual.py','mlm_fields.py')]
    if tag=='valid':assert sha(R/key/'weights.pt')==info['weights']
    assert hashlib.sha256(ids.tobytes()).hexdigest()==info['candidates']
    if tag=='valid':
        a=get(EXP/'stable_hybrid_valid.json')
        b=get(EXP/'verify_stable_hybrid_valid.json')
        assert not a['equal'] and b['equal']
        for name in ['cache','source','base','metrics','extra','n','difference','original_same_top10']:
            assert a[name]==b[name]
        assert a['source']==sha(ROOT/'hybrid_check.py') and a['base']==sha(EXP/'hybrid_valid.json')
        assert (a['metrics'],a['extra'])==(info['metrics'],info['extra'])
        assert a['cache']==sha(D/'stable_hybrid_valid.npy')
        assert a['difference'][0]['maximum']==0 and a['difference'][1]['maximum']<=.0005
        assert a['repeated'][1]==b['repeated'][1]==0
        key='stable_hybrid_valid'
    s=np.load(D/(key+'.npy')).astype('float32')
    assert s.shape==(*ids.shape,2) and np.isfinite(s).all()
    assert np.abs(s).max()<1.001 and s[:,:,1].min()>=0
    return s,info

def audit():
    guard()
    from view_dual import parts,digest,batches
    train=meta('train')
    seen=np.zeros(16000,np.int32)
    results=[]
    for tag in ['0','1','2','3','valid']:
        fit,held,ids=parts(tag)
        v,a=read(tag,ids)
        assert digest(fit)==a['fit'] and digest(held)==a['held'] and len(held)==a['n']
        if tag=='valid':
            assert np.all(seen==1)
            assert get(EXP/'verify_stable_hybrid_valid.json')['equal']
            gold=meta('valid')['target']
        else:
            gold=train['target'][held]
            seen[held]+=1
        assert not np.intersect1d(train['target'][fit],gold).size
        for ep,row in enumerate(a['history'],1):
            assert row['order']==digest(batches(train['category'][fit],ep))
            assert row['skips']<5 and ep==row['epoch']
        results.append(dict(tag=tag,metrics=a['metrics'],extra=a['extra']))
    output=EXP/'hybrid_audit.json'
    assert not output.exists()
    save(output,dict(n=int(seen.sum()),results=results,source=sha(ROOT/'hybrid.py'),
                     validation=sha(ROOT/'hybrid_check.py'),stable=sha(D/'stable_hybrid_valid.npy')))
    print('hybrid audit',results)

def prepare():
    a=get(EXP/'hybrid_audit.json')
    assert a['n']==16000 and a['source']==sha(ROOT/'hybrid.py')
    assert a['validation']==sha(ROOT/'hybrid_check.py') and a['stable']==sha(D/'stable_hybrid_valid.npy')
    return base.prepare()

def features(ctx,t,fit,rows,cand):
    x=base.features(ctx,t,fit,rows,cand)
    if len(rows)==2000:
        ids=stage()['lam']
        z,_=read('valid',ids)
        order=np.take_along_axis(np.argsort(ids,axis=1),np.argsort(np.argsort(cand,axis=1),axis=1),1)
        assert np.array_equal(np.take_along_axis(ids,order,1),cand)
        z=np.take_along_axis(z,order[:,:,None],1)
    else:
        folds=np.load(V1/'cache/folds.npy')
        f=int(np.setdiff1d(np.arange(4),np.unique(folds[fit])).item())
        assert np.array_equal(rows,t['idx'][folds==f])
        z,_=read(str(f),cand)
    def norm(v):return (v-v.mean(1,keepdims=True))/(v.std(1,keepdims=True)+.001)
    sem,lex=z[:,:,0],z[:,:,1]
    a,b=norm(sem),norm(lex)
    out=[a+b,a-b,np.abs(a-b),np.minimum(a,b),np.maximum(a,b)]
    for v in [sem,lex,sem+lex]:
        ordered=np.sort(v,axis=1)
        out.extend([v,norm(v),v-ordered[:,-1:],v-ordered[:,-10:-9]])
    return np.concatenate((x,np.stack(out,axis=2)),axis=2)

if __name__=='__main__':
    if sys.argv[1:]==['audit']:audit()
    else:start(sys.modules[__name__])
