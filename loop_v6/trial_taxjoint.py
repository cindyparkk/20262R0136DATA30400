"""Add out-of-fold category agreement and jointly learned text scores to the two-CE ranker."""
from safe import *
from tree_seven import start
from evaluate import paired
from view_dual import parts,digest,batches
from taxonomy_fit import dependencies
from trial_hybrid import read as previous
import trial_dualce as base
KEY='trial_taxjoint'
SOURCES=base.SOURCES+['https://arxiv.org/abs/2510.21711','https://arxiv.org/abs/2403.06021',
                      'https://arxiv.org/abs/1912.09393']
HYPOTHESIS='Does a shared hierarchical loss add a useful retrieval signal to two OOF cross-encoders?'

def read(tag):
    fit,held,ids=parts(tag)
    t=meta('train')
    name='taxonomy_'+tag
    r=get(EXP/(name+'.json'))
    q=get(EXP/('hybrid_'+tag+'.json'))
    cases=get(EXP/'taxonomy_audit.json')
    assert r['tag']==tag and r['n']==len(held) and r['parameters']==2044706
    assert r['dependencies']==dependencies()==cases['dependencies']
    assert r['audit']==sha(EXP/'taxonomy_audit.json') and r['baseline']==sha(EXP/f'hybrid_{tag}.json')
    assert r['world']==q['world'] and r['world']==(4 if tag=='0' else 8)
    for a,k in zip([fit,held,ids],['fit','held','candidates']):
        assert r[k]==q[k]==digest(a)
    assert not np.intersect1d(fit,held).size
    assert cases['cases'][tag]['labels']==digest(t['category'][fit])
    for i,epoch in enumerate(r['history'],1):
        assert epoch['epoch']==i and epoch['skips']<5
        assert epoch['order']==digest(batches(t['category'][fit],i))==q['history'][i-1]['order']
    if tag=='valid':
        assert sha(R/name/'weights.pt')==r['weights']
        y=meta('valid')['target']
        assert np.array_equal(held,np.arange(16000,18000))
    else:
        assert r['weights'] is None
        y=t['target'][held]
    assert not np.intersect1d(y,t['target'][fit]).size
    path=D/(name+'.npy')
    assert r['cache']==sha(path)
    z=np.load(path).astype(np.float32)
    assert z.shape==(*ids.shape,3) and np.isfinite(z).all() and np.abs(z).max()<1.001
    assert z[:,:,1:].min()>=0
    assert int((~(ids==y[:,None]).any(1)).sum())==r['missed']
    return z,ids,r

def audit(tag):
    guard()
    scores,ids,run=read(tag)
    fit,held,_=parts(tag)
    t=meta('train')
    y=meta('valid')['target'] if tag=='valid' else t['target'][held]
    before,ref=previous(tag,ids)
    def top(x):return np.take_along_axis(ids,np.argsort(-x,axis=1,kind='stable')[:,:10],axis=1)
    dense,sparse,match=np.moveaxis(scores,2,0)
    pred=[top(z) for z in [before.sum(2),dense+sparse,dense+sparse+.05*np.log(.05+match)]]
    hits=[r10(x,y) for x in pred]
    report=dict(n=len(y),hits=hits,vs_plain=[paired(p,pred[0],y) for p in pred[1:]],
                vs_direct=paired(pred[2],pred[1],y),source=sha(Path(__file__)),parent=sha(EXP/f'taxonomy_{tag}.json'),
                panel=run['cache'],baseline=ref['cache'])
    if tag=='valid':
        gold=ids==y[:,None]
        best=np.load(D/'trial_long_both_top10.npy')
        assert r10(best,y)==1587 and r10(best,y)==get(EXP/'trial_long_both.json')['hits']
        report['vs_best']=[paired(p,best,y) for p in pred]
        # Post-hoc group counts only. No feedback into the model inputs.
        order=np.argsort(-match,axis=1,kind='stable')
        affinity_rank=np.where(gold.any(1),np.take_along_axis(gold,order,1).argmax(1)+1,201)
        hit=(best==y[:,None]).any(1)
        groups=[]
        for lo,hi in [(1,10),(11,50),(51,100),(101,200),(201,201)]:
            mask=(affinity_rank>=lo)&(affinity_rank<=hi)
            groups.append(dict(first=lo,last=hi,n=int(mask.sum()),errors=int((~hit&mask).sum())))
        assert sum(a['errors'] for a in groups)==2000-r10(best,y)
        report['affinity_bands']=groups
    path=EXP/('taxcheck_'+tag+'.json')
    if path.exists():assert get(path)==report
    else:save(path,report)
    print('fixed panel',tag,hits,report['vs_direct'],'all',run['metrics'][2:],run['extra'][2:],flush=True)

def reconcile():
    guard()
    seen=np.zeros(16000,np.int32)
    records={}
    for tag in ('0','1','2','3','valid'):
        audit(tag)
        f,h,a=parts(tag)
        if tag!='valid':seen[h]+=1
        records[tag]=sha(EXP/('taxcheck_'+tag+'.json'))
    assert (seen==1).all()
    replay=get(EXP/'verify_taxonomy_valid.json')
    full=get(EXP/'taxonomy_valid.json')
    assert replay['equal'] and all(v==full[k] for k,v in replay.items() if k!='equal')
    rec=dict(rows=int(seen.sum()),checks=records,source=sha(Path(__file__)),
             replay=sha(EXP/'verify_taxonomy_valid.json'),dependencies=dependencies())
    path=EXP/'taxjoint_audit.json'
    if path.exists():assert get(path)==rec
    else:save(path,rec)
    print('all train rows once, full ranking and panel replay PASS')

def prepare():
    guard()
    stamp=get(EXP/'taxjoint_audit.json')
    assert stamp['source']==sha(Path(__file__)) and stamp['rows']==16000
    assert stamp['dependencies']==dependencies() and stamp['replay']==sha(EXP/'verify_taxonomy_valid.json')
    assert all(h==sha(EXP/('taxcheck_'+k+'.json')) for k,h in stamp['checks'].items())
    return base.prepare()

def pack(z):
    sem,lex,match=np.moveaxis(z,2,0)
    def norm(v):
        ordered=np.sort(v.astype('float64'),axis=1)
        mean=ordered.mean(1,keepdims=True)
        std=ordered.std(1,keepdims=True)
        return ((v-mean)/(.001+std)).astype('float32')
    a,b,c=map(norm,(sem,lex,match))
    pen=np.log(.05+match)
    out=[a+b,a-b,np.abs(a-b),np.minimum(a,b),np.maximum(a,b)]
    for val in [sem,lex,sem+lex,match,sem+lex+.05*pen]:
        ranked=np.sort(val,axis=1)
        out.extend([val,norm(val),val-ranked[:,-1:],val-ranked[:,-10:-9]])
    out.extend([pen,c-a,c-b,np.minimum(c,a+b)])
    result=np.stack(out,axis=2)
    assert result.shape==(*z.shape[:2],29) and np.isfinite(result).all()
    return result

def extra(ctx,t,fit,rows,cand):
    if len(rows)==2000:
        tag='valid'
        assert np.array_equal(rows,meta('valid')['idx'])
    else:
        f=np.load(V1/'cache/folds.npy')
        i=int(np.setdiff1d(np.arange(4),np.unique(f[fit])).item())
        assert np.array_equal(rows,t['idx'][f==i])
        tag=str(i)
    z,ids,r=read(tag)
    expected=parts(tag)[0]
    assert np.issubdtype(fit.dtype,np.integer) and np.array_equal(fit,expected)
    assert r['fit']==digest(fit.astype(expected.dtype,copy=False))
    assert not np.intersect1d(t['idx'][fit],rows).size
    order=np.take_along_axis(np.argsort(ids,axis=1),np.argsort(np.argsort(cand,axis=1),axis=1),1)
    assert np.array_equal(np.take_along_axis(ids,order,1),cand)
    return pack(np.take_along_axis(z,order[:,:,None],1))

def features(ctx,t,fit,rows,cand):
    old=base.features(ctx,t,fit,rows,cand)
    add=extra(ctx,t,fit,rows,cand)
    assert old.shape==(*cand.shape,169)
    return np.concatenate([old,add],axis=2)

def test():
    guard()
    rng=np.random.default_rng(823)
    z=rng.random((118,200,3),dtype='float32')
    z[0]=0
    z[1,:,2]=.75
    order=rng.permutation(200)
    a=pack(z)
    assert np.array_equal(pack(z[:,order]),a[:,order])
    assert np.array_equal(a[:,:,17],z[:,:,2]) and np.isfinite(a).all()
    assert np.max(np.abs(a[0,:,18]))<1.e-5
    print('constant, empty and permuted candidates PASS',a.shape)

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    elif sys.argv[1:]==['audit']:reconcile()
    elif sys.argv[1]=='check':audit(sys.argv[2])
    else:start(sys.modules[__name__])
