"""Strict split-specific plans for full-parameter training, then nested mining."""
from safe import *
from view_dual import parts,digest
from near_negative import ordered
from nested import data
from long_check import sources

TAGS=('0','1','2','3')
def dependencies():
    return dict(windows=sources(),local={f:sha(ROOT/f) for f in
              ('cascade_plan.py','nested.py','near_negative.py','view_dual.py','small_ce.py')},
                prior={f:sha(V1/f) for f in ('ce_data.py','ce_train.py')},
                init=sha(BASE/'finetune_v1/train.py'))

def schedule(y,e):
    r=np.random.default_rng(304+e)
    values,counts=np.unique(y,return_counts=True)
    assert len(values)==500 and counts.sum()==12000 and (counts%4==0).all()
    blocks=np.vstack([r.permutation(np.flatnonzero(y==k)).reshape(-1,4) for k in values])
    order=r.permutation(blocks).reshape(-1,48)
    assert np.array_equal(np.sort(order.ravel()),np.arange(12000))
    assert np.all(y[order].reshape(-1,4)==y[order].reshape(-1,4)[:,:1])
    return order

def plan(tag):
    guard()
    assert tag in TAGS
    f,pool,t=data()
    fit,held,cand=parts(tag)
    assert np.array_equal(fit,np.flatnonzero(f!=int(tag))) and np.array_equal(held,np.flatnonzero(f==int(tag)))
    assert not np.intersect1d(t['target'][fit],t['target'][held]).size
    assert not np.intersect1d(t['idx'][fit],t['idx'][held]).size
    assert np.array_equal(cand,np.load(V1/'cache'/f'fold{tag}_cand.npy'))
    checks={}
    for g in TAGS:
        if g==tag:continue
        key=''.join(sorted((tag,g)))
        path=EXP/f'nested_{key}.json'
        stamp=get(path)
        assert stamp['script']==sha(ROOT/'nested.py') and stamp['pool']==digest(pool)
        assert stamp['sha']==sha(D/f'nested_{key}.npy')
        mask=np.isin(f,[int(tag),int(g)])
        assert digest(np.flatnonzero(mask))==stamp['held']
        assert mask[held].all() and mask[f==int(g)].all()
        checks[key]=sha(path)
    gold=t['target'][fit]
    # Use only the untrained lexical pool for the first two cross-encoder epochs.
    a=np.empty((2,len(fit),8),np.int32)
    a[:,:,0]=gold
    rng=np.random.default_rng(641)
    for i,(y,row) in enumerate(zip(gold,pool[fit])):
        for start,stop,lo,hi in ((0,10,1,4),(10,50,4,6),(50,200,6,8)):
            sub=row[start:stop]
            a[:,i,lo:hi]=rng.permutation(sub[sub!=y])[:2*(hi-lo)].reshape(2,-1)
    check(np.column_stack([gold,a[:,:,1:].transpose(1,0,2).reshape(len(fit),14)]))
    # For the last four layers use the out-of-fold ranker excluding both relevant folds.
    rank=ordered(tag)
    assert rank.shape==(len(fit),48)
    b=np.empty((len(fit),4),np.int32)
    b[:,0]=gold
    rng=np.random.default_rng(63001)
    for i,(y,row) in enumerate(zip(gold,rank)):
        bad=row[row!=y]
        for j,(l,r) in enumerate(((0,5),(5,18),(18,47)),1):
            b[i,j]=rng.choice(bad[l:r])
    check(b)
    v=[schedule(t['category'][fit],e) for e in range(1,4)]
    stamp=dict(train=len(fit),queries=len(held),fit=digest(fit),held=digest(held),
               candidates=digest(cand),tune=digest(a),last=digest(b),pool=digest(pool),negatives=digest(rank),
               schedule=list(map(digest,v)),sources=checks,levels=len(np.unique(t['category'][fit])))
    return (fit,held,cand,a,b,v),stamp

def fetch(tag):
    obj=get(EXP/'cascade_plan.json')
    assert obj['source']==dependencies()
    state,proof=plan(tag)
    assert proof==obj['splits'][tag]
    return state

def audit():
    guard()
    counts=np.zeros(16000,np.int32)
    data={}
    for tag in TAGS:
        (_,held,_,_,_,_),data[tag]=plan(tag)
        counts[held]+=1
    assert np.all(counts==1)
    meta_info=dict(source=dependencies(),splits=data,n=len(counts))
    dest=EXP/'cascade_plan.json'
    if dest.exists():assert get(dest)==meta_info
    else:save(dest,meta_info)
    print('cascade plan PASS',len(counts),len(data),len({v for rec in data.values() for v in rec['sources']}))
if __name__=='__main__':
    assert sys.argv[1:]==['test']
    audit()
