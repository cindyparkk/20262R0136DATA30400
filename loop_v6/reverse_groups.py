"""Form training-only pairs of review sets for swapped negative supervision."""
from safe import *
import span_groups
from span_groups import digest
from long_check import prepare,generate
from hard_groups import extract
from long_check import sources

def build():
    guard()
    train=meta('train')
    gold=train['target']
    label=train['category']
    fold=np.load(V1/'cache/folds.npy')
    assert not np.intersect1d(gold,meta('valid')['target']).size
    assert len(np.unique(gold))==len(gold)==16000
    reference=span_groups.groups(4)
    assert np.array_equal(reference[:,0],gold)
    rank=extract()
    lookup=np.full(50000,-1,np.int32)
    lookup[gold]=np.arange(len(gold))
    rows=lookup[rank]
    good=(rows>=0)&(rows!=np.arange(len(gold))[:,None])
    good&=(fold[rows]==fold[:,None])&(label[rows]==label[:,None])
    # Both directions are scored by models holding out the same training fold.
    edges={}
    for i,r in zip(*np.nonzero(good)):
        j=int(rows[i,r])
        pair=tuple(sorted((int(i),j)))
        edges[pair]=edges.get(pair,0.)+1./(5.+r)
    rng=np.random.default_rng(93454)
    graph=[(v,t,i,j) for ((i,j),v),t in zip(edges.items(),rng.random(len(edges)))]
    graph.sort(reverse=True)
    used=np.zeros(len(gold),bool)
    pairs=[]
    def add(i,j):
        assert i!=j and not used[i] and not used[j] and label[i]==label[j]
        used[i]=used[j]=True
        pairs.append([int(i),int(j)])
    for v,t,i,j in graph:
        if not used[i] and not used[j]:
            assert fold[i]==fold[j]
            add(i,j)
    selected=len(pairs)
    # Complete the unused examples by random sampling within each leaf, with no scoring.
    for c in np.unique(label):
        remaining=rng.permutation(np.flatnonzero((label==c)&~used))
        assert not len(remaining)%2
        for i,j in remaining.reshape(-1,2):add(i,j)
    assert used.all() and len(pairs)==8000
    pairs=np.asarray(pairs,np.int32)
    order=pairs[rng.permutation(len(pairs))].copy()
    change=rng.random(len(order))<.5
    order[change]=order[change,::-1]
    assert np.array_equal(np.sort(order.ravel()),np.arange(len(gold)))
    assert np.array_equal(label[order[:,0]],label[order[:,1]])
    partner=np.empty(len(gold),np.int32)
    partner[order[:,0]]=order[:,1]
    partner[order[:,1]]=order[:,0]
    assert np.array_equal(partner[partner],np.arange(len(used)))
    swapped=gold[partner]
    g=reference.copy()
    g[:,1]=swapped
    for i,row in enumerate(reference):
        g[i,2:]=[z for z in row[1:] if z!=swapped[i]][:2]
    check(g)
    assert np.array_equal(g[order,1],g[order[:,::-1],0])
    assert np.all((g[:,2:,None]==reference[:,None,1:]).any(2))
    found=swapped[:,None]==rank
    assert int(found.sum())>=selected
    detail=dict(order=digest(order),group=digest(g),initial=digest(reference),rank=digest(rank),
        queries=len(gold),mined=selected,fallback=len(order)-selected,same_fold=int((fold==fold[partner]).sum()),
        positions=[int(found[:,:k].sum()) for k in (5,10,50,200)],
        reciprocal=int((found.any(1)&found.any(1)[partner]).sum()),
        preserved=int((reference[:,1:]==swapped[:,None]).any(1).sum()))
    return order,g,detail

def deps():
    return dict(code={k:sha(ROOT/(k+'.py')) for k in ['reverse_groups','span_groups','hard_groups','oof_diagnostics']},
                baseline=sha(EXP/'span_groups.json'),ranking=sha(EXP/'oof_diagnostics.json'),spans=sources())

def verified():
    info=get(EXP/'reverse_groups.json')
    assert info['dependencies']==deps()
    order,g,checklist=build()
    assert info['sampling']==checklist
    return order,g,info

def panel(g,independent=False):
    # span_groups.panel assumes all three original negatives remain in the same columns.
    # Only the positive column is invariant after exchanging one of the negatives.
    assert g.shape==(16000,4)
    ref=span_groups.groups(4)
    assert np.array_equal(g[:,0],ref[:,0])
    info=prepare('train')
    out=np.empty((16000,4,640),np.int32)
    totals=np.zeros((4,3),np.int64)
    if independent:
        base,_=span_groups.panel(ref,True)
    for i in range(0,len(g),128):
        if i%1024==0:guard()
        sl=slice(i,i+128)
        row=np.arange(i,i+128).repeat(4)
        doc=g[sl].ravel()
        tokens,lengths,*difference=generate(info,row,doc,'both')
        assert np.array_equal((tokens!=0).sum(1),lengths.sum(1))
        out[sl]=tokens.reshape(128,4,640)
        totals+=np.stack(difference,1).reshape(128,4,3).sum(0)
        if independent:
            common=g[sl,:,None]==ref[sl,None,:]
            assert np.all(common.sum((1,2))>=3)
            a,b,c=np.nonzero(common)
            assert np.array_equal(out[sl][a,b],base[sl][a,c])
            assert np.array_equal(generate(info,row,doc,'control')[0]!=0,tokens!=0)
    assert totals[0].tolist()==get(EXP/'long_check.json')['changed'][2][0]
    return out,{'4':dict(group=digest(g),pairs=int(g.size),changed=totals.tolist())}

def audit():
    guard()
    span_groups.torch.set_num_threads(2)
    dest=EXP/'reverse_groups.json'
    baseline=get(EXP/'span_groups.json')
    assert baseline['code']==sha(ROOT/'span_groups.py') and baseline['spans']==sources() and baseline['overlap']==0
    u,g,info=build()
    assert info['initial']==baseline['groups']['4']['group']
    v,h,stats=build()
    assert info==stats and np.array_equal(u,v) and np.array_equal(g,h)
    t=meta('train')
    for b in range(4):
        f=np.load(V1/'cache/folds.npy')==b
        assert not np.intersect1d(t['target'][f],t['target'][~f]).size
    print('trial_reverse_audit train',info['mined'],info['positions'],flush=True)
    x,counts=panel(g,True)
    assert x.shape==(16000,4,640)
    assert np.array_equal(g[u,0],g[u[:,::-1],1])
    rec=dict(sampling=info,preparation=counts,dependencies=deps(),input=digest(x))
    if dest.exists():assert get(dest)==rec
    else:save(dest,rec)
    print('trial_reverse_audit DONE',info['mined'],info['fallback'],info['reciprocal'],info['preserved'])
if __name__=='__main__':audit()
