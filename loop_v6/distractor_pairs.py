"""Hold the 8,000 paired batches fixed. Only change which product is the designated negative."""
from safe import *
from nested import digest
import reverse_groups as crossed
from hard_groups import extract
from span_groups import groups

MODES=('random','leaf','closest')
PAPER='https://aclanthology.org/2026.findings-eacl.157/'

def partners(kind,rng,category,fold,gold,rank,old):
    m=len(category)
    ix=np.arange(m)
    def shuffled(subset):
        p=rng.permutation(subset).reshape(-1,2)
        out[p[:,0]]=p[:,1]
        out[p[:,1]]=p[:,0]
    out=np.full(m,-1,np.int32)
    if kind=='random':shuffled(ix)
    elif kind=='leaf':
        for k in np.unique(category):shuffled(ix[category==k])
    else:
        assert kind=='closest'
        # A fixed train-only model scored neither query of each proposed hard pair during fitting.
        lookup=np.full(50000,-1,np.int32)
        lookup[gold]=ix
        near=lookup[rank]
        good=(near>=0)&(near!=ix[:,None])
        good&=(category[near]==category[:,None])&(fold[near]==fold[:,None])
        selected=good.any(1)
        out[selected]=near[ix[selected],good.argmax(1)[selected]]
        out[~selected]=lookup[old[~selected,1]]
        assert (fold[selected]==fold[out[selected]]).all()
    assert out.min()>=0 and out.max()<m and (out!=ix).all()
    if kind!='random':assert np.array_equal(category,category[out])
    if kind!='closest':assert np.array_equal(out[out],ix)
    return out

def generate():
    guard()
    t=meta('train')
    gold=t['target'];cat=t['category']
    order,old,proof=crossed.verified()
    rank=extract()
    fold=np.load(V1/'cache/folds.npy')
    ref=groups(4)
    assert digest(rank)==proof['sampling']['rank'] and digest(order)==proof['sampling']['order']
    assert np.array_equal(gold,ref[:,0]) and np.array_equal(np.sort(order.ravel()),np.arange(16000))
    result={};panels={}
    for mode in MODES:
        p=partners(mode,np.random.default_rng(181932),cat,fold,gold,rank,old)
        pick=gold[p]
        new=ref.copy()
        new[:,1]=pick
        for i,row in enumerate(ref):new[i,2:]=[z for z in row[1:] if z!=pick[i]][:2]
        check(new)
        assert np.array_equal(new[:,0],gold)
        assert np.all((new[:,2:,None]==ref[:,None,1:]).any(2))
        same=pick[:,None]==rank
        result[mode]=dict(group=digest(new),same_leaf=int((cat==cat[p]).sum()),
            same_fold=int((fold==fold[p]).sum()),unique=len(np.unique(p)),
            reused=int((old[:,1]==pick).sum()),positions=[int(same[:,:k].sum()) for k in (5,10,50,200)],
            retained=int((ref[:,1:]==pick[:,None]).any(1).sum()))
        panels[mode]=new
    return panels,order,dict(source=sha(Path(__file__)),base=sha(EXP/'reverse_groups.json'),
        paper=PAPER,order=digest(order),n=16000,configs=result)

def build(mode):
    panels,order,info=generate()
    assert get(EXP/'distractor_pairs.json')==info
    x,summary=crossed.panel(panels[mode])
    assert summary['4']['group']==info['configs'][mode]['group']
    return order,x

if __name__=='__main__':
    panels,order,info=generate()
    path=EXP/'distractor_pairs.json'
    if path.exists():assert get(path)==info
    else:save(path,info)
    for mode,r in info['configs'].items():print(mode,r['same_leaf'],r['unique'],r['positions'],r['reused'])
