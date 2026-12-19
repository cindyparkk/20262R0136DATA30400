"""Category-balanced negative sampling using only fit labels and nested training ranks."""
from safe import *
from near_negative import ordered
from nested import digest
from view_dual import parts
TAGS=('0','1','2','3','valid')
def sample(gold,cat,fold,rank):
    n=len(gold)
    assert n in (12000,16000) and len(np.unique(gold))==n
    assert np.all(np.unique(cat,return_counts=True)[1]%4==0)
    check(rank)
    ix=np.arange(n)
    lookup=np.full(50000,-1,np.int32)
    lookup[gold]=ix
    rows=lookup[rank]
    good=(rows>=0)&(rows!=ix[:,None])
    good&=(fold[rows]==fold[:,None])&(cat[rows]==cat[:,None])
    left,right=np.nonzero(good)
    neighbors=rows[left,right]
    assert np.all(fold[left]==fold[neighbors]) and np.all(cat[left]==cat[neighbors])
    def draw(size,labels,weights,rng):
        # Only sample training groups. Ties are randomized independently of labels and index values.
        edges=[]
        for (i,j),w in weights.items():
            if len(w)==1:flip=0
            else:flip=int(w[1]>w[0] or (w[0]==w[1] and rng.random()<.5))
            edges.append((sum(w),rng.random(),i,j,flip))
        used=np.zeros(size,bool)
        links=[]
        for s,t,i,j,flip in sorted(edges,reverse=True):
            if not used[i] and not used[j]:
                assert i!=j and labels[i]==labels[j]
                links.append((i,j,flip));used[i]=used[j]=True
        count=len(links)
        for v in np.unique(labels):
            unused=rng.permutation(np.flatnonzero((labels==v)&(~used)))
            for i,j in unused.reshape(-1,2):
                bit=0 if size==n else int(rng.integers(2))
                links.append((i,j,bit))
        assert len(links)*2==size
        return np.asarray(links,dtype=np.int32),count
    weights={}
    for i,j,p in zip(left,neighbors,right):
        key=tuple(sorted((int(i),int(j))))
        weights.setdefault(key,[0.])[0]+=1./(5.+p)
    rng=np.random.default_rng(93454)
    links,c1=draw(n,cat,weights,rng)
    order=links[rng.permutation(len(links)),:2].copy()
    change=rng.random(len(order))<.5
    order[change]=order[change,::-1]
    assert np.array_equal(np.sort(order.ravel()),ix)
    loc=np.empty(n,np.int32);loc[order.ravel()]=ix
    edges={}
    for i,j,p in zip(left,neighbors,right):
        a,b=sorted([int(loc[i]//2),int(loc[j]//2)])
        if a==b:continue
        flip=int((loc[i]^loc[j])&1)
        edges.setdefault((a,b),[0.,0.])[flip]+=1./(5.+p)
    links,c2=draw(n//2,cat[order[:,0]],edges,np.random.default_rng(60182))
    one=order[:,::-1].ravel()[loc]
    two=np.full(n,-1,np.int32)
    for a,b,flip in links:
        first=order[a]
        second=order[b,::-1] if flip else order[b]
        assert (two[first]==-1).all() and (two[second]==-1).all()
        two[first]=second
        two[second]=first
    members=np.stack((ix,one,two,one[two]),1)
    check(members)
    assert np.all(cat[members]==cat[:,None])
    assert np.array_equal(members[members],members[:,np.bitwise_xor.outer(np.arange(4),np.arange(4))])
    assert np.all(np.sort(members,0)==ix[:,None])
    g=gold[members].astype(np.int32)
    check(g)
    assert np.array_equal(g[:,0],gold)
    assert np.array_equal(g[order,1],g[order[:,::-1],0])
    assert np.all(np.bincount(g[:,1:].ravel(),minlength=50000)[gold]==3)
    stats=dict(pairs=c1,quartets=c2,sampling=digest(rank),order=digest(order),group=digest(g),
        hits=[int((g[:,1:,None]==rank[:,None,:k]).sum()) for k in (10,48)])
    return g,order,stats

def build(tag):
    guard()
    assert tag in TAGS
    fit,held,candidates=parts(tag)
    t=meta('train')
    if tag!='valid':
        assert not np.intersect1d(fit,held).size
        assert not np.intersect1d(t['target'][fit],t['target'][held]).size
    else:assert np.array_equal(fit,np.arange(16000)) and np.array_equal(held,np.arange(16000,18000))
    rank=ordered(tag)
    folds=np.load(V1/'cache/folds.npy')[fit]
    if tag!='valid':
        assert not (folds==int(tag)).any()
        assert digest(rank)==get(EXP/'cascade_plan.json')['splits'][tag]['negatives']
    labels=t['category'][fit]
    gold=t['target'][fit]
    g,order,proof=sample(gold,labels,folds,rank)
    assert set(np.unique(g).tolist())==set(gold.tolist())
    parents={}
    for i in np.unique(folds):
        code=str(i) if tag=='valid' else ''.join(sorted([str(i),tag]))
        p=EXP/('nested_'+code+'.json')
        stamp=get(p)
        assert stamp['sha']==sha(D/('nested_'+code+'.npy'))
        parents[code]=sha(p)
    proof.update(n=len(fit),labels=digest(labels),fit=digest(fit),held=digest(held),targets=digest(gold),
                 candidates=digest(candidates),parents=parents)
    return g,order,proof

def source():
    return {k:sha(ROOT/(k+'.py')) for k in ('nested_quartets','near_negative','nested','view_dual','cascade_plan')}

def verified(tag):
    rec=get(EXP/'nested_quartets.json')
    assert rec['source']==source()
    g,order,proof=build(tag)
    assert rec['splits'][tag]==proof
    return g,order,proof

def test():
    guard()
    from hard_groups import extract
    t=meta('train')
    g,o,rec=sample(t['target'],t['category'],np.load(V1/'cache/folds.npy'),extract())
    old=get(EXP/'quartet_groups.json')
    assert rec['group']==old['configs']['three']['group'] and rec['order']==old['order']
    obj=dict(source=source(),control=sha(EXP/'quartet_groups.json'),splits={})
    for tag in TAGS:
        new,order,p=build(tag)
        obj['splits'][tag]=p
        print('nested_quartets',tag,p['n'],p['pairs'],p['quartets'],p['hits'],flush=True)
    path=EXP/'nested_quartets.json'
    if path.exists():assert obj==get(path)
    else:save(path,obj)
    print('nested_quartets DONE',len(TAGS))
if __name__=='__main__':test()
