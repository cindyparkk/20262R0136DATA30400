"""Training-only topic groups of four. Never used by retrieval or at validation time."""
from safe import *
from nested import digest
from reverse_groups import verified,panel
from hard_groups import extract
from span_groups import groups
PAPER='https://arxiv.org/abs/2104.06967'
MODES=('two','three')
def extend(order,cat,gold,fold,rank):
    # Each original pair occurs exactly once. Additional evidence is restricted
    # to pairs of training products held out together by the mining model.
    rng=np.random.default_rng(60182)
    n=len(gold);index=np.arange(n)
    assert n==16000 and np.array_equal(np.sort(order.ravel()),index)
    assert len(np.unique(gold))==n and np.all(cat[order[:,0]]==cat[order[:,1]])
    loc=np.empty(n,np.int32)
    loc[order.ravel()]=index
    ids=np.full(50000,-1,np.int32)
    ids[gold]=index
    j=ids[rank]
    active=(j>=0)&(fold[j]==fold[:,None])&(cat[j]==cat[:,None])&((loc[j]//2)!=(loc[:,None]//2))
    # Random keys break ties without using catalog indices or order as features.
    weights={}
    for i,pos in zip(*np.nonzero(active)):
        k=j[i,pos]
        a,b=sorted([int(loc[i]//2),int(loc[k]//2)])
        assert a!=b and cat[i]==cat[k] and fold[i]==fold[k]
        flip=int((loc[i]^loc[k])&1)
        weights.setdefault((a,b),[0.,0.])[flip]+=1./(5.+pos)
    edges=[]
    for (a,b),w in weights.items():
        flip=int(w[1]>w[0] or (w[0]==w[1] and rng.random()<.5))
        edges.append((sum(w),rng.random(),a,b,flip))
    paired=np.zeros(len(order),bool)
    links=[]
    for val,tie,a,b,flip in sorted(edges,reverse=True):
        if not (paired[a] or paired[b]):
            links.append((a,b,flip))
            paired[a]=paired[b]=True
    mined=len(links)
    family=cat[order[:,0]]
    for c in np.unique(cat):
        free=rng.permutation(np.flatnonzero((family==c)&(~paired)))
        assert not len(free)%2
        for a,b in free.reshape(-1,2):links.append((a,b,int(rng.integers(2))))
    assert len(links)==4000
    second=np.full(n,-1,np.int32)
    first=order[:,::-1].ravel()[loc]
    assert np.array_equal(first[first],index)
    for a,b,flip in links:
        left=order[a]
        right=order[b,::-1] if flip else order[b]
        assert (second[left]==-1).all() and (second[right]==-1).all()
        second[left]=right
        second[right]=left
    assert second.min()>=0 and np.array_equal(second[second],index)
    third=first[second]
    assert np.array_equal(second[first],third) and np.array_equal(third[third],index)
    members=np.stack([index,first,second,third],axis=1)
    check(members)
    assert np.all(cat[members]==cat[:,None])
    assert np.all(np.sort(members[members],2)==np.sort(members,1)[:,None,:])
    for col in members.T:assert np.array_equal(np.sort(col),index)
    return members,mined

def generate():
    guard()
    t=meta('train')
    cat=t['category'];gold=t['target']
    fold=np.load(V1/'cache/folds.npy')
    order,base,stamp=verified()
    rank=extract()
    assert stamp['sampling']['rank']==digest(rank)
    members,mined=extend(order,cat,gold,fold,rank)
    allthree=gold[members].astype(base.dtype)
    assert np.array_equal(allthree[:,:2],base[:,:2])
    two=allthree.copy()
    orig=groups(4)
    for i,row in enumerate(orig):two[i,3]=next(p for p in row[1:] if p not in two[i,:3])
    sets=dict(two=two,three=allthree)
    def audit(p):
        check(p)
        assert np.array_equal(p[:,0],gold)
        appearance=np.bincount(p[:,1:].ravel(),minlength=50000)
        rankmask=(p[:,1:,None]==rank[:,None,:])
        return dict(group=digest(p),unique=int((appearance>0).sum()),
            others=int(appearance.sum()-appearance[gold].sum()),
            maximum=int(appearance.max()),freq_train=[int((appearance[gold]==i).sum()) for i in range(4)],
            top10=[int(v) for v in rankmask[:,:,:10].sum((0,2))],
            top200=[int(v) for v in rankmask.sum((0,2))])
    data={mode:audit(group) for mode,group in sets.items()}
    data['one']=audit(base)
    assert data['three']['maximum']==3 and data['three']['freq_train']==[0,0,0,len(gold)]
    assert data['three']['unique']==len(gold) and not data['three']['others']
    assert data['two']['freq_train'][:2]==[0,0] and data['one']['freq_train'][0]==0
    assert data['one']['top10'][0]==data['two']['top10'][0]==data['three']['top10'][0]
    rec=dict(code=sha(Path(__file__)),paper=PAPER,parent=sha(EXP/'reverse_groups.json'),source=digest(rank),
        n=len(gold),paired=mined,fallback=4000-mined,order=digest(order),configs=data)
    return sets,order,rec

def build(mode):
    assert mode in MODES
    sets,order,proof=generate()
    assert proof==get(EXP/'quartet_groups.json')
    x,spec=panel(sets[mode])
    assert spec['4']['group']==proof['configs'][mode]['group']
    return order,x
def test():
    sets,order,proof=generate()
    path=EXP/'quartet_groups.json'
    if path.exists():assert proof==get(path)
    else:save(path,proof)
    print('quartet_groups PASS',proof['paired'],proof['fallback'])
    for k,d in proof['configs'].items():
        print(k,d['top10'],d['top200'],d['freq_train'],d['others'],d['maximum'])
if __name__=='__main__':test()
