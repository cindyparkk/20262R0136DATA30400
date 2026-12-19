"""In-memory whole-review permutations. Every non-padding token is retained."""
from safe import *
from itertools import permutations
from mlm_fields import inputs

def reorder(x,order):
    guard()
    n,w=x.shape
    assert order.shape==(n,5) and (np.sort(order,axis=1)==np.arange(5)).all()
    assert ((x==102).sum(1)==5).all() and (x[:,0]==101).all()
    lengths=(x!=0).sum(1)
    assert np.all((x!=0)==(np.arange(w)<lengths[:,None]))
    stop=np.nonzero(x==102)[1].reshape(n,5)+1
    assert (stop[:,-1]==lengths).all()
    start=np.c_[np.ones(n,np.int64),stop[:,:-1]]
    size=np.take_along_axis(stop-start,order,1)
    origins=np.take_along_axis(start,order,1)
    result=x.copy()
    for i in range(0,n,512):
        j=min(n,i+512)
        counts=size[i:j]
        end=1+counts.cumsum(1)
        orig=origins[i:j]
        pos=np.arange(w)[None,:]
        group=(pos[:,:,None]>=end[:,None,:]).sum(-1).clip(max=4)
        offset=np.take_along_axis(orig-(end-counts),group,axis=1)
        keep=(pos>0)&(pos<lengths[i:j,None])
        loc=pos+np.where(keep,offset,0)
        assert (np.sort(loc,axis=1)==pos).all()
        result[i:j]=np.take_along_axis(x[i:j],loc,1)
    assert np.array_equal(x==0,result==0)
    return result

def mirror(x):
    order=np.broadcast_to(np.arange(4,-1,-1),(len(x),5))
    return reorder(x,order)

def augment(n):
    # Two random permutations placing every review at a different position
    # in epochs 1, 2 and 3. No item IDs, targets or corpus statistics.
    orig=np.arange(5)
    table=np.array([p for p in permutations(orig) if np.all(p!=orig)])
    pairs=np.stack(np.nonzero((table[:,None,:]!=table[None,:,:]).all(-1)),1)
    rng=np.random.default_rng(119304)
    for a,b in pairs:assert (table[a]!=table[b]).all()
    choices=table[pairs[rng.integers(0,len(pairs),size=n)]]
    return np.moveaxis(choices,1,0)

def audit():
    guard()
    # All 120 orders including empty reviews, unequal lengths and padding.
    orders=np.array(list(permutations(range(5))))
    sample=np.array([101,800,801,102,102,901,102,902,903,904,102,102,0,0])
    xs=np.repeat(sample[None,:],len(orders),0)
    result=reorder(xs,orders)
    parts=[np.array(v) for v in ([800,801,102],[102],[901,102],[902,903,904,102],[102])]
    for p,row in zip(orders,result):
        assert np.array_equal(row,np.concatenate([[101],*[parts[k] for k in p],[0,0]]))
    assert np.array_equal(mirror(mirror(xs)),xs)
    raw=inputs()[1][:16000]
    x=np.load(V4/'cache/train_select_384.npz')['x']
    assert len(x)==len(raw)==16000
    assert np.array_equal(mirror(mirror(x)),x)
    plan=augment(len(raw))
    assert np.array_equal(plan,augment(len(raw))) and np.all(plan[0]!=plan[1])
    for p in plan:
        moved=reorder(raw,p)
        assert np.array_equal(raw,reorder(moved,p.argsort(1)))
    audit=dict(code=sha(Path(__file__)),n=len(x),checks=len(orders),positions=hashlib.sha256(plan.tobytes()).hexdigest())
    dest=EXP/'review_order.json'
    if dest.exists():assert get(dest)==audit
    else:save(dest,audit)
    print('review permutation PASS',len(orders),len(x),len(raw))

if __name__=='__main__':audit()
