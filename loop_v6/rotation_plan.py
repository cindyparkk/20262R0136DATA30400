"""Train-only balance proof for revisiting a quartet or changing its three negative positions."""
from safe import *
from wide_groups import groups,block,prepare,digest,training_only
from near_negative import ordered
KEY='rotation_plan'
MODES=('repeat','rotate','anchor')
PAPER='https://aclanthology.org/2021.emnlp-main.224/'

def select(w,mode):
    assert mode in MODES
    start=w[:,:4]
    if mode=='repeat':return np.stack([start]*3)
    # Within each old quartet, cyclically assign three negatives from a fresh
    # quartet. Every product occurs in each negative position once per epoch.
    _,inv=np.unique(np.sort(start,1),axis=0,return_inverse=True)
    inv=inv.ravel()
    rng=np.random.default_rng(28374)
    keys=rng.permutation(len(w))
    order=keys[np.argsort(inv[keys],kind='stable')]
    slots=np.empty(len(w),dtype=np.int32)
    slots[order]=np.arange(len(w))%4
    epochs=[start]
    for j in (4,8):
        idx=(slots[:,None]+np.arange(3)[None,:])%4+j
        other=np.take_along_axis(w,idx,axis=1)
        if mode=='rotate':
            epochs.append(np.column_stack([start[:,0],other]))
        else:
            epochs.append(np.column_stack([start[:,:2],other[:,1:]]))
    return np.stack(epochs)

def plan():
    guard()
    w,o,prev=groups()
    assert get(EXP/'wide_groups.json')==prev
    g={k:select(w,k) for k in MODES}
    rng=np.random.default_rng(921830)
    orders=np.array([o.ravel(),rng.permutation(len(w)),rng.permutation(len(w))],np.int32)
    assert np.array_equal(np.sort(orders,axis=1),np.tile(np.arange(len(w)),(3,1)))
    t=meta('train')
    y,cat=t['target'],t['category']
    lookup=np.full(50000,-1,np.int32)
    lookup[y]=np.arange(len(y))
    rank=ordered('valid')
    assert digest(rank)==get(EXP/'nested_quartets.json')['splits']['valid']['sampling']
    proof=dict(source=sha(Path(__file__)),parent=sha(EXP/'wide_groups.json'),n=len(w),paper=PAPER,
               epochs=3,sampling=digest(rank),order=digest(orders),cases={})
    assert np.array_equal(o,orders[0].reshape(-1,2))
    for mode,a in g.items():
        assert a.shape==(3,16000,4) and np.array_equal(a[0],w[:,:4])
        assert not np.intersect1d(a,meta('valid')['target']).size
        assert (lookup[a]>=0).all() and np.all(cat[lookup[a]]==cat[None,:,None])
        for b in a:
            check(b)
            assert np.array_equal(b[:,0],y)
            for col in b.T:assert np.array_equal(np.sort(col),np.sort(y))
        neg=a[:,:,1:].transpose(1,0,2).reshape(len(w),-1)
        count=1+np.sum(np.diff(np.sort(neg,axis=1),axis=1)!=0,1)
        assert np.all(count==dict(repeat=3,rotate=9,anchor=7)[mode])
        hits=[int(np.sum(b[:,1:,None]==rank[:,None,:10])) for b in a]
        proof['cases'][mode]=dict(epochs=[digest(b) for b in a],unique=int(count[0]),hard=hits,exposure=9)
    assert np.array_equal(g['anchor'][:,:,:2],g['repeat'][:,:,:2])
    assert np.array_equal(g['anchor'][:,:,2:],g['rotate'][:,:,2:])
    return g,orders,proof

def inputs(mode,rank,emit):
    from controlled_fit import torch,dist
    proof=get(EXP/(KEY+'.json'))
    x=torch.empty((3,16000,4,640),dtype=torch.int32,device='cuda')
    order=torch.empty((3,16000),dtype=torch.int32,device='cuda')
    stamp={}
    if not rank:
        g,q,p=plan()
        assert p==proof
        order.copy_(torch.from_numpy(q))
        ctx=prepare('train')
        hashes=[]
        for e,a in enumerate(g[mode]):
            guard()
            if e and mode=='repeat':
                x[e].copy_(x[0])
                hashes.append(hashes[0])
                continue
            h=hashlib.sha256()
            for i in range(0,len(a),64):
                if i%1024==0:guard()
                if i%4096==0:emit('prepare',e,i)
                v=block(ctx,a,np.arange(i,i+64))
                h.update(v.tobytes())
                x[e,i:i+64].copy_(torch.from_numpy(v))
            hashes.append(h.hexdigest())
        assert hashes[0]==get(EXP/'nested_adapter_valid.json')['inputs']
        assert len(set(hashes))==(1 if mode=='repeat' else 3)
        stamp=dict(epochs=hashes,groups=proof['cases'][mode],order=proof['order'])
    dist.broadcast(order,0)
    dist.broadcast(x,0)
    assert digest(order.cpu().numpy())==proof['order']
    emit('ready',mode)
    return x,order.reshape(1500,2,8,2)[:,:,rank,:].reshape(1500,4).long(),stamp

def test():
    training_only()
    g,o,proof=plan()
    other,order,p=plan()
    assert all(np.array_equal(g[k],other[k]) for k in MODES) and proof==p
    assert np.array_equal(o,order)
    z,prev,_=groups()
    ctx=prepare('train')
    rng=np.random.default_rng(933)
    sub=rng.choice(len(z),128,replace=False)
    orig=block(ctx,z,sub)
    for k in MODES:
        for a in g[k]:
            b=block(ctx,a,sub)
            match=a[sub,:,None]==z[sub,None,:]
            assert (match.sum(-1)==1).all()
            assert np.array_equal(b,np.take_along_axis(orig,match.argmax(2)[:,:,None],axis=1))
    path=EXP/(KEY+'.json')
    if path.exists():assert get(path)==proof
    else:save(path,proof)
    print(KEY,'matched groups, inputs, order, category, exposure PASS',{k:a['hard'] for k,a in proof['cases'].items()})

if __name__=='__main__':
    assert sys.argv[1:]==['test']
    test()
