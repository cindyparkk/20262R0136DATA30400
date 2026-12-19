"""Nested hard negatives, extended by balanced sets of previously unseen same-category negatives."""
from safe import *
from nested_quartets import verified,digest
from long_check import prepare,generate
from nested_valid import checked
KEY='wide_groups'
WIDTHS={'four':4,'eight':8,'sixteen':16}
PAPER='https://cs.uwaterloo.ca/~jimmylin/publications/Pradeep_etal_ECIR2022.pdf'

def expand(groups,labels,seed=3817):
    # Rows of each existing quartet are the same four products in different orders.
    uniq,inv=np.unique(np.sort(groups,1),axis=0,return_inverse=True)
    inv=inv.ravel()
    assert len(inv)==4*len(uniq) and np.all(np.bincount(inv)==4)
    assert np.array_equal(uniq[inv],np.sort(groups,1))
    rng=np.random.default_rng(seed)
    category=np.empty(len(uniq),np.int32)
    category[inv]=labels
    assert np.array_equal(category[inv],labels)
    # Remove permanent within-quartet order before scheduling the added negatives.
    sets=rng.permuted(uniq,axis=1)
    nxt=np.empty((len(uniq),3),np.int32)
    for k in np.unique(category):
        p=rng.permutation(np.flatnonzero(category==k))
        assert len(p)>=4
        for col in range(3):
            nxt[p,col]=np.roll(p,col+1)
    wide=np.column_stack((groups,sets[nxt[inv]].reshape(len(groups),12)))
    check(wide)
    assert np.array_equal(wide[:,:4],groups)
    return wide

def groups():
    guard()
    fit,_=checked()
    g,order,prev=verified('valid')
    t=meta('train')
    y=t['target'][fit]
    cat=t['category'][fit]
    assert len(np.unique(y))==len(y)==16000 and np.array_equal(y,g[:,0])
    wide=expand(g,cat)
    lookup=np.full(50000,-1,np.int32)
    lookup[y]=np.arange(len(y))
    rows=lookup[wide]
    assert (rows>=0).all() and (cat[rows]==cat[:,None]).all()
    assert not np.intersect1d(wide,meta('valid')['target']).size
    sizes,counts=np.unique(np.unique(cat,return_counts=True)[1],return_counts=True)
    proof=dict(seed=3817,labels=digest(cat),fit=digest(fit),order=digest(order),source=sha(Path(__file__)),
               original=sha(EXP/'nested_quartets.json'),sizes=sizes.tolist(),counts=counts.tolist(),
               paper=PAPER,arms={})
    for mode,size in WIDTHS.items():
        a=wide[:,:size]
        check(a)
        exposure=np.bincount(a[:,1:].ravel(),minlength=50000)
        assert (exposure[y]==size-1).all() and exposure.sum()==len(y)*(size-1)
        proof['arms'][mode]=dict(n=len(a),pairs=a.size,group=digest(a),negative_count=size-1)
    assert prev['group']==proof['arms']['four']['group'] and prev['order']==proof['order']
    return wide,order,proof

def block(context,g,ids):
    qi=ids.repeat(g.shape[1])
    di=g[ids].ravel()
    v,l,*_=generate(context,qi,di,'both')
    assert np.array_equal(v.astype(bool).sum(1),l.sum(1)) and ((v==102).sum(1)==6).all()
    return v.reshape(len(ids),g.shape[1],640)

def inputs(mode,rank,emit):
    from controlled_fit import torch,dist
    w=WIDTHS[mode]
    proof=get(EXP/(KEY+'.json'))
    x=torch.empty((16000,w,640),dtype=torch.int32,device='cuda')
    order=torch.empty((8000,2),dtype=torch.int32,device='cuda')
    stamp={}
    if not rank:
        g,q,p=groups()
        assert proof==p
        order.copy_(torch.from_numpy(q))
        ctx=prepare('train')
        h=hashlib.sha256()
        ref=hashlib.sha256()
        for i in range(0,len(g),64):
            if i%1024==0:guard()
            if i%4096==0:emit('prepare',i,w)
            arr=block(ctx,g[:,:w],np.arange(i,i+64))
            h.update(arr.tobytes())
            ref.update(arr[:,:4].tobytes())
            x[i:i+64].copy_(torch.from_numpy(arr))
        assert ref.hexdigest()==get(EXP/'nested_adapter_valid.json')['inputs']
        stamp=dict(full=h.hexdigest(),original=ref.hexdigest(),group=proof['arms'][mode]['group'])
    dist.broadcast(order,0)
    dist.broadcast(x,0)
    assert digest(order.cpu().numpy())==proof['order']
    emit('ready',w,len(x))
    return x,order.reshape(500,2,8,2)[:,:,rank,:].reshape(500,4).long(),stamp

def training_only():
    # These are full-training runs for validation. The 16k selector is correct here,
    # unlike an inner OOF refit where it would expose rows from that fold.
    def gate(kind,args):
        if kind!='open' or not isinstance(args[0],(str,bytes,Path)):return
        name=Path(os.fsdecode(args[0])).name
        if name.startswith(('test_queries.','test.npz','test.json','diagnose_cascade_')):
            raise PermissionError('test data not permitted')
    sys.addaudithook(gate)
    for name in ('test_queries.json','test.npz'):
        try:
            with (D/name).open('rb'):raise AssertionError('gate failed')
        except PermissionError:continue
        raise AssertionError('gate failed')

def test():
    training_only()
    a,q,proof=groups()
    h,o,info=groups()
    assert np.array_equal(a,h) and np.array_equal(q,o) and info==proof
    rows=np.random.default_rng(329).choice(len(a),96,replace=False)
    ctx=prepare('train')
    v=block(ctx,a,rows)
    for n in (4,8):assert np.array_equal(v[:,:n],block(ctx,a[:,:n],rows))
    assert np.array_equal(v[:,::-1],block(ctx,a[:,::-1],rows))
    dest=EXP/(KEY+'.json')
    if dest.exists():assert get(dest)==proof
    else:save(dest,proof)
    print(KEY,'nested prefixes, balanced exposure, disjoint products and generation PASS',proof['sizes'],proof['counts'])
if __name__=='__main__':
    assert sys.argv[1:]==['test']
    test()
