"""Recheck fold exclusion, then add four distinct OOF negatives per training query."""
from safe import *
from ce_tax import mining,pack,torch
from long_check import prepare,generate,sources
import lightgbm as lgb

def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()

def groups(n):
    assert n in (4,8)
    old,info=mining('plain')
    assert info==get(EXP/'trial_ce_plain.json')['negatives']
    if n==4:return old
    ranked=np.load(V5/'cache/lam.npy')
    out=np.empty((len(old),8),old.dtype)
    out[:,:4]=old
    rng=np.random.default_rng(971207)
    for i,row in enumerate(ranked):
        wrong=row[row!=old[i,0]]
        for j,(a,b) in enumerate(((0,5),(5,10),(10,18),(18,49)),4):
            valid=[k for k in wrong[a:b] if k not in old[i,1:]]
            out[i,j]=rng.choice(valid)
    check(out)
    assert np.array_equal(out[:,:4],old)
    assert (out[:,1:,None]==ranked[:,None,:50]).any(2).all()
    return out

def folds():
    t=meta('train')['target']
    assert len(np.unique(t))==len(t)==16000
    idx=np.load(V1/'cache/folds.npy')
    assert np.bincount(idx).tolist()==[4000]*4
    raw=np.load(V5/'cache/oof.npy')
    ref=np.load(V5/'cache/lam.npy')
    pool=np.load(V5/'cache/fixed_pool.npy')
    runs=get(V5/'exports/fold_audit.json')
    trees=get(V5/'exports/lambda_folds.json')
    for i in range(4):
        guard()
        held=idx==i
        rows=np.flatnonzero(~held & (pool==t[:,None]).any(1))
        assert runs[i]['held_hash']==digest(t[held]) and runs[i]['overlap']==0
        assert len(runs[i]['models'])==4 and runs[i]['train']==12000
        assert not np.intersect1d(t[held],t[rows]).size
        assert trees['folds'][i]['train_row_sha']==digest(rows)
        assert np.array_equal(np.load(V1/'cache'/f'fold{i}_cand.npy'),raw[held])
        tree=lgb.Booster(model_file=str(V5/'cache'/f'fold{i}_lambda.txt'))
        assert tree.num_trees()==112 and tree.feature_name()==trees['features']
        x=np.load(V1/'cache'/f'fold{i}_features.npy',mmap_mode='r')[:,:,36:122]
        s=tree.predict(x.reshape(-1,86),num_threads=5).reshape(4000,200)
        assert np.array_equal(np.take_along_axis(raw[held],np.argsort(-s,axis=1,kind='stable'),1),ref[held])
        print('verified',i,int(held.sum()),len(rows),flush=True)
    return dict(folds=4,overlap=0,training=16000,rank=digest(ref),candidates=digest(raw))

def panel(g,independent=False):
    data=prepare('train')
    n=g.shape[1]
    x=np.empty((16000,n,640),np.int32)
    tally=np.zeros((n,3),np.int64)
    if independent:
        q,d=data[2],data[3][:,1:]
        batch=tuple(torch.as_tensor(a.astype(np.int64)) for a in (q,(q!=0).sum(1),d,(d!=0).sum(1)))
    for i in range(0,len(g),128):
        if i%1024==0:guard()
        qi=np.arange(i,i+128).repeat(n)
        di=g[i:i+128].ravel()
        tokens,lens,*diff=generate(data,qi,di,'both')
        assert np.array_equal((tokens!=0).sum(1),lens.sum(1))
        if independent:
            control=generate(data,qi,di,'control')[0]
            ref,mask=pack(batch,torch.as_tensor(qi),torch.as_tensor(di.astype(np.int64)))
            assert np.array_equal(control,ref.numpy()) and np.array_equal(mask.numpy(),tokens!=0)
        x[i:i+128]=tokens.reshape(128,n,640)
        tally+=np.stack(diff,1).reshape(128,n,3).sum(0)
    assert tally[:4].tolist()==get(EXP/'long_check.json')['changed'][2]
    def stamp(k):
        return dict(group=digest(g[:,:k]),pairs=16000*k,changed=tally[:k].tolist())
    return x,{str(k):stamp(k) for k in (4,8) if k<=n}

def audit():
    guard()
    torch.set_num_threads(2)
    assert get(EXP/'long_check.json')['code']==sources()
    f=folds()
    g=groups(8)
    assert np.array_equal(g[:,:4],groups(4))
    x,info=panel(g,True)
    result=dict(**f,groups=info,code=sha(Path(__file__)),spans=sources())
    dest=EXP/'span_groups.json'
    if dest.exists():assert get(dest)==result
    else:save(dest,result)
    print('span audit PASS',x.shape,np.array(info['8']['changed']).sum(0).tolist(),flush=True)

if __name__=='__main__':audit()
