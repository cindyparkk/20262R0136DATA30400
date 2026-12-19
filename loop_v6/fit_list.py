"""Train only on out-of-fold development candidates. No validation labels in this process."""
from safe import *
import lightgbm as lgb
def inputs(f):
    V='valid' if f==-1 else 'fold'+str(f)
    source=D/'valid_base.npy' if f==-1 else V1/'cache'/f'{V}_features.npy'
    from compact_cache import arr
    x=arr(source);z=arr(D/f'{V}_evidence.npy')
    assert x.shape[1:]==(200,126) and z.shape[1:]==(200,40)
    return np.concatenate((x,z),axis=-1)
def panels():
    t=meta('train')['target']
    fold=np.load(V1/'cache/folds.npy')
    assert len(t)==len(np.unique(t))==16000
    pos=np.zeros((16000,200),bool)
    for i in range(4):
        p=np.load(V1/'cache'/f'fold{i}_cand.npy')
        assert np.array_equal(p,np.load(V5/'cache/oof.npy',mmap_mode='r')[fold==i])
        pos[fold==i]=p==t[fold==i,None]
    count=int(pos.sum())
    assert count==15230 and pos.sum(1).max()==1
    x=np.empty((count,200,166),np.float32)
    y=np.empty((count,200),np.float32)
    n=0
    for i in range(4):
        a=pos[fold==i]
        idx=a.any(1)
        values=inputs(i)
        x[n:n+idx.sum()]=values[idx]
        y[n:n+idx.sum()]=a[idx]
        n+=idx.sum()
        del values
    assert n==count and (y.sum(1)==1).all() and np.isfinite(x).all()
    return x,y
def logloss(z,ds):
    t=ds.get_label().reshape(-1,200)
    s=z.reshape(-1,200)
    p=np.exp(s-s.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    return (p-t).ravel(), np.maximum(1.e-5,p*(1-p)).ravel()
def train(tag):
    guard()
    assert tag in ['consensus','softmax','xendcg','base_softmax']
    dest=R/tag;dest.mkdir(exist_ok=False)
    start=time.monotonic()
    x,y=panels()
    dp=126 if tag=='base_softmax' else 166
    params=get(V1/'exports/lambda.json')['parameters']
    params.update(num_threads=8,seed=304,verbosity=-1,deterministic=True,force_col_wise=True)
    rounds=112
    if tag.endswith('softmax'):
        params.update(objective=logloss,learning_rate=.055,lambda_l2=3.,num_leaves=24,max_delta_step=1.5)
        rounds=145
    elif tag=='xendcg':
        params.update(objective='rank_xendcg',learning_rate=.055,num_leaves=31,lambda_l2=.6)
        rounds=155
    ds=lgb.Dataset(x[:,:,:dp].reshape(-1,dp),label=y.ravel(),group=[200]*len(x))
    def progress(env):
        if (env.iteration+1)%20==0:
            guard();print(tag,env.iteration+1,round(time.monotonic()-start,1),flush=True)
    model=lgb.train(params,ds,rounds,callbacks=[progress])
    model.save_model(str(dest/'model.txt'))
    loaded=lgb.Booster(model_file=str(dest/'model.txt'))
    valid=inputs(-1)
    pred=loaded.predict(valid[:,:,:dp].reshape(-1,dp),num_threads=8).reshape(2000,200)
    a=stage()
    loc=np.argsort(a['cand'],axis=1)
    order=np.take_along_axis(loc,np.argsort(np.argsort(a['lam'],axis=1),axis=1),axis=1)
    assert np.array_equal(np.take_along_axis(a['cand'],order,1),a['lam'])
    scores=np.take_along_axis(pred,order,1)
    assert np.isfinite(scores).all()
    path=D/f'valid_{tag}.npy'
    persist(path,scores)
    if callable(params['objective']):params['objective']='softmax_cross_entropy'
    save(EXP/(tag+'_fit.json'),dict(name=tag,train_queries=len(y),source='4-fold OOF',features=dp,
        parameters=params,trees=loaded.num_trees(),sha=sha(path),model_sha=sha(dest/'model.txt'),seconds=time.monotonic()-start))
    print('DONE',tag,flush=True)
if __name__=='__main__':train(sys.argv[1])
