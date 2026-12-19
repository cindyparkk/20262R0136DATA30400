"""Build the 212 feature lists once in process memory. No per-query cache exports."""
from safe import *
from fit_list import inputs
import trial_joint as feat
import lightgbm as lgb
import gc

def build():
    guard()
    started=time.monotonic()
    train=meta('train')
    assert len(train['target'])==len(np.unique(train['target']))==16000
    folds=np.load(V1/'cache/folds.npy')
    assert np.bincount(folds).tolist()==[4000]*4
    ctx=feat.prepare()
    x=np.empty((15230,200,212),dtype=np.float32)
    y=np.empty(len(x),dtype=np.int64)
    p=0
    for f in range(4):
        guard()
        test=folds==f
        query=train['idx'][test]
        fit=np.flatnonzero(~test)
        a=np.load(V1/'cache'/f'fold{f}_cand.npy')
        check(a)
        assert np.array_equal(a,np.load(V5/'cache/oof.npy',mmap_mode='r')[test])
        extra=feat.features(ctx,train,fit,query,a)
        label=a==train['target'][test,None]
        keep=label.any(1)
        n=p+int(keep.sum())
        x[p:n,:,:166]=inputs(f)[keep]
        x[p:n,:,166:]=extra[keep]
        y[p:n]=label[keep].argmax(1)
        p=n
        print('sets OOF',f,n,round(time.monotonic()-started,1),flush=True)
    assert p==len(y) and np.isfinite(x).all()
    a=stage()
    va=meta('valid')['idx']
    extended=feat.features(ctx,train,np.arange(len(folds)),va,a['cand'])
    v=np.concatenate([inputs(-1),extended],axis=2)
    del ctx
    gc.collect()
    assert not np.intersect1d(va,train['idx']).size and v.shape==(2000,200,212)
    order=np.take_along_axis(np.argsort(a['cand'],axis=1),np.argsort(np.argsort(a['lam'],axis=1),axis=1),1)
    assert np.array_equal(np.take_along_axis(a['cand'],order,1),a['lam'])
    model=lgb.Booster(model_file=str(R/'trial_joint'/'model.txt'))
    control=model.predict(v.reshape(-1,212),num_threads=6).reshape(len(v),200)
    assert np.array_equal(np.take_along_axis(control,order,1),np.load(D/'trial_joint_tree_scores.npy'))
    print('sets verified',p,round(time.monotonic()-started,1),flush=True)
    return x,y,v,order

def main():
    guard()
    path=R/'sets_a'
    path.mkdir(exist_ok=False)
    batch=build()
    (path/'ready').touch()
    stop=time.monotonic()+900
    while not (path/'device.json').exists():
        guard()
        if time.monotonic()>stop:raise SystemExit('release idle buffers')
        time.sleep(3)
    launch=get(path/'device.json')
    assert sha(ROOT/'train_sets.py')==launch['code']
    import train_sets
    train_sets.fit(batch,launch)
if __name__=='__main__':main()
