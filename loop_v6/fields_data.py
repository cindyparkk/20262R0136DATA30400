"""Build extended feature lists once in process memory. No per-query cache exports."""
from safe import *
from fit_list import inputs
import importlib
import lightgbm as lgb
import gc

def build(name):
    assert name in ("integrated","views","graph","merged")
    source="trial_"+name
    feat=importlib.import_module(source)
    assert get(ROOT/"cards"/(source+".json"))["code_sha"]==sha(ROOT/(source+".py"))
    assert sha(R/source/"model.txt")==get(EXP/(source+".json"))["model_sha"]
    guard()
    started=time.monotonic()
    train=meta('train')
    assert len(train['target'])==len(np.unique(train['target']))==16000
    folds=np.load(V1/'cache/folds.npy')
    assert np.bincount(folds).tolist()==[4000]*4
    ctx=feat.prepare()
    y=np.empty(15230,dtype=np.int64)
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
        if f==0:
            width=166+extra.shape[2]
            x=np.empty((len(y),200,width),dtype=np.float32)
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
    assert not np.intersect1d(va,train['idx']).size and v.shape==(2000,200,width)
    order=np.take_along_axis(np.argsort(a['cand'],axis=1),np.argsort(np.argsort(a['lam'],axis=1),axis=1),1)
    assert np.array_equal(np.take_along_axis(a['cand'],order,1),a['lam'])
    model=lgb.Booster(model_file=str(R/source/'model.txt'))
    control=model.predict(v.reshape(-1,width),num_threads=6).reshape(len(v),200)
    assert np.array_equal(np.take_along_axis(control,order,1),np.load(D/(source+'_tree_scores.npy')))
    print('sets verified',p,round(time.monotonic()-started,1),flush=True)
    return x,y,v,order


from term_fields import prepare, block, WIDTH, NFEAT

def setup(name):
    guard()
    tr=meta('train')
    fold=np.load(V1/'cache/folds.npy')
    ctx=prepare()
    x,y,v,order=build(name)
    score=np.empty((len(x),WIDTH,NFEAT),np.float32)
    fields=np.empty((len(x),WIDTH,200),np.uint8)
    p=0
    for j in range(4):
        guard()
        ix=fold==j
        a=np.load(V1/'cache'/f'fold{j}_cand.npy')
        keep=(a==tr['target'][ix,None]).any(1)
        cols=a[keep]
        n=p+len(cols)
        rows=tr['idx'][ix][keep]
        assert np.array_equal(cols[np.arange(len(cols)),y[p:n]],tr['target'][ix][keep])
        score[p:n],fields[p:n]=block(ctx,tr,np.flatnonzero(~ix),rows,cols,x[p:n])
        p=n
        print('term OOF',j,n,flush=True)
    assert p==len(y)
    vs,vf=block(ctx,tr,np.arange(16000),meta('valid')['idx'],stage()['cand'],v)
    print('term prepared',len(y),len(v),int((fields>0).sum()),flush=True)
    return x,y,v,order,score,fields,vs,vf

def main():
    guard()
    name=sys.argv[1]
    assert name in ('integrated','views','graph','merged')
    path=R/('fields_'+name)
    path.mkdir(exist_ok=False)
    data=setup(name)
    (path/'ready').touch()
    stop=time.monotonic()+1200
    while not (path/'device.json').exists():
        guard()
        if time.monotonic()>stop:raise SystemExit('release idle buffers')
        time.sleep(3)
    launch=get(path/'device.json')
    assert launch['code']==sha(ROOT/'fields_fit.py')
    import fields_fit
    fields_fit.fit(name,data,launch)
if __name__=='__main__':main()
