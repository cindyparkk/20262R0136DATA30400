"""Matched OOF tree experiments. Keep the 166-feature control and fixed fusion intact."""
from safe import *
from fit_list import inputs
from evaluate import paired
from evaluate6 import norm
import lightgbm as lgb

def train(module):
    key=module.KEY
    tr=meta('train')
    folds=np.load(V1/'cache/folds.npy')
    assert np.bincount(folds).tolist()==[4000]*4
    assert len(np.unique(tr['idx']))==len(np.unique(tr['target']))==16000
    ctx=module.prepare()
    y=np.empty((15230,200),dtype=np.float32)
    start=0
    for i in range(4):
        guard()
        ix=folds==i
        learn=np.flatnonzero(~ix)
        query=tr['idx'][ix]
        assert not np.intersect1d(tr['idx'][learn],query).size
        a=np.load(V1/'cache'/f'fold{i}_cand.npy')
        assert np.array_equal(a,np.load(V5/'cache/oof.npy',mmap_mode='r')[ix])
        check(a)
        extra=module.features(ctx,tr,learn,query,a)
        assert extra.shape[:2]==a.shape and np.isfinite(extra).all()
        if i==0:
            width=166+extra.shape[-1]
            x=np.empty((15230,200,width),dtype='float32')
        truth=a==tr['target'][ix,None]
        valid=truth.any(1)
        end=start+int(valid.sum())
        x[start:end,:,:166]=inputs(i)[valid]
        x[start:end,:,166:]=extra[valid]
        y[start:end]=truth[valid]
        start=end
        print(key,'OOF',i,start,width,flush=True)
    assert start==len(x) and np.isfinite(x).all() and (y.sum(1)==1).all()
    params=get(EXP/'consensus_fit.json')['parameters']
    assert params['objective']=='lambdarank'
    ds=lgb.Dataset(x.reshape(-1,width),label=y.ravel(),group=[200]*len(x))
    def tick(env):
        if (env.iteration+1)%10==0:
            guard()
            print(key,'train',env.iteration+1,flush=True)
    model=lgb.train(params,ds,112,callbacks=[tick])
    model.save_model(str(R/key/'model.txt'))

def predict(module):
    guard()
    t=meta('train')
    query=meta('valid')['idx']
    assert not np.intersect1d(t['idx'],query).size
    a=stage()
    extra=module.features(module.prepare(),t,np.arange(len(t['idx'])),query,a['cand'])
    assert extra.shape[:2]==(2000,200) and np.isfinite(extra).all()
    x=np.concatenate((inputs(-1),extra),axis=2)
    model=lgb.Booster(model_file=str(R/module.KEY/'model.txt'))
    v=model.predict(x.reshape(-1,x.shape[-1]),num_threads=8).reshape(len(query),200)
    ids=a['lam']
    ix=np.take_along_axis(np.argsort(a['cand'],axis=1),np.argsort(np.argsort(ids,axis=1),axis=1),1)
    assert np.array_equal(np.take_along_axis(a['cand'],ix,1),ids)
    tree=np.take_along_axis(v,ix,1)
    def val(k):return np.load(D/f'valid_{k}.npy')
    def combine(z):
        mean=np.mean([norm(q) for q in [z,val('softmax'),val('xendcg')]],0)
        return .2*norm(1/(61.+ix))+.4*norm(mean)+.4*norm(val('spread'))
    assert np.allclose(combine(val('consensus')),np.load(D/'epoch_001_scores.npy'),rtol=1.e-7,atol=1.e-7)
    score=combine(tree)
    top=np.take_along_axis(ids,np.argsort(-score,axis=1,kind='stable')[:,:10],1)
    return dict(ids=ids,tree=tree,scores=score,top10=top)

def evaluate(module,verify):
    key=module.KEY
    p=predict(module)
    for k,v in p.items():
        path=D/f'{key}_{k}.npy'
        if verify:assert np.array_equal(v,np.load(path))
        else:persist(path,v)
    y=meta('valid')['target']
    assert len(y)==2000 and not np.intersect1d(y,meta('train')['target']).size
    hit=r10(p['top10'],y)
    tree=r10(np.take_along_axis(p['ids'],np.argsort(-p['tree'],axis=1,kind='stable')[:,:10],1),y)
    report=dict(hits=hit,tree_hits=tree,vs_initial=paired(p['top10'],np.load(D/'epoch_001_top10.npy'),y),
        vs_bridge=paired(p['top10'],np.load(D/'trial_bridge_top10.npy'),y),model_sha=sha(R/key/'model.txt'),
        implementation=sha(Path(__file__)),code_sha=sha(Path(module.__file__)))
    if verify:
        assert report==get(EXP/(key+'.json'))
        card=ROOT/'cards'/(key+'.json')
        assert not card.exists()
        save(card,dict(key=key,split='valid',n=2000,training_data='train_only',
            base_models=['nomic','mlm','dlm','ltg','scratch'],sources=module.SOURCES,
            hypothesis=module.HYPOTHESIS,reviewed=True,code_sha=report['code_sha'],
            implementation=report['implementation'],hits=hit))
    else:save(EXP/(key+'.json'),report)
    print(key,'registered' if verify else 'done',hit,tree,flush=True)

def start(module):
    guard()
    key=module.KEY
    assert Path(module.__file__).stem==key
    if sys.argv[1:]==['train']:
        assert not (EXP/(key+'.json')).exists()
        (R/key).mkdir(exist_ok=False)
        train(module)
        evaluate(module,False)
    elif sys.argv[1:]==['register']:evaluate(module,True)
    else:raise ValueError('train or register')
