"""Change only the second CE input to the frozen 335-column model on validation."""
from safe import *
from evaluate import paired
from evaluate6 import norm
import trial_dualce
from trial_relation import load
from fit_list import inputs
import lightgbm as lgb

def block(z,b):
    def scale(v):return (v-v.mean(1,keepdims=True))/v.std(1,keepdims=True).clip(.001)
    a=scale(z)
    c=scale(b)
    rank=np.sort(z,axis=1)
    gap=z-rank[:,-1:]
    p=np.exp(gap)
    return np.stack([z,a,gap,z-rank[:,-10:-9],z-rank[:,-30:-29],p/p.sum(1,keepdims=True),a-c,a+c,
                     np.minimum(a,c),np.maximum(a,c),np.abs(a-c)],axis=-1).astype('float32')

def replace(x,z):
    assert x.shape==(*z.shape,335)
    x[:,:,324:]=block(z,x[:,:,212])
    assert np.isfinite(x).all()

def selftest():
    rng=np.random.default_rng(7273)
    x=rng.normal(size=(3,200,335)).astype('float32')
    z=rng.normal(size=(3,200)).astype('float32')
    z[0]=1.
    frozen=x.copy()
    replace(x,z)
    assert np.array_equal(x[:,:,:324],frozen[:,:,:324])
    assert np.array_equal(x[:,:,324],z)
    assert np.allclose(x[:,:,329].sum(1),1)
    y=np.argsort(z,axis=1)
    assert not np.take_along_axis(x[:,:,327],y[:,[-10]],axis=1).any()
    assert not np.take_along_axis(x[:,:,328],y[:,[-30]],axis=1).any()
    r=rng.permutation(200)
    replace(frozen,z)
    assert np.allclose(frozen[:,r,324:],block(z[:,r],x[:,r,212]),atol=2.e-6)
    print('shift layout, cutoff and ordering PASS')

def control():
    t=meta('train')
    fit=np.arange(16000)
    rows=meta('valid')['idx']
    cand=stage()['cand']
    ids=stage()['lam']
    assert not np.intersect1d(t['idx'][fit],rows).size
    order=np.take_along_axis(np.argsort(cand,axis=1),np.argsort(np.argsort(ids,axis=1),axis=1),axis=1)
    assert np.array_equal(np.take_along_axis(cand,order,1),ids)
    reverse=np.argsort(order,axis=1)
    assert np.array_equal(np.take_along_axis(ids,reverse,1),cand)
    ext=trial_dualce.features(trial_dualce.prepare(),t,fit,rows,cand)
    x=np.concatenate([inputs(-1),ext],axis=2)
    assert x.shape==(2000,200,335)
    before,spec=load('valid',ids)
    raw=np.take_along_axis(before,reverse,1)
    assert np.array_equal(block(raw,x[:,:,212]),x[:,:,324:])
    return t,fit,rows,cand,ids,order,reverse,x,spec

def variant(mode,spec,reverse):
    from window_audit import source
    name='window_review' if mode=='review' else 'window_valid'
    a=get(EXP/(name+'.json'))
    assert a['checkpoint']==spec['saved'] and a['mode']==mode and a['pairs']==400000
    assert a['source']==sha(ROOT/'window_infer.py') and a['preprocess']==source()
    assert a['mapping']==sha(ROOT/'fixed_batches.py') and a['panel']==sha(ROOT/'window_panel.py')
    src=D/(name+'.npy')
    assert a['sha']==sha(src)
    z=np.load(src).astype('float32')
    assert z.shape==reverse.shape and np.isfinite(z).all()
    return np.take_along_axis(z,reverse,1),a['sha']

def run():
    guard()
    which,run=sys.argv[1:]
    assert (which,run) in [('tree','shift_tree'),('blend','shift_blend')]
    ref='trial_dualce_'+which
    stamp=get(ROOT/'cards'/(ref+'.json'))
    assert stamp['reviewed'] and stamp['code_sha']==sha(ROOT/(ref+'.py'))
    for mode in ('review','both'):
        assert not (EXP/f'shift_{mode}_{which}.json').exists()
        assert not (D/f'shift_{mode}_{which}.npy').exists()
    selftest()
    t,fit,rows,cand,ids,order,reverse,x,spec=control()
    path=R/'trial_dualce'/'model.txt'
    assert sha(path)==get(EXP/'trial_dualce.json')['model_sha']
    tree=lgb.Booster(model_file=str(path))
    def predict_tree():
        score=tree.predict(x.reshape(-1,335),num_threads=6).reshape(ids.shape)
        return np.take_along_axis(score,order,1)
    orig_tree=predict_tree()
    assert np.array_equal(orig_tree,np.load(D/'trial_dualce_tree_scores.npy'))
    ref_top=np.load(D/(ref+'_top10.npy'))
    assert np.array_equal(ids,np.load(D/(ref+'_ids.npy')))
    def top(scores):
        return np.take_along_axis(ids,np.argsort(-scores,axis=1,kind='stable')[:,:10],1)
    if which=='blend':
        from replay_ranker import verify_component,Unified,to_device,torch,predict,term_fields
        assert int(os.environ['WORLD_SIZE'])==torch.cuda.device_count()==1
        torch.cuda.set_device(0)
        torch.set_num_threads(3)
        a=verify_component('trial_dualce_deep')
        p=R/'trial_dualce_deep'/'model.pt'
        assert a['sha']==sha(p) and a['script']==sha(ROOT/'fields_fit.py')
        b=torch.load(p,map_location='cpu',weights_only=True)
        model=Unified(670,True).cuda()
        model.load_state_dict(b['state'])
        features,flags=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x)
        static=torch.from_numpy(features).cuda().half(),torch.from_numpy(flags).cuda()
        def neural():
            device=to_device(x,b['mean'].cuda(),b['std'].cuda())
            return predict(model,(device,*static),order)
        direct=neural()
        error=float(np.max(np.abs(direct-np.load(D/'trial_dualce_deep_scores.npy'))))
        assert error<1.e-4
        init=.5*(norm(orig_tree)+norm(direct))
    else:
        init=orig_tree
        error=0.
    assert np.array_equal(top(init),ref_top)
    print('shift control equal',which,len(ids),error,flush=True)
    scored=[]
    for mode in ('review','both'):
        guard()
        z,sig=variant(mode,spec,reverse)
        replace(x,z)
        s=predict_tree()
        if which=='blend':
            ctl=get(EXP/f'shift_{mode}_tree.json')
            assert ctl['source']==sha(Path(__file__)) and ctl['ce']==sig
            assert np.array_equal(s,np.load(D/f'shift_{mode}_tree.npy'))
            s=.5*(norm(s)+norm(neural()))
        assert s.shape==ids.shape and np.isfinite(s).all()
        scored.append((mode,s,sig))
    y=meta('valid')['target']
    assert r10(ref_top,y)==stamp['hits']
    for mode,s,sig in scored:
        k='shift_'+mode+'_'+which
        chosen=top(s)
        persist(D/(k+'.npy'),s)
        summary=dict(n=len(y),pairs=s.size,hits=r10(chosen,y),reference=ref,vs_control=paired(chosen,ref_top,y),
                     sha=sha(D/(k+'.npy')),source=sha(Path(__file__)),tree=sha(path),ce=sig,control_error=error)
        save(EXP/(k+'.json'),summary)
        print(k,'DONE',summary['hits'],summary['vs_control'],flush=True)

def register(file):
    guard()
    key=file.stem
    k=key.removeprefix('trial_')
    _,mode,kind=k.split('_')
    assert mode in ('review','both') and kind in ('tree','blend')
    info=get(EXP/(k+'.json'))
    assert info['reference']=='trial_dualce_'+kind and info['source']==sha(Path(__file__))
    assert info['sha']==sha(D/(k+'.npy')) and info['tree']==sha(R/'trial_dualce'/'model.txt')
    card=get(ROOT/'cards'/(info['reference']+'.json'))
    assert card['reviewed'] and card['training_data']=='train_only' and card['split']=='valid'
    target=ROOT/'cards'/(key+'.json')
    assert not target.exists()
    s=np.load(D/(k+'.npy'))
    ids=stage()['lam']
    assert np.array_equal(ids,np.load(D/(info['reference']+'_ids.npy')))
    chosen=np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable')[:,:10],1)
    y=meta('valid')['target']
    assert r10(chosen,y)==info['hits']
    assert info['vs_control']==paired(chosen,np.load(D/(info['reference']+'_top10.npy')),y)
    os.link(D/(info['reference']+'_ids.npy'),D/(key+'_ids.npy'))
    os.link(D/(k+'.npy'),D/(key+'_scores.npy'))
    persist(D/(key+'_top10.npy'),chosen)
    save(EXP/(key+'.json'),info)
    card.update(key=key,code_sha=sha(file),implementation=sha(Path(__file__)),hits=info['hits'],
        sources=sorted(set(card['sources']+['https://arxiv.org/abs/2111.09852'])),
        hypothesis='Can candidate-specific windows improve the frozen two-CE ranker?')
    save(target,card)
    print(key,info['hits'],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['test']:selftest()
    else:run()
