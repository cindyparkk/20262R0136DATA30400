"""Extend a verified candidate group in RAM without changing previous data readers."""
from safe import *
import importlib
import lightgbm as lgb
from fields_data import setup
from fields_fit import fit,register as register_base

BLOCKS={'extended':[('local',24)],'dualce':[('relation',11)],'sparseplus':[('hybrid',17)],
        'stack':[('local',24),('relation',11)],'allheads':[('local',24),('relation',11),('hybrid',17)]}
def block_names(name):
    assert name in BLOCKS
    return [('trial_'+sub,count) for sub,count in BLOCKS[name]]

def provenance(name):
    names=['trial_merged','trial_'+name]+[a for a,_ in block_names(name)]
    for module in names:
        card=get(ROOT/'cards'/(module+'.json'))
        assert card['reviewed'] and card['code_sha']==sha(ROOT/(module+'.py'))
    return dict(source=sha(Path(__file__)),base=sha(ROOT/'fields_data.py'),fit=sha(ROOT/'fields_fit.py'),
                modules={k:sha(ROOT/(k+'.py')) for k in names})

def panels(name):
    guard()
    blocks=block_names(name)
    width=324+sum(c for _,c in blocks)
    x,y,v,order,s,f,sv,fv=setup('merged')
    # The term network uses columns 0, 34, 36, 58 and 119, all in the unchanged prefix.
    assert x.shape==(15230,200,324) and v.shape==(2000,200,324)
    assert np.isfinite(x).all() and np.isfinite(v).all()
    a=np.empty((*x.shape[:2],width),np.float32)
    a[:,:,:324]=x
    del x
    b=np.empty((*v.shape[:2],width),np.float32)
    b[:,:,:324]=v
    del v
    offset=324
    t=meta('train')
    folds=np.load(V1/'cache/folds.npy')
    for source,count in blocks:
        module=importlib.import_module(source)
        ctx=module.prepare()
        p=0
        for i in range(4):
            guard()
            mask=folds==i
            rows=t['idx'][mask]
            cand=np.load(V1/'cache'/f'fold{i}_cand.npy')
            features=module.features(ctx,t,np.flatnonzero(~mask),rows,cand)
            assert features.shape==(*cand.shape,61+count)
            match=cand==t['target'][mask,None]
            keep=match.any(1)
            q=p+int(keep.sum())
            assert np.array_equal(y[p:q],match[keep].argmax(1))
            assert np.array_equal(a[p:q,:,166:227],features[keep,:,:61])
            a[p:q,:,offset:offset+count]=features[keep,:,61:]
            p=q
            print('term append',source,i,p,flush=True)
        assert p==len(a)
        features=module.features(ctx,t,np.arange(16000),meta('valid')['idx'],stage()['cand'])
        assert np.array_equal(b[:,:,166:227],features[:,:,:61])
        b[:,:,offset:offset+count]=features[:,:,61:]
        offset+=count
        del ctx,features
    assert offset==width and np.isfinite(a).all() and np.isfinite(b).all()
    key='trial_'+name
    assert sha(R/key/'model.txt')==get(EXP/(key+'.json'))['model_sha']
    model=lgb.Booster(model_file=str(R/key/'model.txt'))
    ref=model.predict(b.reshape(-1,width),num_threads=6).reshape(len(b),200)
    assert np.array_equal(np.take_along_axis(ref,order,1),np.load(D/(key+'_tree_scores.npy')))
    print('term augmented verified',width,len(a),len(b),flush=True)
    return a,y,b,order,s,f,sv,fv

def register(file):
    guard()
    name=file.stem.removeprefix('trial_').rsplit('_',1)[0]
    assert get(R/('fields_'+name)/'provenance.json')==provenance(name)
    register_base(file)

def main():
    guard()
    name=sys.argv[1]
    assert name in BLOCKS and (ROOT/'cards'/('trial_'+name+'_tree.json')).is_file()
    path=R/('fields_'+name)
    path.mkdir(exist_ok=False)
    info=provenance(name)
    data=panels(name)
    assert info==provenance(name)
    save(path/'provenance.json',info)
    (path/'ready').touch()
    stop=time.monotonic()+1200
    while not (path/'device.json').exists():
        guard()
        if time.monotonic()>stop:raise SystemExit('release idle buffers')
        time.sleep(3)
    launch=get(path/'device.json')
    assert launch['code']==sha(ROOT/'fields_fit.py') and info==provenance(name)
    fit(name,data,launch)

if __name__=='__main__':main()
