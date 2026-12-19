"""Same 24 additional trees as the pooled control, now trained on nested out-of-fold scores."""
from safe import *
from route_models import make_training,lgb,digest,restrict,params,STEPS,basepath
from nested_tree import sources
from evaluate import paired
from stack_folds import parts,first,block
import gc

KEY='nested_tail'
PRIOR='trial_checked_route_pool'
def code():
    return {k:sha(ROOT/(k+'.py')) for k in (KEY,'nested_tree','route_models','nested_compare',
            'stack_compare','stack_folds','nested_adapter','trial_checked_route_pool')}

def check_tree():
    rec=get(EXP/'nested_tree.json')
    assert rec['source']==sources() and rec['control']==sha(EXP/'aligned_audit.json')
    assert rec['model']==sha(R/'nested_tree/model.txt') and rec['params']==sha(EXP/'consensus_fit.json')
    assert len(rec['folds'])==4 and rec['kept']==15230 and rec['training']==16000
    assert rec['width']==364 and rec['model']!=sha(basepath())
    return rec

def replace(t,x,y,ix,j,rec=None):
    from nested_adapter import saved
    guard()
    tag=str(j)
    fit,h,cand=parts(tag)
    raw,obj=saved(tag)
    assert obj['split']['fit']==digest(fit) and obj['split']['held']==digest(h)
    assert obj['split']['candidates']==digest(cand) and len(h)==4000
    assert not np.intersect1d(t['target'][fit],t['target'][h]).size
    if rec is not None:
        a=rec['folds'][j]
        assert a['first']==sha(EXP/f'nested_adapter_{tag}.json') and a['second']==sha(EXP/f'window_fold_{tag}.json')
        assert a['extra']==get(EXP/'aligned_audit.json')['folds'][j]['extra']
    ok=cand==t['target'][h,None]
    keep=ok.any(1)
    n=int(keep.sum())
    assert np.array_equal(y[:n],ok[keep]) and np.array_equal(ix[:n],h[keep])
    z=raw[keep]
    old=x[:n,:,212].copy()
    assert np.array_equal(old,np.load(D/f'strict_{tag}.npy')[keep])
    assert np.array_equal(x[:n,:,324],np.load(D/f'window_fold_{tag}.npy')[keep])
    w=x[:n,:,324].copy()
    assert np.array_equal(first(x[:n],old),x[:n,:,212:227])
    assert np.array_equal(block(w,old),x[:n,:,324:335])
    x[:n,:,212:227]=first(x[:n],z)
    x[:n,:,324:335]=block(w,z)
    assert np.array_equal(z,x[:n,:,212]) and np.array_equal(w,x[:n,:,324])
    assert not np.array_equal(old,z)
    return n

def test():
    restrict()
    from stack_folds import prepare,features
    from fit_list import inputs
    t=meta('train')
    fit,h,c=parts('0')
    extra=features('realigned',prepare(),t,fit,t['idx'][h],c)
    ok=c==t['target'][h,None]
    keep=ok.any(1)
    x=np.concatenate((inputs(0)[keep],extra[keep]),axis=2)
    n=replace(t,x,ok[keep],h[keep],0)
    assert n==len(x)
    assert digest(extra)==get(EXP/'aligned_audit.json')['folds'][0]['extra']
    from nested_adapter import saved
    from stack_folds import refresh
    v=np.load(V1/'cache/fold0_features.npy',mmap_mode='r')
    z=saved('0')[0]
    other=refresh(extra,v,z,extra[:,:,158].copy())
    assert np.array_equal(x[:,:,166:],other[keep])
    print(KEY,'matched all columns',n,flush=True)

def train(verify):
    restrict()
    ref=check_tree()
    dest=EXP/(KEY+'_train.json')
    output=R/KEY/'model.txt'
    assert dest.exists()==verify and output.exists()==verify
    if not verify:output.parent.mkdir(exist_ok=False)
    cfg=get(EXP/'route_models.json')['training']
    assert cfg['params']==params() and cfg['source']['steps']==STEPS==24
    x,y,init,ix=make_training()
    assert digest(ix)==cfg['fit'] and digest(init)==cfg['init']
    old=sha(R/PRIOR/'model.txt')
    assert old==cfg['models']['category_0']['sha']==get(EXP/(PRIOR+'.json'))['model']
    t=meta('train')
    i=0
    for j in range(4):
        n=replace(t,x[i:],y[i:],ix[i:],j,ref)
        assert n==ref['folds'][j]['kept']
        i+=n
        print(KEY,'input',j,i,flush=True)
    assert i==len(y)==15230 and np.isfinite(x).all()
    model=lgb.Booster(model_file=str(R/'nested_tree/model.txt'))
    assert model.num_feature()==364 and model.current_iteration()==112
    chunks=19 if verify else 12
    z=np.concatenate([model.predict(b.reshape(-1,364),num_threads=4) for b in np.array_split(x,chunks)])
    assert np.isfinite(z).all() and len(z)==y.size and not np.array_equal(z,init.ravel())
    ds=lgb.Dataset(x.reshape(-1,364),group=[200]*len(x),label=y.ravel(),init_score=z)
    guard()
    text=lgb.train(params(),ds,STEPS).model_to_string().encode()
    guard()
    if not verify:
        with output.open('xb') as f:f.write(text)
    assert output.read_bytes()==text and sha(output)!=old
    a=dict(source=code(),initial=sha(EXP/'nested_tree.json'),prior=sha(EXP/(PRIOR+'.json')),start=digest(z),
        model=sha(output),steps=STEPS,rows=digest(ix),n=len(x),design=digest(x),params=params())
    if verify:
        assert get(dest)==a
        save(EXP/(KEY+'_retrain.json'),dict(parent=sha(dest),equal=True,model=sha(output)))
    else:save(dest,a)
    print(KEY,'DONE training',verify,len(ix),flush=True)

def evaluate():
    from nested_compare import trees,anchor,predict_tree,term_fields,to_device,predict,torch,norm
    from nested_compare import top,verify,ATTN,reload,read
    from nested_adapter import saved
    guard()
    check_tree()
    tr=get(EXP/(KEY+'_train.json'))
    assert tr['initial']==sha(EXP/'nested_tree.json') and tr['source']==code() and tr['model']==sha(R/KEY/'model.txt')
    assert tr['prior']==sha(EXP/(PRIOR+'.json')) and tr['params']==params()
    base=get(EXP/'nested_compare_full.json')
    assert base['tree']==sha(EXP/'nested_tree.json') and base['source']==code()['nested_compare']
    paths=trees(True)
    tails={'old':R/PRIOR/'model.txt','new':R/KEY/'model.txt'}
    assert sha(tails['old'])==get(EXP/(PRIOR+'.json'))['model']
    t,fit,rows,cand,ids,order,x,_,_=anchor(False)
    assert np.array_equal(rows,meta('valid')['idx']) and np.array_equal(ids,stage()['lam'])
    assert not np.intersect1d(t['target'],meta('valid')['target']).size
    assert sha(R/ATTN/'model.pt')==base['attention']
    net,mu,sd=reload(R/ATTN/'model.pt')
    f,b=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x[:,:,:335])
    side=torch.from_numpy(f).cuda().half(),torch.from_numpy(b).cuda()
    out={};ranks={};reports={};pre={}
    for name,raw in [('reverse',read('reverse')[0]),('adapter',saved('valid')[0])]:
        guard()
        z=np.take_along_axis(raw,np.argsort(order,axis=1),1)
        a=x.copy()
        a[:,:,212:227]=first(x,z)
        a[:,:,324:335]=block(x[:,:,324],z)
        deep=norm(predict(net,(to_device(a[:,:,:335].copy(),mu,sd),*side),order))
        for branch,path in paths.items():
            k=branch+'_'+name
            ref=base['arms'][k]
            assert ref['deep']==digest(deep) and ref['features']==digest(a) and ref['inputs']==digest(raw)
            tree=predict_tree(path,a,order)
            start=.5*(norm(tree)+deep)
            assert ref['scores']==digest(start) and ref['tree']==sha(path)
            pre[k]=top(start,ids)
            final=tree+predict_tree(tails[branch],a,order)
            out[k]=.5*(norm(final)+deep)
            if k=='old_reverse':verify(PRIOR,out[k],ids)
            ranks[k]=top(out[k],ids)
            reports[k]=dict(scores=digest(out[k]),tree=digest(final),tree_model=sha(tails[branch]),
                            deep=digest(deep),top_tree=top(final,ids))
    y=meta('valid')['target']
    for k,r in reports.items():
        branch,enc=k.split('_')
        assert r10(pre[k],y)==base['arms'][k]['hits']
        r.update(hits=r10(ranks[k],y),tree_hits=r10(r.pop('top_tree'),y),vs_best=paired(ranks[k],ranks['old_reverse'],y),
                 vs_first=paired(ranks[k],pre[k],y),vs_tree=paired(ranks[k],ranks['old_'+enc],y),
                 vs_input=paired(ranks[k],ranks[branch+'_reverse'],y))
        print(KEY,k,r['hits'],r['tree_hits'],flush=True)
    assert reports['old_reverse']['hits']==1602
    data=dict(parent=sha(EXP/(KEY+'_train.json')),base=sha(EXP/'nested_compare_full.json'),
              n=len(y),pairs=ids.size,arms=reports)
    return data,out,ids

def main():
    guard()
    mode=sys.argv[1]
    if mode=='test':return test()
    if mode in ['train','retrain']:return train(mode=='retrain')
    assert mode in ('valid','repeat') and sys.argv[2]==KEY+'_'+mode
    import torch
    assert torch.cuda.device_count()==1
    torch.cuda.set_device(0);torch.set_num_threads(2)
    obj,_,_=evaluate()
    dest=EXP/(KEY+'.json')
    if mode=='repeat':
        assert get(dest)==obj
        save(EXP/(KEY+'_repeat.json'),dict(parent=sha(dest),equal=True))
    else:
        assert not dest.exists()
        save(dest,obj)
    print(KEY,'DONE',mode,flush=True)
if __name__=='__main__':main()
