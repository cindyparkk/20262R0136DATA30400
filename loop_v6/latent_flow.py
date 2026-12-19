"""Hold training features fixed and compare lexical and four-encoder item kernels."""
from safe import *
import gc,io
from kernel_flow import (torch,cpu,claim,stats,pack,norm,top,paired,digest,graphs,context,
    parts,threadpool_limits,replay,network,learn,provenance as original)
from term_flow import root
from joint_tail import first,block,trees,predict_tree
from latent_links import ops,catalog,dependencies,METHODS,test as check_ops
KEY='latent_flow'
BEST='trial_checked_grid_repeat_hierarchy'
MODES=METHODS

def provenance():
    guard()
    names=['kernel_flow','rotation_repeat','rotation_repeat_stack','cross_grid',BEST,'verify_'+BEST]
    return dict(script=sha(Path(__file__)),base=original(),catalog=dependencies(),
                reports={k:sha(EXP/(k+'.json')) for k in names},
                folds=[sha(EXP/f'latent_links_{k}.json') for k in '0123'])

def panel(ctx,tag,keep=None,emit=lambda *a:None):
    guard()
    q,d=ctx
    train,held,cand=parts(tag)
    t=meta('train')
    if tag=='valid':
        assert keep is None and np.array_equal(cand,stage()['lam'])
        ids=stage()['cand']
        rows=meta('valid')['idx']
        ix=np.arange(len(ids))
        seed=3654
    else:
        proof=get(EXP/('latent_links_'+tag+'.json'))
        assert proof['source']==dependencies() and proof['panels']==digest(cand)
        assert np.array_equal(keep,(cand==t['target'][held,None]).any(1))
        ids=cand
        rows=t['idx'][held]
        ix=np.flatnonzero(keep)
        seed=3650+int(tag)
    assert not np.intersect1d(t['idx'][train],rows).size
    rng=np.random.default_rng(seed)
    perm=np.stack([rng.permutation(200) for _ in ids])
    mats=np.empty((len(MODES),len(ix),200,200),'f2')
    with threadpool_limits(1,user_api='blas'):
        vec,rec=catalog(tag)
        if tag!='valid':assert rec==proof['record']
        for i,j in enumerate(ix):
            if i%128==0:guard()
            if i%1000==0:emit('graph',tag,i)
            r=rows[j]
            c=ids[j]
            text,_=graphs(d[c],q.indices[q.indptr[r]:q.indptr[r+1]])
            for a,k in enumerate(ops(text,vec[0,c],vec[1,c],perm[j])):
                mats[a,i]=k
    assert not mats.diagonal(axis1=2,axis2=3).any()
    for a in mats:
        assert np.isfinite(a).all() and np.abs(a.sum(2,dtype='f4')-1.).max()<.01
    return mats,dict(tag=tag,n=len(ix),candidates=digest(ids),proof=rec,graphs=[digest(m) for m in mats])

def prepare(y,emit):
    ctx=context()
    out=np.empty((len(MODES),len(y),200,200),'f2')
    t=meta('train')
    start=0
    evidence=[]
    for tag in '0123':
        guard()
        _,h,ids=parts(tag)
        z=ids==t['target'][h,None]
        keep=z.any(1)
        end=start+int(keep.sum())
        assert np.array_equal(y[start:end],z[keep].argmax(1))
        a,proof=panel(ctx,tag,keep,emit)
        out[:,start:end]=a
        evidence.append(proof)
        del a
        start=end
    assert start==len(y)
    v,info=panel(ctx,'valid',emit=emit)
    return out,v,evidence+[info]

def repeat(x,ids,order):
    guard()
    path=D/'rotation_repeat.npy'
    new=get(EXP/'rotation_repeat_stack.json')
    assert new['cache']==sha(path) and new['parent']==sha(EXP/'rotation_repeat.json')
    assert np.array_equal(ids,stage()['lam'])
    rev=np.argsort(order,1)
    assert np.array_equal(np.take_along_axis(ids,rev,1),stage()['cand'])
    raw=np.load(path).astype('f4')
    assert digest(raw)==new['inputs']==get(EXP/'rotation_repeat.json')['tested']['scores']
    z=np.take_along_axis(raw,rev,1)
    a=x.copy()
    a[:,:,212:227]=first(x,z)
    a[:,:,324:335]=block(x[:,:,324],z)
    category=root.extra(root.prepare(),meta('train'),np.arange(16000),meta('valid')['idx'],stage()['cand'])
    full=np.concatenate((a,category),axis=2)
    assert digest(full)==new['features']
    tail=R/'nested_tail/model.txt'
    assert sha(tail)==get(EXP/'nested_tail_train.json')['model']
    tree=predict_tree(trees(True)['new'],full,order)+predict_tree(tail,full,order)
    assert digest(tree)==new['kernel']['tail']['tree']
    return a,tree

def run():
    guard()
    origin=provenance()
    old=get(EXP/'kernel_flow.json')
    assert old['source']==original() and get(EXP/('verify_'+BEST+'.json'))['equal']
    out=R/KEY
    dest=EXP/(KEY+'.json')
    assert not dest.exists()
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    def emit(*a):print(KEY,round(time.monotonic()-start,1),*a,flush=True)
    train,y,valid,ids,order,score=cpu(emit)
    x2,tree=repeat(valid[0],ids,order)
    assert digest(score['tail'])==old['arms']['full_tail']['tree']
    gc.collect()
    fixed,validation,proof=prepare(y,emit)
    emit('ready',len(y),len(ids))
    (out/'ready').touch()
    stop=time.monotonic()+3600
    while not (out/'device.json').exists():
        guard()
        if time.monotonic()>stop:raise SystemExit('gpu claim wait expired')
        time.sleep(4)
    guard()
    claim(get(out/'device.json'))
    torch.set_num_threads(3)
    mean,std=stats(train[0])
    data=pack(*train,mean,std)
    a,b,c=pack(*valid,mean,std)
    from aligned_fit import to_device
    second=to_device(x2,mean,std)
    del x2,train,valid
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    training={};values={};deep={};snapshots={}
    for j,mode in enumerate(MODES):
        guard()
        aug=(*data,torch.from_numpy(fixed[j]).cuda())
        edges=torch.from_numpy(validation[j]).cuda()
        net,hist=learn(mode,aug,target,emit)
        del aug
        z=replay(net,(a,b,c,edges),order)
        z2=replay(net,(second,b,c,edges),order)
        if mode=='full':
            base=old['training'][mode]
            assert hist==base['history'] and digest(z)==base['deep']
            p=R/'kernel_flow'/'full.pt'
            assert sha(p)==base['model']
            buf=p.read_bytes()
        else:
            memory=io.BytesIO()
            torch.save(dict(state=net.state_dict(),mean=mean,std=std),memory)
            buf=memory.getvalue()
            snapshots[mode]=buf
        blob=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
        assert torch.equal(blob['mean'],mean.cpu()) and torch.equal(blob['std'],std.cpu())
        clone=network(mode)
        clone.load_state_dict(blob['state'],strict=True)
        for name,x,s,t in [('once',a,z,score['tail']),('repeat',second,z2,tree)]:
            assert np.array_equal(s,replay(clone,(x,b,c,edges),order))
            key=mode+'_'+name
            deep[key]=s
            values[key]=.5*(norm(t)+s)
        assert all(torch.equal(v.cpu(),blob['state'][k]) for k,v in net.state_dict().items())
        training[mode]=dict(model=hashlib.sha256(buf).hexdigest(),history=hist,
                            parameters=sum(v.numel() for v in net.parameters()))
        del blob,clone,net,edges
    assert digest(values['full_once'])==old['arms']['full_tail']['scores']
    assert digest(values['full_repeat'])==get(EXP/'cross_grid.json')['arms']['repeat_full']['scores']
    guard()
    gold=meta('valid')['target']
    ranked={k:top(v,ids) for k,v in values.items()}
    best=np.load(D/(BEST+'_top10.npy'))
    proof_path=D/(BEST+'_scores.npy')
    assert sha(proof_path)==get(EXP/('verify_'+BEST+'.json'))['sha']==get(EXP/(BEST+'.json'))['sha']
    assert np.array_equal(best,top(np.load(proof_path),ids))
    assert r10(best,gold)==1618
    reports={}
    for name,r in ranked.items():
        mode,kind=name.split('_')
        t=tree if kind=='repeat' else score['tail']
        reports[name]=dict(hits=r10(r,gold),tree_hits=r10(top(t,ids),gold),
            deep_hits=r10(top(deep[name],ids),gold),deep=digest(deep[name]),scores=digest(values[name]),
            tree=digest(t),vs_best=paired(r,best,gold),vs_control=paired(r,ranked['full_'+kind],gold))
        emit(name,reports[name]['hits'],reports[name]['deep_hits'])
    guard()
    assert origin==provenance()
    saved=[]
    for mode,buf in snapshots.items():
        if max(reports[mode+'_'+s]['hits'] for s in ('once','repeat'))>1618:
            path=out/(mode+'.pt')
            with path.open('xb') as fp:fp.write(buf)
            assert sha(path)==training[mode]['model']
            saved.append(mode)
    save(dest,dict(proof=proof,saved=saved,source=origin,n=len(gold),kept=len(y),training=training,arms=reports))
    emit('DONE',len(reports))

if __name__=='__main__':
    guard()
    if sys.argv[1:]==['test']:
        with threadpool_limits(1,user_api='blas'):
            check_ops()
            v,r=catalog('valid')
            assert len(r['inputs'])==4
        print(KEY,'valid catalog PASS',v.shape,flush=True)
    else:
        assert sys.argv[1:]==[KEY]
        run()
