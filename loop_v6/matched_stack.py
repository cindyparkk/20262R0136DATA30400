"""Refit both branches in each OOF condition. Validate each single change before combining."""
from safe import *
from aligned_fit import reload,sources,MODES,key as attention
from stack_compare import anchor,REF,predict_tree,verify_component,term_fields,to_device,predict,torch,norm,digest
from evaluate import paired

def key(mode):
    assert mode in MODES[1:]
    return 'trial_both_'+mode

def top(z,ids):
    assert np.isfinite(z).all()
    return np.take_along_axis(ids,np.argsort(-z,1,kind='stable')[:,:10],1)

def verify(k,z,ids):
    a=verify_component(k)
    path=D/(k+'_scores.npy')
    assert a['sha']==sha(path) and np.array_equal(z,np.load(path))
    assert np.array_equal(np.load(D/(k+'_ids.npy')),ids)
    assert np.array_equal(top(z,ids),np.load(D/(k+'_top10.npy')))
    return a

def prepared():
    t,fit,rows,cand,ids,order,v,frozen,tree=anchor(False)
    terms,flags=term_fields.block(term_fields.prepare(),t,fit,rows,cand,v[:,:,:335])
    side=torch.from_numpy(terms).cuda().half(),torch.from_numpy(flags).cuda()
    valid=v[:,:,:335].copy()
    original=.5*(norm(tree)+frozen)
    verify(REF,original,ids)
    return ids,order,v,valid,side,frozen,tree,original

def run():
    guard()
    action,job=sys.argv[1:]
    assert action in ('check','store','verify') and job=='both_'+action
    assert torch.cuda.device_count()==1
    dest=EXP/(job+'.json')
    assert not dest.exists()
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    cfg=sources()
    ids,order,v,valid,side,frozen,tree,original=prepared()
    reports={}
    buffers={}
    for mode in MODES:
        guard()
        k=attention(mode)
        path=R/k/'model.pt'
        net,m,s=reload(path)
        x=to_device(valid,m,s)
        deep=norm(predict(net,(x,*side),order))
        a=.5*(norm(tree)+deep)
        r=verify(k,a,ids)
        assert r['model']==sha(path) and r['origin']==cfg and r['attention']==digest(deep)
        if mode=='control':
            assert np.array_equal(deep,frozen) and np.array_equal(a,original)
            print(job,'control',a.size,flush=True)
            continue
        tree_id='trial_'+mode
        fresh=predict_tree(R/tree_id/'model.txt',v,order)
        b=.5*(norm(fresh)+frozen)
        u=verify(tree_id,b,ids)
        assert u['model']==sha(R/tree_id/'model.txt')
        assert u['attention']==digest(frozen) and u['validation']==r['valid']==digest(v)
        z=.5*(norm(fresh)+deep)
        y=meta('valid')['target']
        pred=top(z,ids)
        rec=dict(source=sha(Path(__file__)),mode=mode,n=len(z),pairs=z.size,hits=r10(pred,y),validation=r['valid'],
            attention=r['sha'],tree=u['sha'],scores=digest(z),vs_ref=paired(pred,top(original,ids),y),
            vs_tree=paired(pred,top(b,ids),y),vs_attention=paired(pred,top(a,ids),y))
        print(job,mode,rec['hits'],rec['vs_ref'],flush=True)
        reports[mode]=rec
        buffers[mode]=z
    if action!='check':
        checkfile=EXP/'both_check.json'
        if checkfile.is_file():assert get(checkfile)==reports
        for mode,z in buffers.items():
            p=D/(key(mode)+'_scores.npy')
            if action=='store':persist(p,z)
            assert np.array_equal(z,np.load(p))
        if action=='verify':assert reports==get(EXP/'both_store.json')
    save(dest,reports)
    print(job,'DONE',len(reports),flush=True)

def register(file):
    guard()
    mode=file.stem.removeprefix('trial_both_')
    k=key(mode)
    assert file.stem==k
    info=get(EXP/'both_store.json')[mode]
    p=D/(k+'_scores.npy')
    ids=stage()['lam']
    z=np.load(p)
    assert digest(z)==info['scores'] and info['source']==sha(Path(__file__))
    assert info['tree']==verify_component('trial_'+mode)['sha']
    assert info['attention']==verify_component(attention(mode))['sha']
    pred=top(z,ids)
    y=meta('valid')['target']
    assert info['hits']==r10(pred,y) and info['vs_ref']==paired(pred,np.load(D/(REF+'_top10.npy')),y)
    assert np.array_equal(ids,np.load(D/(REF+'_ids.npy')))
    dst=ROOT/'cards'/(k+'.json')
    assert not dst.exists() and not (EXP/(k+'.json')).exists()
    prior=get(ROOT/'cards'/(REF+'.json'))
    prior.update(key=k,hits=info['hits'],code_sha=sha(file),implementation=info['source'],
        hypothesis='Rebuild both rerankers with '+mode+' training features at equal weights.',
        sources=sorted(set(prior['sources']+['https://doi.org/10.1016/S0893-6080(05)80023-1'])))
    os.link(D/(REF+'_ids.npy'),D/(k+'_ids.npy'))
    persist(D/(k+'_top10.npy'),pred)
    save(EXP/(k+'.json'),dict(info,sha=sha(p)))
    save(dst,prior)
    print(k,info['hits'])
if __name__=='__main__':run()
