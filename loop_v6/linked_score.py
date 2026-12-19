"""Evaluate a new first-stage cross-encoder while keeping both nested rerankers fixed."""
from safe import *
from joint_tail import load_inputs,trees,anchor,first,block,predict_tree,term_fields,digest,saved
from term_flow import code,Flow,pack,predict,norm,torch,top,paired

CONTROL='trial_checked_flow_linked_tail'

def setup():
    guard()
    p=EXP/(CONTROL+'.json')
    base=get(p)
    assert base['hits']==1603 and base['arm']=='linked_tail'
    assert get(EXP/('verify_'+CONTROL+'.json'))['scores']==base['scores']
    report=get(EXP/'term_flow.json')
    assert report['source']==code() and base['dependencies']==sha(EXP/'term_flow.json')
    _,comparison,_,tails=load_inputs()
    paths=trees(True)
    t,fit,rows,cand,ids,order,x,_,_=anchor(False)
    assert np.array_equal(ids,stage()['lam']) and np.array_equal(rows,meta('valid')['idx'])
    assert not np.intersect1d(t['target'],meta('valid')['target']).size
    inv=np.argsort(order,axis=1)
    assert np.array_equal(np.take_along_axis(ids,inv,1),cand)
    f,g=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x[:,:,:335])
    path=R/report['run']/'linked.pt'
    assert sha(path)==report['training']['linked']['model']
    net=Flow('linked').cuda()
    params=torch.load(path,map_location='cpu',weights_only=True)
    net.load_state_dict(params['state'],strict=True)
    mu,sd=params['mean'].cuda(),params['std'].cuda()
    def compute(raw):
        guard()
        assert raw.shape==ids.shape and raw.dtype==np.float32 and np.isfinite(raw).all()
        z=np.take_along_axis(raw,inv,axis=1)
        inp=x.copy()
        inp[:,:,212:227]=first(x,z)
        inp[:,:,324:335]=block(x[:,:,324],z)
        tree=predict_tree(paths['new'],inp,order)
        more=tree+predict_tree(tails['new'],inp,order)
        deep=norm(predict(net,pack(inp[:,:,:335].copy(),f,g,mu,sd),order))
        return {k:(.5*(norm(a)+deep),a) for k,a in [('base',tree),('tail',more)]},deep,digest(inp)
    ref,att,features=compute(saved('valid')[0])
    assert features==comparison['arms']['new_adapter']['features']
    assert digest(att)==report['training']['linked']['deep']
    proven={}
    for k,(s,a) in ref.items():
        r=report['arms']['linked_'+k]
        assert digest(a)==r['tree'] and digest(s)==r['scores']
        proven[k]=top(s,ids)
    assert np.array_equal(proven['tail'],np.load(D/(CONTROL+'_top10.npy')))
    assert digest(ref['tail'][0])==base['scores']
    gold=meta('valid')['target']
    def evaluate(raw):
        arms={}
        values,deep,h=compute(raw)
        for k,(s,a) in values.items():
            prediction=top(s,ids)
            arms[k]=dict(hits=r10(prediction,gold),tree_hits=r10(top(a,ids),gold),
                         deep_hits=r10(top(deep,ids),gold),tree=digest(a),scores=digest(s),deep=digest(deep),
                         vs_prior=paired(prediction,proven[k],gold),vs_best=paired(prediction,proven['tail'],gold))
        obj=dict(n=len(gold),pairs=ids.size,inputs=digest(raw),features=h,control=sha(p),source=sha(Path(__file__)),
                 arms=arms)
        return obj,{k:a[0] for k,a in values.items()},ids
    return evaluate
