"""Score the same CE ablation against the linked and catalog graph rankers."""
from safe import *
from joint_tail import load_inputs,trees,anchor,first,block,predict_tree,term_fields,digest,saved
from kernel_flow import provenance,pack,replay,network,norm,torch,top,paired,panel,context,MODES

LINK='trial_checked_flow_linked_tail'
FULL='trial_checked_kernel_full_tail'
BASELINES={'single':LINK,'full':FULL}
def setup(which):
    guard()
    assert which in ('first','second')
    report=get(EXP/'kernel_flow.json')
    assert report['source']==provenance() and report['n']==2000 and report['kept']==15230
    linked=get(EXP/'term_flow.json')
    assert report['training']['single']==linked['training']['linked']
    _,comparison,_,tails=load_inputs()
    paths=trees(True)
    t,fit,rows,cand,ids,order,x,_,_=anchor(False)
    assert np.array_equal(ids,stage()['lam']) and np.array_equal(rows,meta('valid')['idx'])
    assert not np.intersect1d(t['target'],meta('valid')['target']).size
    inv=np.argsort(order,axis=1)
    assert np.array_equal(np.take_along_axis(ids,inv,1),cand) and np.array_equal(cand,stage()['cand'])
    f,g=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x[:,:,:335])
    graphs,proof=panel(context(),'valid')
    assert proof==report['proof'][-1]
    edges=torch.from_numpy(graphs[MODES.index('full')-1]).cuda()
    del graphs
    model={}
    for m,k in BASELINES.items():
        p=R/linked['run']/'linked.pt' if m=='single' else R/'kernel_flow'/'full.pt'
        assert sha(p)==report['training'][m]['model']
        net=network(m)
        params=torch.load(p,map_location='cpu',weights_only=True)
        net.load_state_dict(params['state'],strict=True)
        if m=='single':mu,sd=params['mean'].cuda(),params['std'].cuda()
        else:assert torch.equal(params['mean'],mu.cpu()) and torch.equal(params['std'],sd.cpu())
        model[m]=net
    q=saved('valid')[0]
    other=np.load(D/'window_review.npy').astype('f4')
    assert sha(D/'window_review.npy')==get(EXP/'window_review.json')['sha']
    assert np.array_equal(x[:,:,324],np.take_along_axis(other,inv,axis=1))
    def compute(raw):
        guard()
        assert raw.shape==ids.shape and raw.dtype==np.float32 and np.isfinite(raw).all()
        a,b=(raw,other) if which=='first' else (q,raw)
        z=np.take_along_axis(a,inv,axis=1)
        inp=x.copy()
        inp[:,:,212:227]=first(x,z)
        inp[:,:,324:335]=block(np.take_along_axis(b,inv,axis=1),z)
        tree=predict_tree(paths['new'],inp,order)
        more=tree+predict_tree(tails['new'],inp,order)
        packed=pack(inp[:,:,:335].copy(),f,g,mu,sd)
        results={}
        for m,net in model.items():
            deep=replay(net,packed if m=='single' else (*packed,edges),order)
            results[m]=({k:(.5*(norm(a)+deep),a) for k,a in [('base',tree),('tail',more)]},deep)
        return results,digest(inp)
    reference=q if which=='first' else other
    ref,features=compute(reference)
    assert features==comparison['arms']['new_adapter']['features']
    proven={}
    for m,k in BASELINES.items():
        data,att=ref[m]
        assert digest(att)==report['training'][m]['deep']
        for lev,(s,a) in data.items():
            r=report['arms'][m+'_'+lev]
            assert digest(a)==r['tree'] and digest(s)==r['scores']
            proven[m,lev]=top(s,ids)
        assert np.array_equal(proven[m,'tail'],np.load(D/(k+'_top10.npy')))
        summary=get(EXP/(k+'.json'))
        assert digest(data['tail'][0])==get(EXP/('verify_'+k+'.json'))['scores']==summary['scores']
        assert summary['hits']==(1603 if m=='single' else 1615)
    gold=meta('valid')['target']
    def evaluate(raw):
        states,h=compute(raw)
        obj=dict(n=len(gold),pairs=ids.size,inputs=digest(raw),features=h,control=sha(EXP/(LINK+'.json')),
                 catalog=sha(EXP/(FULL+'.json')),source=sha(Path(__file__)),which=which)
        for m,(values,deep) in states.items():
            arms={}
            for k,(s,a) in values.items():
                prediction=top(s,ids)
                arms[k]=dict(hits=r10(prediction,gold),tree_hits=r10(top(a,ids),gold),
                             deep_hits=r10(top(deep,ids),gold),tree=digest(a),scores=digest(s),deep=digest(deep),
                             vs_prior=paired(prediction,proven[m,k],gold),vs_best=paired(prediction,proven[m,'tail'],gold))
            obj['arms' if m=='single' else 'kernel']=arms
        return obj,{m:{k:v[0] for k,v in t[0].items()} for m,t in states.items()},ids
    return evaluate

if __name__=='__main__':
    assert sys.argv[1]=='check' and torch.cuda.device_count()==1
    torch.set_num_threads(2)
    engine=setup('first')
    rec,_,_=engine(saved('valid')[0])
    assert rec['kernel']['tail']['hits']==1615 and rec['arms']['tail']['hits']==1603
    print('dual_panel DONE',rec['pairs'],rec['kernel']['tail']['hits'],flush=True)
