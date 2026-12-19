"""Recompute the validated tree + attention ensemble from OOF feature sources.
Only the current development split is allowed. No finetuning or model selection here.
"""
from safe import *
from fit_list import inputs
import term_fields
from fields_fit import Unified
from term_deep import predict
from group_rank import to_device, torch
from evaluate6 import norm
import lightgbm as lgb
import importlib

def sort_ids(a,b):
    check(a);check(b)
    order=np.take_along_axis(np.argsort(a,axis=1),np.argsort(np.argsort(b,axis=1),axis=1),axis=1)
    assert np.array_equal(np.take_along_axis(a,order,1),b)
    return order

def verify_component(key):
    p=ROOT/'cards'/(key+'.json')
    c=get(p)
    assert c['reviewed'] and c['key']==key and c['n']==2000
    assert c['code_sha']==sha(ROOT/(key+'.py')) and c['training_data']=='train_only'
    assert c['split']=='valid'
    return get(EXP/(key+'.json'))

def compare(z,key):
    actual=np.load(D/(key+'_scores.npy'))
    error=np.abs(z-actual)
    assert error.shape==(2000,200) and np.isfinite(error).all()
    return dict(max_abs=float(error.max()),nonzero=int((error>0).sum()))

def main():
    guard()
    name,run=sys.argv[1:]
    assert name in ['integrated','merged','extended','dualce']
    sensitivity=(run=='peer_merged' and name=='merged')
    assert run=='replay_'+name or sensitivity
    dest=EXP/(run+'.json')
    assert not dest.exists()
    assert int(os.environ['WORLD_SIZE'])==1 and torch.cuda.device_count()==1
    torch.set_num_threads(3);torch.cuda.set_device(0)
    key='trial_'+name
    a,b,blend=key+'_tree',key+'_deep',key+'_blend'
    cfg=verify_component(key)
    assert cfg['implementation']==sha(ROOT/'tree_seven.py')
    tree=verify_component(a)
    deep=verify_component(b)
    combined=verify_component(blend)
    assert cfg['tree_hits']==tree['hits']
    assert deep['script']==sha(ROOT/'fields_fit.py') and deep['data']==sha(ROOT/'fields_data.py')
    assert deep['parents']==[sha(ROOT/k) for k in ('term_fields.py','term_deep.py','train_sets.py')]
    assert sha(R/key/'model.txt')==cfg['model_sha']
    assert sha(R/b/'model.pt')==deep['sha']
    state=get(EXP/'status.json')
    expected=next(t for t in state['trials'] if t['key']==blend)
    group=importlib.import_module(key)
    u=meta('train')
    fit=np.arange(len(u['idx']))
    assert len(fit)==len(np.unique(u['target']))==16000
    rows=meta('valid')['idx']
    assert len(rows)==2000 and not np.intersect1d(rows,u['idx']).size
    panel=stage();cand=panel['cand'];ids=panel['lam']
    for k in [a,b,blend]:assert np.array_equal(ids,np.load(D/(k+'_ids.npy')))
    order=sort_ids(cand,ids)
    print('ranker replay start',name,len(rows),len(fit),flush=True)
    f=group.features(group.prepare(),u,fit,rows,cand)
    x=np.concatenate((inputs(-1),f),axis=2)
    assert x.shape[:2]==(2000,200) and np.isfinite(x).all()
    guard()
    model=lgb.Booster(model_file=str(R/key/'model.txt'))
    pred=model.predict(x.reshape(-1,x.shape[2]),num_threads=6).reshape(len(x),200)
    p=np.take_along_axis(pred,order,1)
    fields,flags=term_fields.block(term_fields.prepare(),u,fit,rows,cand,x)
    m=torch.load(R/b/'model.pt',map_location='cpu',weights_only=True)
    data=to_device(x,m['mean'].cuda(),m['std'].cuda()),torch.from_numpy(fields).cuda().half(),torch.from_numpy(flags).cuda()
    net=Unified(data[0].shape[-1],True).cuda()
    net.load_state_dict(m['state'],strict=True)
    q=predict(net,data,order)
    score=.5*(norm(p)+norm(q))
    def top(z):return np.take_along_axis(ids,np.argsort(-z,axis=1,kind='stable')[:,:10],axis=1)
    selected=top(score)
    check(selected)
    errors={k:compare(z,k) for k,z in [(a,p),(b,q),(blend,score)]}
    original=np.load(D/(blend+'_top10.npy'))
    assert sha(D/(blend+'_top10.npy'))==expected['sha']
    valid=meta('valid')['target']
    assert not np.intersect1d(u['target'],valid).size
    points=[r10(top(z),valid) for z in [p,q,score]]
    report=dict(trial=blend,components=points,n=len(rows),pairs=cand.size,features=x.shape[2],errors=errors,
                same_order=int(np.all(selected==original,axis=1).sum()),
                same_set=int(np.all(np.sort(selected,axis=1)==np.sort(original,axis=1),axis=1).sum()),
                source=sha(Path(__file__)),weights=[cfg['model_sha'],deep['sha']])
    print('ranker recomputed',points,errors,report['same_order'],report['same_set'],flush=True)
    assert points==[tree['hits'],deep['hits'],combined['hits']]
    assert combined['hits']==expected['hits'] and report['same_order']==2000
    if sensitivity:
        import peer_audit
        def score_top():
            # term_fields.block derives probabilities only from base columns.
            pred=model.predict(x.reshape(-1,x.shape[2]),num_threads=6).reshape(len(x),200)
            tree_score=np.take_along_axis(pred,order,1)
            updated=to_device(x,m['mean'].cuda(),m['std'].cuda()),data[1],data[2]
            deep_score=predict(net,updated,order)
            return top(.5*(norm(tree_score)+norm(deep_score)))
        report['sensitivity']=peer_audit.audit(x,cand,score_top,original,valid,guard)
        report['sensitivity']['sha']=sha(Path(peer_audit.__file__))
    save(dest,report)
    print('ranker replay complete',name,points[-1],flush=True)
if __name__=='__main__':main()
