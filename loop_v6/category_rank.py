"""Test category-conditioned OOF trees with both CEs and the attention reranker frozen."""
from safe import *
import importlib
from evaluate import paired
from evaluate6 import norm
from replay_ranker import verify_component,Unified,to_device,torch,predict,term_fields,lgb
from window_shift import control,variant,block
from first_swap import first
from long_rank import logits

REF='trial_long_both'
MODES=('specific','taxjoint','variants')
def references(sel):
    assert sel in MODES
    key='trial_'+sel
    data=verify_component(key)
    assert data['tree_hits']==verify_component(key+'_tree')['hits']
    assert data['model_sha']==sha(R/key/'model.txt')
    assert data['implementation']==sha(ROOT/'tree_seven.py')
    assert data['code_sha']==sha(ROOT/(key+'.py'))
    prior=verify_component(REF)
    verified=get(EXP/'replay_long_both.json')
    assert verified['errors'][REF]['nonzero']==0 and verified['n']==2000
    assert prior['weights']==verified['weights']==[sha(R/'trial_dualce/model.txt'),sha(R/'trial_dualce_deep/model.pt')]
    assert prior['sha']==sha(D/(REF+'_scores.npy'))
    assert verified['ce1']==sha(D/'long_both.npy') and verified['ce2']==sha(D/'window_review.npy')
    return dict(reference=REF,weights=verified['weights'],tree=data['model_sha'],features=data['code_sha'],
                source=sha(Path(__file__)),prior=prior['sha'],pair=[verified['ce1'],verified['ce2']])

def run():
    guard()
    sel,run=sys.argv[1:]
    key='category_rank_'+sel
    replay=run=='verify_'+key
    assert replay or run==key
    dest=EXP/(run+'.json')
    path=D/(key+'.npy')
    assert not dest.exists() and path.exists()==replay
    assert int(os.environ['WORLD_SIZE'])==torch.cuda.device_count()==1
    torch.set_num_threads(3);torch.cuda.set_device(0)
    cfg=references(sel)
    t,fit,rows,cand,ids,order,reverse,x,spec=control()
    ce2,sig2=variant('review',spec,reverse)
    upper,sig1=logits('both')
    assert [sig1,sig2]==cfg['pair']
    update=x.copy()
    v=np.take_along_axis(upper,reverse,1)
    update[:,:,212:227]=first(x,v)
    update[:,:,324:]=block(ce2,v)
    fields,flags=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x)
    state=torch.load(R/'trial_dualce_deep/model.pt',map_location='cpu',weights_only=True)
    model=Unified(670,True).cuda()
    model.load_state_dict(state['state'],strict=True)
    side=torch.from_numpy(fields).cuda().half(),torch.from_numpy(flags).cuda()
    deep=predict(model,(to_device(update,state['mean'].cuda(),state['std'].cuda()),*side),order)
    def tree_scores(tree,matrix):
        guard()
        n=tree.num_feature()
        assert matrix.shape==(*ids.shape,n) and np.isfinite(matrix).all()
        raw=tree.predict(matrix.reshape(-1,n),num_threads=6).reshape(ids.shape)
        return np.take_along_axis(raw,order,1)
    old=lgb.Booster(model_file=str(R/'trial_dualce/model.txt'))
    before=.5*(norm(tree_scores(old,update))+norm(deep))
    assert np.array_equal(before,np.load(D/(REF+'_scores.npy')))
    print(run,'control equal',before.size,flush=True)
    module=importlib.import_module('trial_'+sel)
    new=lgb.Booster(model_file=str(R/module.KEY/'model.txt'))
    added=module.extra(module.prepare(),t,fit,rows,cand)
    def extra_score(z):return tree_scores(new,np.concatenate([z,added],axis=2))
    assert np.array_equal(extra_score(x),np.load(D/(module.KEY+'_tree_scores.npy')))
    tree=extra_score(update)
    score=.5*(norm(tree)+norm(deep))
    assert np.isfinite(score).all()
    def top(z):return np.take_along_axis(ids,np.argsort(-z,axis=1,kind='stable')[:,:10],axis=1)
    y=meta('valid')['target']
    assert r10(top(before),y)==get(EXP/(REF+'.json'))['hits']
    delta=paired(top(score),top(before),y)
    if replay:assert np.array_equal(score,np.load(path))
    else:persist(path,score)
    info=dict(n=len(y),pairs=score.size,hits=r10(top(score),y),tree_hits=r10(top(tree),y),width=new.num_feature(),
              vs_control=delta,sha=sha(path),**cfg)
    if replay:
        assert info==get(EXP/(key+'.json'))
        info['equal']=True
    save(dest,info)
    print(run,'DONE',info['hits'],info['tree_hits'],delta,flush=True)

def register(file):
    guard()
    key=file.stem
    sel=key.removeprefix('trial_category_rank_')
    cfg=references(sel)
    run='category_rank_'+sel
    path=D/(run+'.npy')
    data=get(EXP/(run+'.json'))
    assert all(data[k]==v for k,v in cfg.items()) and data['sha']==sha(path)
    assert key=='trial_'+run
    ids=stage()['lam']
    assert np.array_equal(ids,np.load(D/(REF+'_ids.npy')))
    pred=np.take_along_axis(ids,np.argsort(-np.load(path),axis=1,kind='stable')[:,:10],axis=1)
    y=meta('valid')['target']
    assert data['hits']==r10(pred,y) and data['vs_control']==paired(pred,np.load(D/(REF+'_top10.npy')),y)
    card=get(ROOT/'cards'/(REF+'.json'))
    base=get(ROOT/'cards'/('trial_'+sel+'.json'))
    card.update(key=key,hits=data['hits'],code_sha=sha(file),implementation=data['source'],
                hypothesis=base['hypothesis']+' Keep the two windowed CEs and the original attention ranker fixed.',
                sources=sorted(set(card['sources']+base['sources'])))
    dest=ROOT/'cards'/(key+'.json')
    assert not dest.exists()
    persist(D/(key+'_top10.npy'),pred)
    os.link(path,D/(key+'_scores.npy'))
    os.link(D/(REF+'_ids.npy'),D/(key+'_ids.npy'))
    save(EXP/(key+'.json'),data)
    save(dest,card)
    print(key,data['hits'])

if __name__=='__main__':run()
