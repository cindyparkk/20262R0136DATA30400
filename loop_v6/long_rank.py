"""Window intervention on the top four-layer model, holding the full second CE fixed."""
from safe import *
from long_check import sources
from evaluate import paired
from evaluate6 import norm
from replay_ranker import verify_component,Unified,to_device,torch,predict,term_fields,lgb
from window_shift import control,variant,block
from first_swap import first
from swap_extra import load as load_upper

REF='trial_swap_plain'

def logits(sel):
    if sel=='mirror':
        from mirror_infer import logits as pooled
        return pooled()
    assert sel in ('product','both')
    report=get(EXP/f'long_{sel}.json')
    assert report['preprocess']==sources() and report['source']==sha(ROOT/'long_infer.py')
    assert report['validation']==sha(EXP/'verify_upper.json')
    replay=get(EXP/'verify_upper.json')
    assert replay['source']==sha(ROOT/'verify_upper.py') and replay['equal']
    assert replay['weight']==report['weight'] and replay['score']==report['reference']
    path=D/f'long_{sel}.npy'
    assert sha(path)==report['score']
    z=np.load(path)
    assert z.shape==(2000,200) and np.isfinite(z).all()
    return z,report['score']

def run():
    guard()
    sel,key=sys.argv[1:]
    assert key=='rank_long_'+sel
    dest=EXP/(key+'.json')
    path=D/(key+'.npy')
    assert not path.exists() and not dest.exists()
    assert int(os.environ['WORLD_SIZE'])==torch.cuda.device_count()==1
    torch.set_num_threads(3);torch.cuda.set_device(0)
    z,sig=logits(sel)
    print(key,'ready',z.size,flush=True)
    replay=get(EXP/'replay_swap_plain.json')
    assert replay['sha']==sha(ROOT/'replay_swap.py') and replay['n']==2000
    prior=verify_component(REF)
    assert replay['errors'][REF]['nonzero']==0
    t,fit,rows,cand,ids,order,reverse,x,spec=control()
    ce2,signature=variant('review',spec,reverse)
    base,sig0=load_upper('plain',ids)
    assert sig0==prior['ce1']==replay['ce1']
    assert signature==prior['ce2']==replay['ce2']
    tree_path=R/'trial_dualce/model.txt'
    path_nn=R/'trial_dualce_deep/model.pt'
    assert [sha(tree_path),sha(path_nn)]==replay['weights']
    tree=lgb.Booster(model_file=str(tree_path))
    state=torch.load(path_nn,map_location='cpu',weights_only=True)
    model=Unified(670,True).cuda()
    model.load_state_dict(state['state'],strict=True)
    fields,flags=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x)
    side=torch.from_numpy(fields).cuda().half(),torch.from_numpy(flags).cuda()
    def score(a):
        guard()
        update=x.copy()
        v=np.take_along_axis(a,reverse,1)
        update[:,:,212:227]=first(x,v)
        update[:,:,324:]=block(ce2,v)
        raw=tree.predict(update.reshape(-1,335),num_threads=6).reshape(ids.shape)
        deep=predict(model,(to_device(update,state['mean'].cuda(),state['std'].cuda()),*side),order)
        out=.5*(norm(np.take_along_axis(raw,order,1))+norm(deep))
        assert np.isfinite(out).all()
        return out
    before=score(base)
    assert np.array_equal(before,np.load(D/(REF+'_scores.npy')))
    print(key,'control equal',before.size,flush=True)
    new=score(z)
    y=meta('valid')['target']
    assert not np.intersect1d(y,t['target']).size
    def top(x):return np.take_along_axis(ids,np.argsort(-x,axis=1,kind='stable')[:,:10],axis=1)
    assert r10(top(z),y)==get(EXP/f'long_{sel}.json')['hits']
    comparison=paired(top(new),top(before),y)
    persist(path,new)
    scorecard=dict(n=len(y),pairs=new.size,hits=r10(top(new),y),vs_control=comparison,sha=sha(path),
                   source=sha(Path(__file__)),ce=sig,reference=REF,weights=replay['weights'])
    save(dest,scorecard)
    print(key,'DONE',scorecard['hits'],comparison,flush=True)

def register(file):
    guard()
    key=file.stem
    sel=key.removeprefix('trial_long_')
    _,sig=logits(sel)
    verify_component(REF)
    ids=stage()['lam']
    path=D/f'rank_long_{sel}.npy'
    info=get(EXP/f'rank_long_{sel}.json')
    assert info['source']==sha(Path(__file__)) and info['ce']==sig and info['sha']==sha(path)
    assert np.array_equal(ids,np.load(D/(REF+'_ids.npy')))
    y=meta('valid')['target']
    pred=np.take_along_axis(ids,np.argsort(-np.load(path),axis=1,kind='stable')[:,:10],axis=1)
    assert info['hits']==r10(pred,y) and info['vs_control']==paired(pred,np.load(D/(REF+'_top10.npy')),y)
    c=get(ROOT/'cards'/(REF+'.json'))
    c.update(key=key,hits=info['hits'],code_sha=sha(file),implementation=info['source'],
             hypothesis='Do review-dependent spans improve upper-layer CE ranking at the same input length?')
    if sel=='mirror':
        c['hypothesis']='Does pooling original and reversed whole-review sequences improve the fixed ranker?'
        c['sources']+=['https://arxiv.org/abs/1811.01900','https://aclanthology.org/2021.blackboxnlp-1.39/']
    out=ROOT/'cards'/(key+'.json')
    assert not out.exists()
    persist(D/(key+'_top10.npy'),pred)
    os.link(path,D/(key+'_scores.npy'))
    os.link(D/(REF+'_ids.npy'),D/(key+'_ids.npy'))
    save(EXP/(key+'.json'),info)
    save(out,c)
    print(key,info['hits'])
if __name__=='__main__':run()
