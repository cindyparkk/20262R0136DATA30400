"""Refresh the tree only. Keep a bit-identical attention branch and the validation inputs fixed."""
from safe import *
from category_rank import references
from replay_ranker import verify_component,Unified,to_device,torch,predict,term_fields,lgb
from evaluate import paired
from evaluate6 import norm
from window_shift import control,variant,block
from first_swap import first
from long_rank import logits
from nested import digest
import trial_taxjoint as root
import tree_seven,importlib

REF='trial_category_rank_taxjoint'
EARLY='trial_long_both'
def source(mod):
    ref=verify_component(REF)
    assert ref['sha']==sha(D/(REF+'_scores.npy'))
    assert get(EXP/'verify_category_rank_taxjoint.json')['equal']
    assert ref['tree']==sha(R/'trial_taxjoint/model.txt')
    assert ref['features']==sha(ROOT/'trial_taxjoint.py')
    assert ref['pair']==references('taxjoint')['pair']
    assert ref['source']==sha(ROOT/'category_rank.py')
    assert len(mod.SOURCES)>0 and mod.HYPOTHESIS
    return dict(base=ref['sha'],source=sha(Path(__file__)),module=sha(Path(mod.__file__)),
        oof=mod.dependencies(),original=ref['tree'],implementation=sha(ROOT/'tree_seven.py'),
        common={n:sha(ROOT/(n+'.py')) for n in ['category_rank','trial_taxjoint','window_shift','first_swap','long_rank']})

def predict_tree(path,x,order):
    guard()
    model=lgb.Booster(model_file=str(path))
    assert x.shape==(*order.shape,model.num_feature()) and np.isfinite(x).all()
    raw=model.predict(x.reshape(-1,x.shape[-1]),num_threads=6).reshape(order.shape)
    assert raw.dtype==np.float64 and np.isfinite(raw).all()
    return np.take_along_axis(raw,order,1)

def recover(tree,key,ids):
    obj=verify_component(key)
    assert obj['sha']==sha(D/(key+'_scores.npy'))
    assert np.array_equal(ids,np.load(D/(key+'_ids.npy')))
    z=np.load(D/(key+'_scores.npy'))
    assert z.dtype==np.float64
    # The two independent frozen blends used float64 tree logits and float32 attention logits.
    # No labels or prediction ranks enter this identity.
    branch=(2*z-norm(tree)).astype('float32')
    assert np.array_equal(.5*(norm(tree)+branch),z)
    return branch

def anchor(device=False):
    guard()
    cfg=references('taxjoint')
    t,fit,rows,cand,ids,order,reverse,x,spec=control()
    ce2,sig2=variant('review',spec,reverse)
    upper,sig1=logits('both')
    assert [sig1,sig2]==cfg['pair']
    z=np.take_along_axis(upper,reverse,1)
    fresh=x.copy()
    fresh[:,:,212:227]=first(x,z)
    fresh[:,:,324:]=block(ce2,z)
    old=predict_tree(R/'trial_dualce/model.txt',fresh,order)
    deep=recover(old,EARLY,ids)
    extra=root.extra(root.prepare(),t,fit,rows,cand)
    v=np.concatenate([fresh,extra],axis=2)
    ref=predict_tree(R/'trial_taxjoint/model.txt',v,order)
    assert np.array_equal(deep,recover(ref,REF,ids))
    if device:
        assert torch.cuda.device_count()==1
        torch.set_num_threads(3);torch.cuda.set_device(0)
        fields,flags=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x)
        state=torch.load(R/'trial_dualce_deep/model.pt',map_location='cpu',weights_only=True)
        model=Unified(670,True).cuda()
        model.load_state_dict(state['state'],strict=True)
        side=torch.from_numpy(fields).cuda().half(),torch.from_numpy(flags).cuda()
        current=predict(model,(to_device(fresh,state['mean'].cuda(),state['std'].cuda()),*side),order)
        assert np.array_equal(deep,norm(current))
    assert v.shape==(2000,200,364)
    return t,fit,rows,cand,ids,order,v,deep,ref

def evaluate(mod,device):
    guard()
    key=mod.KEY
    cfg=source(mod)
    t,fit,rows,cand,ids,order,x,deep,ref=anchor(device)
    print(key,'control',deep.size,flush=True)
    new=mod.valid(t,fit,rows,cand,x)
    assert np.array_equal(new[:,:,:364],x)
    model=R/key/'model.txt'
    tree=predict_tree(model,new,order)
    z=.5*(norm(tree)+deep)
    def top(scores):return np.take_along_axis(ids,np.argsort(-scores,axis=1,kind='stable')[:,:10],axis=1)
    y=meta('valid')['target']
    base=np.load(D/(REF+'_top10.npy'))
    a=top(z);b=top(tree);c=top(ref)
    assert np.array_equal(top(.5*(norm(ref)+deep)),base)
    expected=verify_component(REF)
    assert r10(base,y)==expected['hits'] and r10(c,y)==expected['tree_hits']
    report=dict(n=len(y),pairs=z.size,width=new.shape[-1],model=sha(model),attention=digest(deep),
         old_tree=r10(c,y),tree_hits=r10(b,y),vs_tree=paired(b,c,y),hits=r10(a,y),vs_control=paired(a,base,y),
         validation=digest(x),**cfg)
    return z,a,report

def register(mod,check=False):
    guard()
    key=mod.KEY
    file=Path(mod.__file__)
    assert key==file.stem
    path=D/(key+'_scores.npy')
    ids=D/(key+'_ids.npy')
    top=D/(key+'_top10.npy')
    card=ROOT/'cards'/(key+'.json')
    dest=EXP/(key+'.json')
    assert not any(p.exists() for p in (path,ids,top,card,dest)) or check
    z,a,report=evaluate(mod,check)
    if check:
        assert np.array_equal(z,np.load(path)) and np.array_equal(a,np.load(top))
        assert np.array_equal(stage()['lam'],np.load(ids))
        assert report|{'sha':sha(path)}==get(dest)
        assert get(card)['code_sha']==sha(file)
        stamp=EXP/('verify_'+key+'.json')
        result=dict(equal=True,sha=sha(path),model=report['model'],pairs=z.size,attention=report['attention'])
        if stamp.exists():assert get(stamp)==result
        else:save(stamp,result)
        print(key,'DONE verified GPU',z.size,flush=True)
        return
    persist(path,z);persist(top,a)
    os.link(D/(REF+'_ids.npy'),ids)
    assert np.array_equal(np.load(path),z) and np.array_equal(np.load(top),a)
    save(dest,report|dict(sha=sha(path)))
    prior=get(ROOT/'cards'/(REF+'.json'))
    prior.update(key=key,hits=report['hits'],code_sha=sha(file),implementation=report['source'],
            hypothesis=mod.HYPOTHESIS,sources=sorted(set(prior['sources']+mod.SOURCES)))
    save(card,prior)
    print(key,'DONE',report['hits'],report['tree_hits'],report['vs_control'],flush=True)

def main(mod):
    guard()
    key=mod.KEY
    assert key==Path(mod.__file__).stem
    if sys.argv[1:]==['train']:
        source(mod)
        assert not (EXP/(key+'.json')).exists() and not (ROOT/'cards'/(key+'.json')).exists()
        (R/key).mkdir(exist_ok=False)
        tree_seven.train(mod)
    elif sys.argv[1:]==['register']:register(mod)
    else:raise ValueError('train or register')

if __name__=='__main__':
    if sys.argv[1:]==['test']:
        *_,v,deep,ref=anchor()
        print('independent attention reconstruction exact',v.shape,deep.size,digest(deep))
    else:
        name,run=sys.argv[1:]
        assert name.isidentifier() and run=='verify_trial_'+name
        register(importlib.import_module('trial_'+name),True)
