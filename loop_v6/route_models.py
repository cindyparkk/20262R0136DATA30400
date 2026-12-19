"""Warm-start LambdaRank with a frozen global model, then fit small category experts."""
from safe import *
from aligned_audit import restrict
from route_plan import build,digest
from stack_folds import parts,features,base
from fit_list import inputs
from evaluate import paired
import lightgbm as lgb
import gc

KEY='route_models'
STEPS=24
REF='trial_refit_cross_reverse'
def source():
    return dict(code={k:sha(ROOT/(k+'.py')) for k in ('route_models','route_plan','routing','stack_folds',
                  'trial_taxjoint','aligned_audit','fit_list','stack_compare','first_swap','window_shift')},
                plan=sha(EXP/'route_plan.json'),parameters=sha(EXP/'consensus_fit.json'),
                baseline=sha(EXP/'aligned_audit.json'),steps=STEPS)

def basepath():
    p=R/'trial_realigned/model.txt'
    assert sha(p)==get(EXP/'aligned_audit.json')['sha']==get(EXP/'trial_realigned.json')['model']
    return p

def make_training():
    guard()
    tree=lgb.Booster(model_file=str(basepath()))
    ref=get(EXP/'aligned_audit.json')
    assert ref['equal'] and tree.num_feature()==364 and tree.current_iteration()==112
    x=np.empty((15230,200,364),'f4')
    y=np.empty((15230,200),'f4')
    prior=np.empty((15230,200),'f8')
    ctx=base.prepare()
    t=meta('train')
    ix=[]
    start=0
    for j in range(4):
        guard()
        tr,h,ids=parts(str(j))
        assert not np.intersect1d(t['target'][tr],t['target'][h]).size
        extra=features('realigned',ctx,t,tr,t['idx'][h],ids)
        valid=ids==t['target'][h,None]
        good=valid.any(1)
        note=dict(tag=str(j),fit=digest(tr),held=digest(h),candidates=digest(ids),extra=digest(extra),kept=int(good.sum()))
        assert note==ref['folds'][j]
        end=start+note['kept']
        x[start:end,:,:166]=inputs(j)[good]
        x[start:end,:,166:]=extra[good]
        y[start:end]=valid[good]
        ix.append(h[good])
        del extra
        prior[start:end]=tree.predict(x[start:end].reshape(-1,364),num_threads=4).reshape(-1,200)
        print(KEY,'OOF',j,end,flush=True)
        start=end
    ix=np.concatenate(ix)
    assert len(ix)==len(set(ix))==start==15230 and (y.sum(1)==1).all()
    assert np.isfinite(x).all() and np.isfinite(prior).all()
    return x,y,prior,ix

def params():
    settings=get(EXP/'consensus_fit.json')['parameters']
    assert settings['objective']=='lambdarank'
    return dict(settings,num_leaves=7,feature_fraction=1.,learning_rate=.05,num_threads=4,
                min_data_in_leaf=100,deterministic=True,force_col_wise=True,force_row_wise=False)

def train():
    guard()
    membership,c,d,record,_=build()
    assert record==get(EXP/'route_plan.json')
    x,y,prior,chosen=make_training()
    cfg=params()
    actual=membership[chosen]
    perm=np.random.default_rng(69441).permutation(len(actual))
    shuffled=actual[perm]
    assert np.array_equal(actual.sum(0),shuffled.sum(0))
    assert actual[:,0].all() and shuffled[:,0].all()
    active=np.flatnonzero(actual.any(0))
    models={};notes={}
    for label,mask in [('category',actual),('random',shuffled)]:
        for j in active:
            if label=='random' and not j:continue
            guard()
            pick=np.flatnonzero(mask[:,j])
            assert len(pick)>150
            name=label+'_'+str(j)
            data=x[pick] if j else x
            sub=lgb.Dataset(data.reshape(-1,364),group=[200]*len(pick),
                            label=y[pick].ravel(),init_score=prior[pick].ravel())
            model=lgb.train(cfg,sub,STEPS)
            assert model.num_feature()==364 and model.current_iteration()==STEPS
            raw=model.model_to_string()
            back=lgb.Booster(model_str=raw)
            sample=data[:4].reshape(-1,364)
            assert np.array_equal(back.predict(sample,num_threads=2),model.predict(sample,num_threads=2))
            models[name]=back
            notes[name]=dict(n=len(pick),members=digest(chosen[pick]),sha=hashlib.sha256(raw.encode()).hexdigest())
            print(KEY,'train',name,len(pick),flush=True)
            del model,data,sub
            gc.collect()
    stamp=dict(source=source(),fit=digest(chosen),init=digest(prior),params=cfg,models=notes)
    return models,stamp

def evaluate(models,stamp):
    from stack_compare import anchor,recover,predict_tree,first,block,norm
    from reverse_eval import read
    from matched_stack import top,verify
    guard()
    assert stamp['source']==source()
    _,coarse,deep,plan,report=build(True)
    assert plan==get(EXP/'route_plan.json')
    c=coarse[16000:];d=deep[16000:]
    assert len(c)==len(d)==2000
    t,fit,rows,cand,ids,order,x,_,_=anchor(False)
    assert np.array_equal(fit,np.arange(16000)) and np.array_equal(rows,meta('valid')['idx'])
    inv=np.argsort(order,1)
    assert np.array_equal(np.take_along_axis(ids,inv,1),cand)
    m=np.take_along_axis(read('reverse')[0],inv,1)
    x[:,:,212:227]=first(x,m)
    x[:,:,324:335]=block(x[:,:,324],m)
    base_tree=predict_tree(basepath(),x,order)
    attention=recover(base_tree,REF,ids)
    initial=.5*(norm(base_tree)+attention)
    check=verify(REF,initial,ids)
    assert digest(attention)==check['deep'] and check['hits']==1599
    def infer(model,pick):
        raw=model.predict(x[pick].reshape(-1,364),num_threads=4).reshape(-1,200)
        return np.take_along_axis(raw,order[pick],1)
    global_offset=infer(models['category_0'],np.arange(2000))
    trees=dict(original=base_tree,pool=base_tree+global_offset)
    for label in ('random','category'):
        for name,routes in (('coarse',c),('deep',d)):
            adjust=global_offset.copy()
            for g in np.unique(routes):
                guard()
                if g:
                    take=np.flatnonzero(routes==g)
                    adjust[take]=infer(models[label+'_'+str(g)],take)
            trees[label+'_'+name]=base_tree+adjust
    mixes={k:.5*(norm(v)+attention) for k,v in trees.items()}
    y=meta('valid')['target']
    ranks={k:top(v,ids) for k,v in mixes.items()}
    metrics={}
    for k,v in mixes.items():
        refs=['original','pool']
        if k.startswith('category_'):refs.append(k.replace('category_','random_'))
        stats=dict(tree_hits=r10(top(trees[k],ids),y),hits=r10(ranks[k],y),scores=digest(v),
                   comparisons={a:paired(ranks[k],ranks[a],y) for a in refs})
        metrics[k]=stats
        print(KEY,k,stats['hits'],stats['tree_hits'],flush=True)
    data=dict(n=len(y),pairs=initial.size,training=stamp,assignment=report,results=metrics,
              control=sha(EXP/(REF+'.json')),attention=digest(attention))
    return data,mixes,ids

def run():
    guard()
    restrict()
    m,s=train()
    gc.collect()
    return evaluate(m,s)

def main():
    guard()
    mode=sys.argv[1]
    dest=EXP/(KEY+'.json')
    assert mode in ('train','verify') and dest.exists()==(mode=='verify')
    data,z,ids=run()
    if mode=='train':save(dest,data)
    else:
        assert get(dest)==data
        save(EXP/('verify_'+KEY+'.json'),dict(parent=sha(dest),equal=True))
    print(KEY,'DONE',max(a['hits'] for a in data['results'].values()),flush=True)
if __name__=='__main__':main()
