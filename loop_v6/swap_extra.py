"""Controlled plug-in test: fix everything except CE #1, including the second CE crop."""
from safe import *
from first_swap import first,load_logits
from replay_first import restore,rebuild
from window_shift import control,variant
from replay_ranker import verify_component,Unified,to_device,torch,predict,term_fields,lgb
from evaluate6 import norm
from evaluate import paired

REF='trial_first_near'
GROUPS={'upper':('plain','tax'),'warm':('adapt',),'crops':('front','both'),'gate':('bag',),'kernel':('kernel',)}

def load(mode,ids,weights=False):
    if mode in ('plain','tax'):
        import ce_tax
        k='trial_ce_'+mode
        info=verify_component(k)
        assert info['script']==sha(ROOT/'ce_tax.py') and info['negatives']==ce_tax.mining(mode)[1]
        assert info['source']==sha(V1/'runs/ce/epoch2.pt')
        if weights:
            import compact_ce
            data=compact_ce.plain().tobytes() if mode=='plain' else compact_ce.restore_bytes()
            assert hashlib.sha256(data).hexdigest()==info['checkpoint']
        path=D/(k+'_raw.npy')
        z=np.load(path)
        pred,stats=ce_tax.ranker(z)
        assert all(np.array_equal(v,np.load(D/f'{k}_{u}.npy')) for u,v in pred.items())
        assert all(info[u]==v for u,v in stats.items())
        assert np.array_equal(ids,pred['ids'])
        hits=info['alone']
    elif mode in ('front','both'):
        info=get(EXP/'plain_both.json')
        path=D/'plain_both.npy'
        assert info['sha']==sha(path) and info['source']==sha(ROOT/'plain_window.py')
        assert info['checkpoint']==sha(R/'factor_lexical_cls/weights.pt')
        assert info['candidates']==hashlib.sha256(ids.tobytes()).hexdigest()
        j=int(mode=='both')
        z=np.load(path)[j]
        hits=info['hits'][j+1]
    elif mode in ('adapt','kernel'):
        k='adapt_cls' if mode=='adapt' else 'near_kernel'
        info=get(EXP/(k+'.json'))
        assert info['source']==sha(ROOT/('adapt_ce.py' if mode=='adapt' else 'near_ce.py'))
        assert info['weights']==sha(R/k/'weights.pt')
        assert info['negative_sha']==get(EXP/'near_cls.json')['negative_sha']
        assert info['candidates']==hashlib.sha256(ids.tobytes()).hexdigest()
        path=D/(k+'.npy')
        assert info['sha']==sha(path)
        if mode=='adapt':assert info['warm']==sha(R/'adapt_valid/weights.pt')
        z=np.load(path)
        hits=info['hits']
    elif mode=='bag':
        info=get(EXP/'bag_valid.json')
        assert info['code']==sha(ROOT/'bag_eval.py') and info['training']==sha(EXP/'bagfit_valid.json')
        assert info['candidates']==hashlib.sha256(ids.tobytes()).hexdigest()
        assert info['reference']==get(EXP/'near_cls.json')['sha']
        path=D/'bag_valid.npy'
        assert info['sha']==sha(path)
        z=np.load(path)[0]
        hits=info['hits'][0]
    else:raise ValueError('condition')
    z=z.astype(np.float32)
    assert z.shape==ids.shape and np.isfinite(z).all()
    top=np.take_along_axis(ids,np.argsort(-z,axis=1,kind='stable')[:,:10],1)
    assert r10(top,meta('valid')['target'])==hits
    return z,hashlib.sha256(z.tobytes()).hexdigest()

def run():
    guard()
    group,key=sys.argv[1:]
    assert key=='swap_'+group and group in GROUPS
    assert int(os.environ['WORLD_SIZE'])==torch.cuda.device_count()==1
    torch.set_num_threads(3);torch.cuda.set_device(0)
    replay=get(EXP/'replay_first_near.json')
    assert replay['sha']==sha(ROOT/'replay_first.py') and replay['errors'][REF]['nonzero']==0
    verify_component(REF)
    print(key,'ready',len(GROUPS[group]),flush=True)
    t,fit,rows,cand,ids,order,reverse,x,spec=control()
    ce2,sig=variant('review',spec,reverse)
    assert sig==replay['ce2']
    before=x[:,:,:324].copy()
    tree_path=R/'trial_dualce'/'model.txt'
    nn_path=R/'trial_dualce_deep'/'model.pt'
    assert [sha(tree_path),sha(nn_path)]==replay['weights']
    tree=lgb.Booster(model_file=str(tree_path))
    state=torch.load(nn_path,map_location='cpu',weights_only=True)
    net=Unified(670,True).cuda()
    net.load_state_dict(state['state'],strict=True)
    fields,flags=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x)
    fixed=torch.from_numpy(fields).cuda().half(),torch.from_numpy(flags).cuda()
    def evaluate(z):
        guard()
        z=np.take_along_axis(z,reverse,1)
        q=before.copy()
        q[:,:,212:227]=restore(before,z)
        assert np.array_equal(first(before,z),q[:,:,212:227])
        fresh=rebuild(q,ce2)
        assert fresh.shape==x.shape and np.array_equal(fresh[:,:,227:324],x[:,:,227:324])
        a=tree.predict(fresh.reshape(-1,335),num_threads=6).reshape(ids.shape)
        b=predict(net,(to_device(fresh,state['mean'].cuda(),state['std'].cuda()),*fixed),order)
        scores=.5*(norm(np.take_along_axis(a,order,1))+norm(b))
        assert np.isfinite(scores).all()
        return scores
    old,digest=load_logits('near',ids)
    assert digest==replay['ce1']
    baseline=evaluate(old)
    assert np.array_equal(baseline,np.load(D/(REF+'_scores.npy')))
    print(key,'control equal',baseline.size,flush=True)
    y=meta('valid')['target']
    assert not np.intersect1d(y,t['target']).size
    before_top=np.load(D/(REF+'_top10.npy'))
    for mode in GROUPS[group]:
        z,digest=load(mode,ids,weights=True)
        scores=evaluate(z)
        name='swap_'+mode
        top=np.take_along_axis(ids,np.argsort(-scores,axis=1,kind='stable')[:,:10],1)
        v=paired(top,before_top,y)
        dest=D/(name+'.npy')
        persist(dest,scores)
        stats=dict(n=len(y),hits=r10(top,y),reference=REF,vs_control=v,ce1=digest,ce2=sig,sha=sha(dest),
                   code=sha(Path(__file__)),base=sha(ROOT/'replay_first.py'),pairs=scores.size)
        save(EXP/(name+'.json'),stats)
        print(key,'DONE',mode,stats['hits'],v,flush=True)

def register(path):
    guard()
    key=path.stem
    name=key.removeprefix('trial_')
    mode=name.removeprefix('swap_')
    a=get(EXP/(name+'.json'))
    assert a['code']==sha(Path(__file__)) and a['base']==sha(ROOT/'replay_first.py')
    assert a['ce2']==get(EXP/'verify_window_review.json')['sha']
    ids=stage()['lam']
    assert load(mode,ids)[1]==a['ce1']
    p=D/(name+'.npy')
    assert sha(p)==a['sha']
    score=np.load(p)
    top=np.take_along_axis(ids,np.argsort(-score,axis=1,kind='stable')[:,:10],1)
    truth=meta('valid')['target']
    assert r10(top,truth)==a['hits']
    assert paired(top,np.load(D/(REF+'_top10.npy')),truth)==a['vs_control']
    verify_component(REF)
    card=get(ROOT/'cards'/(REF+'.json'))
    out=ROOT/'cards'/(key+'.json')
    assert not out.exists()
    os.link(D/(REF+'_ids.npy'),D/(key+'_ids.npy'))
    os.link(p,D/(key+'_scores.npy'))
    persist(D/(key+'_top10.npy'),top)
    save(EXP/(key+'.json'),a)
    card.update(key=key,hits=a['hits'],implementation=a['code'],code_sha=sha(path),
                hypothesis='Can the alternative first CE improve fixed reranking? '+mode)
    extra={'plain':'https://aclanthology.org/2025.acl-long.1521/','tax':'https://aclanthology.org/2025.acl-long.1521/',
           'adapt':'https://arxiv.org/abs/2004.10964','bag':'https://arxiv.org/abs/2008.09093'}
    if mode in extra:card['sources'].append(extra[mode])
    save(out,card)
    print(key,a['hits'])
if __name__=='__main__':
    if sys.argv[1:]==['test']:
        guard()
        ids=stage()['lam']
        for mode in GROUPS['upper']:load(mode,ids,weights=True)
        print('two earlier CEs, archived checkpoints and panel alignment PASS')
    else:run()
