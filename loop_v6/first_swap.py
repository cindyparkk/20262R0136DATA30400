"""Evaluate replacement of the older lexical CE, with fixed cohort and second CE."""
from safe import *
from window_shift import control,variant,block
from replay_ranker import verify_component,Unified,to_device,torch,predict,term_fields,lgb
from evaluate6 import norm
from evaluate import paired

REF='trial_shift_review_blend'
MODES={'cls':'factor_lexical_cls','kernel':'factor_lexical_kernel','near':'near_cls'}

def first(q,z):
    def standard(x):return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1.e-6)
    rank=np.sort(z,axis=1)
    rel=standard(z)
    gap=z-rank[:,-1:]
    prob=np.exp(gap)
    prob=prob/prob.sum(1,keepdims=True)
    new=[z,gap,rel,z-rank[:,-10:-9],z-rank[:,-30:-29],prob,
         (z-np.median(z,axis=1,keepdims=True))/(rank[:,-50:-49]-rank[:,49:50]).clip(.05)]
    for col in [0,34,36,58]:
        a=standard(q[:,:,col])
        new.extend([rel-a,rel+a])
    return np.stack(new,axis=-1).astype('float32')

def load_logits(mode,ids):
    name=MODES[mode]
    spec=get(EXP/(name+'.json'))
    if mode!='near':
        assert spec['src']==sha(ROOT/'factor.py')
        assert spec['negative_sha']==get(EXP/'crossfit_valid.json')['negative_sha']
        assert spec['hits']==get(EXP/'factor_audit.json')['hits'][name.removeprefix('factor_')]
    else:
        assert spec['source']==sha(ROOT/'near_ce.py')
        assert spec['negative_sha']==get(EXP/'near_audit.json')['profiles']['valid']['sha']
    assert spec['weights']==sha(R/name/'weights.pt') and spec['sha']==sha(D/(name+'.npy'))
    assert spec['candidates']==hashlib.sha256(ids.tobytes()).hexdigest()
    z=np.load(D/(name+'.npy')).astype('float32')
    assert z.shape==ids.shape and np.isfinite(z).all()
    return z,spec['sha']

def run():
    guard()
    test,key=sys.argv[1:]
    assert key=='first_'+test and test in ('lexical','near')
    modes=('cls','kernel') if test=='lexical' else ('near',)
    for mode in modes:
        assert not (EXP/('first_'+mode+'.json')).exists()
        assert not (D/('first_'+mode+'.npy')).exists()
    assert int(os.environ['WORLD_SIZE'])==torch.cuda.device_count()==1
    torch.set_num_threads(3);torch.cuda.set_device(0)
    replay=get(EXP/'replay_shift_review.json')
    assert replay['n']==2000 and all(s['nonzero']==0 for s in replay['errors'].values())
    assert replay['ce']==get(EXP/'verify_window_review.json')['sha']
    verify_component(REF)
    print(key,'ready',len(modes),flush=True)
    t,fit,rows,cand,ids,order,reverse,x,spec=control()
    ce2,sig=variant('review',spec,reverse)
    assert sig==replay['ce']
    assert np.array_equal(first(x,x[:,:,212].copy()),x[:,:,212:227])
    tree_path=R/'trial_dualce'/'model.txt'
    nn_path=R/'trial_dualce_deep'/'model.pt'
    assert [sha(tree_path),sha(nn_path)]==replay['weights']
    tree=lgb.Booster(model_file=str(tree_path))
    state=torch.load(nn_path,map_location='cpu',weights_only=True)
    net=Unified(670,True).cuda()
    net.load_state_dict(state['state'],strict=True)
    m,s=state['mean'].cuda(),state['std'].cuda()
    fields,flags=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x)
    static=torch.from_numpy(fields).cuda().half(),torch.from_numpy(flags).cuda()
    original=x.copy()
    def evaluate(z):
        guard()
        x[:,:,212:227]=first(x,z)
        x[:,:,324:]=block(ce2,z)
        assert np.array_equal(x[:,:,:212],original[:,:,:212])
        assert np.array_equal(x[:,:,227:324],original[:,:,227:324])
        assert np.array_equal(x[:,:,324:330],block(ce2,original[:,:,212])[:,:,:6])
        a=tree.predict(x.reshape(-1,335),num_threads=6).reshape(ids.shape)
        b=predict(net,(to_device(x,m,s),*static),order)
        scores=.5*(norm(np.take_along_axis(a,order,1))+norm(b))
        assert np.isfinite(scores).all()
        return scores
    before=evaluate(original[:,:,212].copy())
    assert np.array_equal(before,np.load(D/(REF+'_scores.npy')))
    print(key,'control equal',before.size,flush=True)
    scored=[]
    for mode in modes:
        z,digest=load_logits(mode,ids)
        scored.append((mode,digest,evaluate(np.take_along_axis(z,reverse,1))))
    y=meta('valid')['target']
    assert not np.intersect1d(y,t['target']).size
    before_top=np.load(D/(REF+'_top10.npy'))
    for mode,digest,scores in scored:
        name='first_'+mode
        top=np.take_along_axis(ids,np.argsort(-scores,axis=1,kind='stable')[:,:10],1)
        v=paired(top,before_top,y)
        dest=D/(name+'.npy')
        persist(dest,scores)
        stats=dict(n=len(y),hits=r10(top,y),reference=REF,vs_control=v,ce1=digest,ce2=sig,sha=sha(dest),
                   code=sha(Path(__file__)),base=sha(ROOT/'window_shift.py'),pairs=scores.size)
        save(EXP/(name+'.json'),stats)
        print(key,'DONE',mode,stats['hits'],v,flush=True)

def register(path):
    guard()
    key=path.stem
    mode=key.removeprefix('trial_first_')
    assert mode in MODES
    name='first_'+mode
    a=get(EXP/(name+'.json'))
    assert a['code']==sha(Path(__file__)) and a['base']==sha(ROOT/'window_shift.py')
    assert a['ce2']==get(EXP/'verify_window_review.json')['sha']
    ids=stage()['lam']
    assert load_logits(mode,ids)[1]==a['ce1']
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
                hypothesis='Can the new input replace the lexical CE while keeping the other components fixed?')
    if mode=='near':card['sources'].append('https://aclanthology.org/2022.emnlp-industry.56/')
    save(out,card)
    print(key,a['hits'])

if __name__=='__main__':run()
