"""Rebuild the shifted validation blend from base features and saved CE logits."""
from replay_ranker import (sort_ids,verify_component,compare,inputs,torch,Unified,
                           to_device,predict,term_fields,norm,lgb)
from safe import *
import trial_merged
from trial_relation import load
from window_audit import source

from replay_shift import rebuild
from first_swap import load_logits

def restore(x,v):
    # Independent extraction of 15 lexical-CE features on the original candidate order.
    def std(t):
        return (t-np.mean(t,axis=1,keepdims=True))/np.maximum(1.e-6,np.std(t,axis=1,keepdims=True))
    def at(k):return np.partition(v,k,axis=1)[:,k,None]
    z=std(v)
    g=v-v.max(1,keepdims=True)
    e=np.exp(g)
    values=[v,g,z,v-at(190),v-at(170),e/e.sum(1,keepdims=True),
            (v-(at(99)+at(100))*.5)/np.maximum(at(150)-at(49),.05)]
    for j in (0,34,36,58):
        r=std(x[:,:,j])
        values+=[z-r,z+r]
    return np.stack(values,axis=2)

def main():
    guard()
    mode,run=sys.argv[1:]
    assert mode=='near' and run=='replay_first_'+mode
    out=EXP/(run+'.json')
    assert not out.exists()
    assert int(os.environ['WORLD_SIZE'])==torch.cuda.device_count()==1
    torch.set_num_threads(3)
    torch.cuda.set_device(0)
    a='trial_shift_review_blend'
    b='trial_first_'+mode
    st=get(EXP/'status.json')
    expected=next(t for t in st['trials'] if t['key']==b)
    tree,blend=map(verify_component,[a,b])
    cfg=verify_component('trial_dualce')
    deep=verify_component('trial_dualce_deep')
    path=R/'trial_dualce'/'model.txt'
    weights=R/'trial_dualce_deep'/'model.pt'
    assert sha(path)==cfg['model_sha']==tree['tree']
    assert deep['sha']==sha(weights) and deep['script']==sha(ROOT/'fields_fit.py')
    assert deep['parents']==[sha(ROOT/k) for k in ('term_fields.py','term_deep.py','train_sets.py')]
    t=meta('train')
    fit=np.arange(len(t['idx']))
    rows=meta('valid')['idx']
    assert len(fit)==16000 and len(rows)==2000 and not np.intersect1d(t['idx'],rows).size
    p=stage()
    ids,cand=p['lam'],p['cand']
    for k in [a,b]:
        assert np.array_equal(ids,np.load(D/(k+'_ids.npy')))
    order=sort_ids(cand,ids)
    reverse=sort_ids(ids,cand)
    _,info=load('valid',ids)
    tag='window_review'
    window=get(EXP/(tag+'.json'))
    assert window['sha']==sha(D/(tag+'.npy'))==tree['ce']==blend['ce2']
    assert window['preprocess']==source() and window['checkpoint']==info['saved']
    assert window['source']==sha(ROOT/'window_infer.py') and window['mode']=='review'
    z=np.take_along_axis(np.load(D/(tag+'.npy')).astype('float32'),reverse,axis=1)
    print('replay lexical start',mode,z.size,flush=True)
    x=trial_merged.features(trial_merged.prepare(),t,fit,rows,cand)
    x=np.concatenate([inputs(-1),x],axis=2)
    assert np.array_equal(restore(x,x[:,:,212].copy()),x[:,:,212:227])
    new,sig=load_logits(mode,ids)
    assert sig==blend['ce1']
    x[:,:,212:227]=restore(x,np.take_along_axis(new,reverse,axis=1))
    x=rebuild(x,z)
    assert x.shape==(2000,200,335) and np.isfinite(x).all()
    guard()
    m=lgb.Booster(model_file=str(path))
    raw=m.predict(x.reshape(-1,335),num_threads=6).reshape(len(x),200)
    s=np.take_along_axis(raw,order,axis=1)
    f,flags=term_fields.block(term_fields.prepare(),t,fit,rows,cand,x)
    ck=torch.load(weights,map_location='cpu',weights_only=True)
    batch=(to_device(x,ck['mean'].cuda(),ck['std'].cuda()),torch.from_numpy(f).cuda().half(),
           torch.from_numpy(flags).cuda())
    net=Unified(670,True).cuda()
    net.load_state_dict(ck['state'],strict=True)
    score=(norm(s)+norm(predict(net,batch,order)))/2
    guard()
    errors={b:compare(score,b)}
    chosen=np.take_along_axis(ids,np.argsort(-score,kind='stable',axis=1)[:,:10],axis=1)
    assert sha(D/(b+'_top10.npy'))==expected['sha']
    count=int((chosen==np.load(D/(b+'_top10.npy'))).all(axis=1).sum())
    y=meta('valid')['target']
    assert not np.intersect1d(t['target'],y).size
    assert r10(chosen,y)==expected['hits']==blend['hits']
    print('replay lexical comparison',count,errors,flush=True)
    assert count==2000 and all(v['nonzero']==0 for v in errors.values())
    save(out,dict(n=count,trial=b,hits=expected['hits'],pairs=z.size,errors=errors,
                  sha=sha(Path(__file__)),weights=[cfg['model_sha'],deep['sha']],ce2=window['sha'],ce1=sig))
    print('replay lexical DONE',mode,count,expected['hits'],flush=True)

if __name__=='__main__':main()
