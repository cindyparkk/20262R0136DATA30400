"""Rebuild the shifted validation blend from base features and saved CE logits."""
from replay_ranker import (sort_ids,verify_component,compare,inputs,torch,Unified,
                           to_device,predict,term_fields,norm,lgb)
from safe import *
import trial_merged
from trial_relation import load
from window_audit import source

def rebuild(x,z):
    assert x.shape==(*z.shape,324)
    def scale(v):
        return (v-v.mean(axis=1,keepdims=True))/np.maximum(v.std(axis=1,keepdims=True),.001)
    h=scale(z)
    v=scale(x[:,:,212])
    peak=z.max(axis=1,keepdims=True)
    mass=np.exp(z-peak)
    def threshold(n):
        return z-np.partition(z,-n,axis=1)[:,[-n]]
    block=[z,h,z-peak,threshold(10),threshold(30),mass/mass.sum(axis=1,keepdims=True),
           h-v,h+v,np.minimum(v,h),np.maximum(v,h),np.abs(v-h)]
    return np.concatenate([x,np.stack(block,axis=2)],axis=2)

def main():
    guard()
    mode,run=sys.argv[1:]
    assert mode in ('review','both') and run=='replay_shift_'+mode
    out=EXP/(run+'.json')
    assert not out.exists()
    assert int(os.environ['WORLD_SIZE'])==torch.cuda.device_count()==1
    torch.set_num_threads(3)
    torch.cuda.set_device(0)
    key='trial_shift_'+mode
    a,b=key+'_tree',key+'_blend'
    st=get(EXP/'status.json')
    expected=next(t for t in st['trials'] if t['key']==b)
    tree,blend=map(verify_component,[a,b])
    cfg=verify_component('trial_dualce')
    deep=verify_component('trial_dualce_deep')
    path=R/'trial_dualce'/'model.txt'
    weights=R/'trial_dualce_deep'/'model.pt'
    assert sha(path)==cfg['model_sha']==tree['tree']==blend['tree']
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
    tag='window_review' if mode=='review' else 'window_valid'
    window=get(EXP/(tag+'.json'))
    assert window['sha']==sha(D/(tag+'.npy'))==tree['ce']==blend['ce']
    assert window['preprocess']==source() and window['checkpoint']==info['saved']
    assert window['source']==sha(ROOT/'window_infer.py') and window['mode']==mode
    z=np.take_along_axis(np.load(D/(tag+'.npy')).astype('float32'),reverse,axis=1)
    print('replay shift start',mode,z.size,flush=True)
    x=trial_merged.features(trial_merged.prepare(),t,fit,rows,cand)
    x=rebuild(np.concatenate([inputs(-1),x],axis=2),z)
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
    errors={a:compare(s,a),b:compare(score,b)}
    chosen=np.take_along_axis(ids,np.argsort(-score,kind='stable',axis=1)[:,:10],axis=1)
    assert sha(D/(b+'_top10.npy'))==expected['sha']
    count=int((chosen==np.load(D/(b+'_top10.npy'))).all(axis=1).sum())
    y=meta('valid')['target']
    assert not np.intersect1d(t['target'],y).size
    assert r10(chosen,y)==expected['hits']==blend['hits']
    print('replay shift comparison',count,errors,flush=True)
    assert count==2000 and all(v['nonzero']==0 for v in errors.values())
    save(out,dict(n=count,trial=b,hits=expected['hits'],pairs=z.size,errors=errors,
                  sha=sha(Path(__file__)),weights=[cfg['model_sha'],deep['sha']],ce=window['sha']))
    print('replay shift DONE',mode,count,expected['hits'],flush=True)

if __name__=='__main__':main()
