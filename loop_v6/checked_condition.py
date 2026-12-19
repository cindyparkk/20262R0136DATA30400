"""Check a review-conditioned ranker with an independent feature assembly."""
from checked_views import *
from review_flow import to_device,ready
from checked_extra import separate
from wide_groups import training_only
import checked_feedback,extra_flow,bank_channels,feedback_flow,condition_flow,condition_net,review_attributes
KEY='trial_checked_condition_direct_once'
REF=checked_feedback.KEY
ARM='direct_once'

def observations(mode):
    guard()
    ref=get(EXP/'condition_flow.json')['rows']['profile']
    if mode=='register':
        _,x,rec=review_attributes.fields('direct')
        assert rec==ref
    else:
        tr=meta('train')['idx']
        va=meta('valid')['idx']
        assert not np.intersect1d(tr,va).size
        raw=review_attributes.encode(np.r_[tr,va])
        first=raw[:len(tr)].astype('f8').reshape(-1,12)
        m=first.mean(0)
        s=first.std(0).clip(.2)
        assert digest(np.stack([m,s]))==ref['normalization']
        x=np.clip((raw[len(tr):]-m)/s,-3.,3.).astype('f4')
    assert digest(x)==ref['valid'] and x.shape==(2000,5,12)
    return x

def test():
    guard()
    checked_feedback.test()
    report=get(EXP/'condition_flow.json')
    assert report['source']==condition_flow.origin()
    assert report['saved']==['direct'] and report['arms'][ARM]['hits']==1635
    assert sha(R/'condition_flow/direct.pt')==report['training']['direct']['model']
    assert report['kept']==15230 and report['n']==2000
    assert get(EXP/('verify_'+REF+'.json'))['equal']
    print(KEY,'PASS dependencies and weights',flush=True)

def test_features():
    assert np.array_equal(observations('register'),observations('verify'))
    print(KEY,'PASS agreement on held features',flush=True)

@torch.no_grad()
def reconstruction(mode,emit):
    guard()
    assert mode in ('register','verify')
    out=R/sys.argv[2]
    out.mkdir(exist_ok=False)
    report=get(EXP/'condition_flow.json')
    base=get(EXP/'extra_flow.json')
    assert report['source']==condition_flow.origin()
    side=observations(mode)
    attributes=checked_feedback.feedback(mode,emit)
    gc.collect()
    data,ids,order,f,g=frames(emit)
    a,tree=data['once']
    del data
    gc.collect()
    if mode=='register':
        edges,raw=generated(emit)
        features,rec=extra_flow.validation(a)
        assert rec==base['proof'][4]
        extra=features[1]
    else:
        edges,raw=independent(ids,order,emit)
        extra=separate(a,ids,order)
    assert digest(extra)==base['proof'][4]['extra'][1]
    extra=feedback_flow.fields(extra,attributes,'together') if mode=='register' else np.dstack([extra,attributes[:,:,:10],attributes[:,:,10:16],attributes[:,:,16:22]])
    assert extra.shape==(2000,200,33) and np.isfinite(extra).all()
    model=report['training']['direct']
    p=R/'condition_flow/direct.pt'
    assert model['width']==33 and 'direct' in report['saved'] and sha(p)==model['model']
    emit('ready',len(ids))
    ready(out)
    params=torch.load(p,map_location='cpu',weights_only=True)
    net=condition_net.model('direct').cuda()
    net.load_state_dict(params['state'],strict=True)
    net.eval()
    assert sum(v.numel() for v in net.parameters())==model['parameters']
    x,t,u=pack(a,f,g,params['mean'].cuda(),params['std'].cuda())
    other=to_device(extra,params['extra_mean'].cuda(),params['extra_std'].cuda())
    inputs=(x,t,u,torch.from_numpy(edges).cuda(),torch.from_numpy(raw).cuda(),other,torch.from_numpy(side).cuda())
    if mode=='register':
        d=condition_net.replay(net,inputs,order)
    else:
        scores=[]
        for j in range(0,len(ids),32):
            if j%256==0:guard()
            b,w,s,h,v,q,obs=[item[j:j+32] for item in inputs]
            scores.append(net(b.float(),w.float(),s,h.float(),v.float(),q.float(),obs.float()).cpu().numpy())
        z=np.concatenate(scores)
        d=norm(z[np.arange(len(ids))[:,None],order])
    score=.5*(norm(tree)+d)
    ref=report['arms'][ARM]
    assert digest(d)==ref['deep'] and digest(score)==ref['scores'] and digest(tree)==ref['tree']
    assert ref['hits']==1635 and ref['tree_hits']==1594 and ref['deep_hits']==1606
    emit('review replay',score.size)
    return score,ids,ref

def run(file):
    guard()
    training_only()
    test()
    mode=sys.argv[1]
    assert file.stem==KEY and file.resolve()==ROOT/(KEY+'.py') and sys.argv[2]==('verify_'+KEY if mode=='verify' else KEY)
    paths=[D/f'{KEY}_{k}.npy' for k in ('scores','ids','top10')]
    dest=EXP/(KEY+'.json')
    card=ROOT/'cards'/(KEY+'.json')
    assert not (EXP/('verify_'+KEY+'.json')).exists()
    assert get(EXP/('verify_'+REF+'.json'))['equal']
    def emit(*a):print(KEY,*a,flush=True)
    z,ids,stats=reconstruction(mode,emit)
    assert all(p.exists()==(mode=='verify') for p in [*paths,dest,card])
    assert np.array_equal(ids,np.load(D/(REF+'_ids.npy'))) and np.isfinite(z).all()
    y=meta('valid')['target']
    result=top(z,ids)
    change=paired(result,np.load(D/(REF+'_top10.npy')),y)
    assert change==stats['vs_best'] and r10(result,y)==stats['hits']
    item=get(ROOT/'cards'/(REF+'.json'))
    assert item['hits']==1634 and item['reviewed'] and item['training_data']=='train_only'
    item.update(key=KEY,hits=stats['hits'],code_sha=sha(file),implementation=sha(Path(__file__)),
                sources=sorted(set(item['sources']+condition_net.PAPERS)),
                hypothesis='Does conditioning each review representation on its own feedback improve ranking?')
    guard()
    if mode=='register':
        assert get(EXP/'status.json')['best']['key']==REF
        persist(paths[0],z)
        persist(paths[2],result)
        os.link(D/(REF+'_ids.npy'),paths[1])
    for p,a in zip(paths,(z,ids,result)):assert np.array_equal(np.load(p),a)
    summary=dict(n=len(y),hits=stats['hits'],tree_hits=stats['tree_hits'],control=sha(EXP/(REF+'.json')),
        scores=digest(z),dependencies=sha(EXP/'condition_flow.json'),parent='condition_flow',arm=ARM,paired=change,
        source=sha(Path(__file__)),flow=sha(ROOT/'condition_flow.py'),network=sha(ROOT/'condition_net.py'),frames=sha(ROOT/'checked_views.py'),sha=sha(paths[0]))
    if mode=='register':
        save(dest,summary)
        save(card,item)
    else:
        assert get(dest)==summary and get(card)==item
        stamp=EXP/('verify_'+KEY+'.json')
        proof=dict(pairs=z.size,equal=True,sha=summary['sha'],scores=digest(z))
        if stamp.exists():assert get(stamp)==proof
        else:save(stamp,proof)
    emit('DONE',mode,summary['hits'],change)

if __name__=='__main__':
    assert sys.argv[1:]==['test']
    training_only()
    test()
    test_features()
