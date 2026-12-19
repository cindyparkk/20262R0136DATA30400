"""Check the third CE, candidate permutation and review weights twice."""
from checked_views import *
from review_flow import to_device
import extra_flow,bank_channels
KEY='trial_checked_extra_true_repeat'
REF='trial_checked_views_gated_once'
ARM='true_repeat'

def separate(a,ids,order):
    _,_,panel,v,info=extra_flow.restore('valid')
    assert np.array_equal(panel,ids)
    z=np.empty_like(v)
    np.put_along_axis(z,order,v,axis=1)
    assert np.array_equal(np.take_along_axis(z,order,1),v)
    assert info['sha']==get(EXP/'extra_flow.json')['proof'][-1]['ce']
    def scale(x):
        return (x-x.mean(axis=1,keepdims=True))/np.maximum(x.std(axis=1,keepdims=True),.001)
    u,w=scale(z),scale(a[:,:,212])
    q=np.partition(-z,(0,9,29),axis=1)
    gap=z+q[:,:1]
    p=np.exp(gap)
    return np.stack((z,u,gap,z+q[:,9:10],z+q[:,29:30],p/p.sum(1,keepdims=True),
                     u-w,u+w,np.minimum(w,u),np.maximum(w,u),abs(u-w)),axis=2).astype('f4')

@torch.no_grad()
def reconstruction(mode,emit):
    guard()
    assert torch.cuda.device_count()==1 and mode in ('register','verify')
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    report=get(EXP/'extra_flow.json')
    assert report['source']==extra_flow.origin()
    data,ids,order,f,g=frames(emit)
    a,tree=data['repeat']
    del data
    gc.collect()
    if mode=='register':
        edges,raw=generated(emit)
        features,rec=extra_flow.validation(a)
        assert rec==report['proof'][-1]
        extra=features[1]
    else:
        edges,raw=independent(ids,order,emit)
        extra=separate(a,ids,order)
    assert digest(extra)==report['proof'][-1]['extra'][1]
    model=report['training']['true']
    p=R/'extra_flow/true.pt'
    assert model['width']==11 and 'true' in report['saved'] and sha(p)==model['model']
    params=torch.load(p,map_location='cpu',weights_only=True)
    net=bank_channels.Extra(11).cuda()
    net.load_state_dict(params['state'],strict=True)
    net.eval()
    assert sum(v.numel() for v in net.parameters())==model['parameters']
    x,t,u=pack(a,f,g,params['mean'].cuda(),params['std'].cuda())
    other=to_device(extra,params['extra_mean'].cuda(),params['extra_std'].cuda())
    inputs=(x,t,u,torch.from_numpy(edges).cuda(),torch.from_numpy(raw).cuda(),other)
    if mode=='register':
        d=bank_channels.replay(net,inputs,order)
    else:
        scores=[]
        for j in range(0,len(ids),32):
            if j%256==0:guard()
            b,w,s,h,v,q=[item[j:j+32] for item in inputs]
            scores.append(net(b.float(),w.float(),s,h.float(),v.float(),q.float()).cpu().numpy())
        z=np.concatenate(scores)
        d=norm(z[np.arange(len(ids))[:,None],order])
    score=.5*(norm(tree)+d)
    ref=report['arms'][ARM]
    assert digest(d)==ref['deep'] and digest(score)==ref['scores'] and digest(tree)==ref['tree']
    assert ref['hits']==1628 and ref['tree_hits']==1591 and ref['deep_hits']==1603
    emit('review replay',score.size)
    return score,ids,ref

def run(file):
    guard()
    mode=sys.argv[1]
    assert file.stem==KEY and file.resolve()==ROOT/(KEY+'.py') and sys.argv[2]==('verify_'+KEY if mode=='verify' else KEY)
    paths=[D/f'{KEY}_{k}.npy' for k in ('scores','ids','top10')]
    dest=EXP/(KEY+'.json')
    card=ROOT/'cards'/(KEY+'.json')
    assert all(p.exists()==(mode=='verify') for p in [*paths,dest,card])
    assert get(EXP/('verify_'+REF+'.json'))['equal']
    def emit(*a):print(KEY,*a,flush=True)
    z,ids,stats=reconstruction(mode,emit)
    assert np.array_equal(ids,np.load(D/(REF+'_ids.npy'))) and np.isfinite(z).all()
    y=meta('valid')['target']
    result=top(z,ids)
    change=paired(result,np.load(D/(REF+'_top10.npy')),y)
    assert change==stats['vs_best'] and r10(result,y)==stats['hits']
    item=get(ROOT/'cards'/(REF+'.json'))
    assert item['hits']==1621 and item['reviewed'] and item['training_data']=='train_only'
    item.update(key=KEY,hits=stats['hits'],code_sha=sha(file),implementation=sha(Path(__file__)),
                sources=sorted(set(item['sources']+review_flow.sources()['papers'])),
                hypothesis='Does a third cross-fitted classifier improve review-weighted ranking?')
    guard()
    if mode=='register':
        assert get(EXP/'status.json')['best']['key']==REF
        persist(paths[0],z)
        persist(paths[2],result)
        os.link(D/(REF+'_ids.npy'),paths[1])
    for p,a in zip(paths,(z,ids,result)):assert np.array_equal(np.load(p),a)
    summary=dict(n=len(y),hits=stats['hits'],tree_hits=stats['tree_hits'],control=sha(EXP/(REF+'.json')),
        scores=digest(z),dependencies=sha(EXP/'extra_flow.json'),parent='extra_flow',arm=ARM,paired=change,
        source=sha(Path(__file__)),flow=sha(ROOT/'extra_flow.py'),frames=sha(ROOT/'checked_views.py'),sha=sha(paths[0]))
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
