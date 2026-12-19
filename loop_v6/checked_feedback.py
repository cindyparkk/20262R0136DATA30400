"""Reconstruct the feedback ranker from catalog, year, review and fixed CE evidence."""
from checked_views import *
from review_flow import to_device,ready
from checked_extra import separate
from concurrent.futures import ThreadPoolExecutor
from wide_groups import training_only
import extra_flow,bank_channels,feedback_flow,review_feedback,year_kernel
KEY='trial_checked_feedback_together_once'
REF='trial_checked_extra_true_repeat'
ARM='together_once'

def context_valid(mode,emit):
    guard()
    x,year,part=year_kernel.old.prepare()
    t=meta('train')
    d=year_kernel.catalog(x)
    fit=t['target']
    assert len(fit)==len(np.unique(fit))==16000
    k=np.empty((50000,16000),'f4')
    locations=np.unique(np.r_[fit,stage()['cand'].ravel()]) if mode=='verify' else np.arange(50000)
    if mode=='verify':k.fill(np.nan)
    docs=d[fit]
    def chunk(idx):
        guard()
        k[idx]=year_kernel.kernel(d[idx],docs)
        return len(idx)
    processed=0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,n in enumerate(pool.map(chunk,[locations[j:j+1000] for j in range(0,len(locations),1000)])):
            processed+=n
            if i%10==0:emit('catalog',processed,len(locations))
    assert processed==len(locations) and np.allclose(k[fit,np.arange(len(fit))],1.,atol=.0002)
    return (x,year,part),k

def feedback(mode,emit):
    t=meta('train')
    rows=meta('valid')['idx']
    tr=t['idx']
    ids=stage()['cand']
    assert len(tr)==16000 and len(rows)==2000 and not np.intersect1d(tr,rows).size
    ctx=context_valid(mode,emit)
    (_,year,part),_=ctx
    q=review_feedback.observations(year,np.r_[tr,rows])
    for fold in range(4):
        use=np.flatnonzero(part[t['target']]!=fold)
        cand=np.unique(ids[part[ids]==fold])
        assert not np.intersect1d(t['target'][use],cand).size
        assert not np.intersect1d(tr[use],rows).size
        if mode=='verify':
            combined=np.r_[tr[use],rows]
            z,w=review_feedback.nuisance(year[combined],q[combined],np.arange(len(use)))
            pure,ref=review_feedback.nuisance(year[tr[use]],q[tr[use]],np.arange(len(use)))
            assert np.allclose(w,ref,atol=1e-10) and np.allclose(z[:len(use)],pure,atol=1e-10)
            reverse=review_feedback.moments(z[:,::-1])
            assert np.allclose(reverse,review_feedback.moments(z),rtol=2.e-5,atol=1.e-6)
    with threadpool_limits(4,user_api='blas'):
        z,checks=review_feedback.panel(ctx,q,t,np.arange(16000),rows,ids)
    rec=get(EXP/'feedback_flow.json')['proof'][4]
    assert len(checks)==4 and sum(v['n'] for v in checks)==48000
    assert checks==rec['partitions'] and digest(ids)==rec['candidates'] and digest(z)==rec['extra']
    assert np.isfinite(z).all()
    emit('held',len(rows),len(checks))
    return z

def test():
    guard()
    report=get(EXP/'feedback_flow.json')
    assert report['source']==feedback_flow.origin()
    assert report['saved']==['together'] and report['arms'][ARM]['hits']==1634
    assert sha(R/'feedback_flow/together.pt')==report['training']['together']['model']
    assert report['kept']==15230 and report['n']==2000
    assert get(EXP/('verify_'+REF+'.json'))['equal']
    print(KEY,'PASS dependencies and weights',flush=True)

@torch.no_grad()
def reconstruction(mode,emit):
    guard()
    assert mode in ('register','verify')
    out=R/sys.argv[2]
    out.mkdir(exist_ok=False)
    report=get(EXP/'feedback_flow.json')
    base=get(EXP/'extra_flow.json')
    assert report['source']==feedback_flow.origin()
    attributes=feedback(mode,emit)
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
    model=report['training']['together']
    p=R/'feedback_flow/together.pt'
    assert model['width']==33 and 'together' in report['saved'] and sha(p)==model['model']
    emit('ready',len(ids))
    ready(out)
    params=torch.load(p,map_location='cpu',weights_only=True)
    net=bank_channels.Extra(33).cuda()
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
    assert ref['hits']==1634 and ref['tree_hits']==1594 and ref['deep_hits']==1601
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
    assert item['hits']==1628 and item['reviewed'] and item['training_data']=='train_only'
    item.update(key=KEY,hits=stats['hits'],code_sha=sha(file),implementation=sha(Path(__file__)),
                sources=sorted(set(item['sources']+review_feedback.sources()['papers'])),
                hypothesis='Do cross-fitted estimates of review year and feedback jointly improve ranking?')
    guard()
    if mode=='register':
        assert get(EXP/'status.json')['best']['key']==REF
        persist(paths[0],z)
        persist(paths[2],result)
        os.link(D/(REF+'_ids.npy'),paths[1])
    for p,a in zip(paths,(z,ids,result)):assert np.array_equal(np.load(p),a)
    summary=dict(n=len(y),hits=stats['hits'],tree_hits=stats['tree_hits'],control=sha(EXP/(REF+'.json')),
        scores=digest(z),dependencies=sha(EXP/'feedback_flow.json'),parent='feedback_flow',arm=ARM,paired=change,
        source=sha(Path(__file__)),flow=sha(ROOT/'feedback_flow.py'),frames=sha(ROOT/'checked_views.py'),sha=sha(paths[0]))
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
    test()
