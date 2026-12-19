"""Check a pooled lexical input with two independent ways to allocate term evidence."""
from checked_views import *
from review_flow import to_device,ready
from checked_extra import separate
from wide_groups import training_only
from checked_condition import observations
import checked_feedback,extra_flow,feedback_flow,checked_condition,incidence_flow,incidence
KEY='trial_checked_incidence_pooled_once'
REF=checked_condition.KEY
ARM='pooled_once'

def test():
    guard()
    checked_condition.test()
    report=get(EXP/'incidence_flow.json')
    assert report['source']==incidence_flow.origin()
    assert report['saved']==['pooled'] and report['arms'][ARM]['hits']==1637
    assert sha(R/'incidence_flow/pooled.pt')==report['training']['pooled']['model']
    assert report['kept']==15230 and report['n']==2000 and len(report['checks'])==5
    assert get(EXP/('verify_'+REF+'.json'))['equal']
    print(KEY,'PASS dependencies and weights',flush=True)

def counted(f):
    # This comparator uses only counts, never the originating review positions.
    n=np.rint(f[:,:,13]*5).astype(np.int32)
    assert n.min()==0 and n.max()<=5 and np.array_equal(n>0,f[:,:,15]>0)
    return (n[:,:,None]>np.arange(5)).astype('u1')

def links(mode,f,g,report):
    guard()
    ids=stage()['cand']
    rows=meta('valid')['idx']
    r=report['checks'][-1]
    assert r['tag']=='valid' and r['candidates']==digest(ids) and r['rows']==digest(rows)
    assert r['flags']==digest(g) and r['terms']==digest(f)
    if mode=='register':
        a=incidence.membership(incidence.tf.prepare(),incidence.sparse('single'),meta('train'),np.arange(16000),rows,ids,f,g)
        assert r['mask']==digest(a) and np.array_equal(counted(f).sum(-1),a.sum(-1))
    else:
        a=counted(f)
    assert np.bincount(a.sum(-1,dtype=np.int32).ravel(),minlength=6).tolist()==r['counts']
    return a

def test_features():
    inc=incidence
    torch.manual_seed(304)
    n=2
    t=torch.randn(n,96,31)
    c=torch.randint(0,6,(n,96))
    t[:,:,13]=c.float()/5.
    t[:,:,15]=c.gt(0).float()
    z=torch.from_numpy(counted(t.numpy()))
    shuffle=torch.gather(z,2,torch.rand(z.shape).argsort(2))
    assert not torch.equal(z,shuffle)
    model=inc.model('pooled').eval()
    data=(torch.randn(n,200,670),t,torch.randint(0,16,(n,96,200),dtype=torch.uint8),
          torch.randn(n,200,200).softmax(-1),torch.randn(n,200,5,3),torch.randn(n,200,66),torch.randn(n,5,12))
    with torch.no_grad():
        model.local.weight.normal_(0.,.02)
        model.add.weight.normal_(0.,.02)
        assert torch.equal(model(*data,z),model(*data,shuffle))
        assert not torch.equal(model(*data,z),model(*data,torch.zeros_like(z)))
    print(KEY,'PASS invariance to placement, sensitivity to pooled evidence',flush=True)

@torch.no_grad()
def reconstruction(mode,emit):
    guard()
    assert mode in ('register','verify')
    out=R/sys.argv[2]
    out.mkdir(exist_ok=False)
    report=get(EXP/'incidence_flow.json')
    base=get(EXP/'extra_flow.json')
    assert report['source']==incidence_flow.origin()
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
    model=report['training']['pooled']
    p=R/'incidence_flow/pooled.pt'
    assert model['width']==33 and 'pooled' in report['saved'] and sha(p)==model['model']
    mask=links(mode,f,g,report)
    emit('ready',len(ids))
    ready(out)
    params=torch.load(p,map_location='cpu',weights_only=True)
    net=incidence.model('pooled').cuda()
    net.load_state_dict(params['state'],strict=True)
    net.eval()
    assert sum(v.numel() for v in net.parameters())==model['parameters']
    x,t,u=pack(a,f,g,params['mean'].cuda(),params['std'].cuda())
    other=to_device(extra,params['extra_mean'].cuda(),params['extra_std'].cuda())
    inputs=(x,t,u,torch.from_numpy(edges).cuda(),torch.from_numpy(raw).cuda(),other,torch.from_numpy(side).cuda(),torch.from_numpy(mask).cuda())
    if mode=='register':
        d=incidence.replay(net,inputs,order)
    else:
        scores=[]
        for j in range(0,len(ids),32):
            if j%256==0:guard()
            b,w,s,h,v,q,obs,l=[item[j:j+32] for item in inputs]
            scores.append(net(b.float(),w.float(),s,h.float(),v.float(),q.float(),obs.float(),l).cpu().numpy())
        z=np.concatenate(scores)
        d=norm(z[np.arange(len(ids))[:,None],order])
    score=.5*(norm(tree)+d)
    ref=report['arms'][ARM]
    assert digest(d)==ref['deep'] and digest(score)==ref['scores'] and digest(tree)==ref['tree']
    assert ref['hits']==1637 and ref['tree_hits']==1594 and ref['deep_hits']==1606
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
    assert item['hits']==1635 and item['reviewed'] and item['training_data']=='train_only'
    item.update(key=KEY,hits=stats['hits'],code_sha=sha(file),implementation=sha(Path(__file__)),
                sources=sorted(set(item['sources']+incidence.PAPERS)),
                hypothesis='Does sharing the same pooled lexical evidence across the five reviews improve the feedback-conditioned ranker?')
    guard()
    if mode=='register':
        assert get(EXP/'status.json')['best']['key']==REF
        persist(paths[0],z)
        persist(paths[2],result)
        os.link(D/(REF+'_ids.npy'),paths[1])
    for p,a in zip(paths,(z,ids,result)):assert np.array_equal(np.load(p),a)
    summary=dict(n=len(y),hits=stats['hits'],tree_hits=stats['tree_hits'],control=sha(EXP/(REF+'.json')),
        scores=digest(z),dependencies=sha(EXP/'incidence_flow.json'),parent='incidence_flow',arm=ARM,paired=change,
        source=sha(Path(__file__)),flow=sha(ROOT/'incidence_flow.py'),network=sha(ROOT/'incidence.py'),frames=sha(ROOT/'checked_views.py'),sha=sha(paths[0]))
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
