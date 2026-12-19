"""Evaluate held-out review feedback as an additional signal in Extra."""
from safe import *
from bank_flow import (torch,cpu,stats,pack,to_device,ready,top,paired,fit,norm,repeat,digest,channel)
from review_feedback import panel,observations,parts,threadpool_limits,training_only,year_kernel
import review_feedback,review_flow,extra_flow,io,gc
KEY='feedback_flow'
CONTROL='trial_checked_extra_true_repeat'
MODES=('base','shuffled','year','basic','adjusted','joint','together')

def origin():
    guard()
    assert get(EXP/'extra_flow.json')['source']==extra_flow.origin()
    return dict(code=sha(Path(__file__)),parent=sha(EXP/'extra_flow.json'),source=review_feedback.sources(),
                control=sha(EXP/(CONTROL+'.json')),probes=[sha(EXP/f'review_feedback_{s}.json') for s in '0123'])

def fields(ce,z,mode):
    assert z.shape==(*ce.shape[:2],34) and ce.shape[2]==11
    if mode=='base':return ce
    section={'shuffled':slice(22,34),'year':slice(0,10),'basic':slice(10,16),
             'adjusted':slice(16,22),'joint':slice(10,22),'together':slice(0,22)}
    return np.concatenate((ce,z[:,:,section[mode]]),axis=2)

def prepare(emit):
    t=meta('train')
    rows=meta('valid')['idx']
    tr=t['idx']
    assert not np.intersect1d(rows,tr).size
    ctx=year_kernel.context(False)
    q=observations(ctx[0][1],np.r_[tr,rows])
    assert np.isfinite(ctx[0][1]).all(1).sum()==18000
    prior=get(EXP/'extra_flow.json')['proof']
    evidence=np.empty((15230,200,34),'f4')
    ce=np.empty((15230,200,11),'f4')
    labels=[];proof=[]
    pos=0
    for j,tag in enumerate('0123'):
        guard()
        fit,h,ids=parts(tag)
        ref=get(EXP/f'review_feedback_{tag}.json')
        assert ref['source']==review_feedback.sources() and ref['candidates']==digest(ids)
        assert not np.intersect1d(t['target'][fit],t['target'][h]).size
        with threadpool_limits(4,user_api='blas'):
            z,check=panel(ctx,q,t,fit,tr[h],ids)
        assert digest(z)==ref['extra'] and check==ref['proof']
        v,sig=channel.ce(tag,ids,extra_flow.saved(tag)[0])
        assert sig==prior[j]['ce'] and digest(v[1])==prior[j]['extra'][1]
        valid=ids==t['target'][h,None]
        keep=valid.any(1)
        labels.append(valid[keep].argmax(1))
        n=int(keep.sum())
        evidence[pos:pos+n]=z[keep]
        ce[pos:pos+n]=v[1,keep]
        proof.append(dict(n=n,ce=prior[j]['extra'][1],extra=ref['extra'],candidates=digest(ids)))
        pos+=n
        del z,v
        emit('feedback',tag,pos)
    assert pos==15230
    guard()
    ids=stage()['cand']
    with threadpool_limits(4,user_api='blas'):
        held,check=panel(ctx,q,t,np.arange(16000),rows,ids)
    assert len(check)==4 and all(u['overlap']==0 for u in check)
    assert sum(u['n'] for u in check)==48000
    proof.append(dict(n=len(ids),candidates=digest(ids),extra=digest(held),partitions=check))
    emit('feedback','valid',len(ids))
    return evidence,ce,np.concatenate(labels),held,proof

def test():
    guard()
    torch.set_num_threads(2)
    origin()
    rng=np.random.default_rng(103)
    x=rng.normal(size=(3,200,11)).astype('f4')
    z=rng.normal(size=(3,200,34)).astype('f4')
    for m,w in zip(MODES,(11,23,21,17,17,23,33)):
        a=fields(x,z,m)
        assert a.shape==(3,200,w) and np.array_equal(a[:,:,:11],x)
        p=rng.permutation(200)
        assert np.array_equal(a[:,p],fields(x[:,p],z[:,p],m))
    assert np.array_equal(fields(x,z,'shuffled')[:,:,11:],z[:,:,22:])
    assert np.array_equal(fields(x,z,'basic'),fields(x,z,'joint')[:,:,:17])
    assert np.array_equal(fields(x,z,'adjusted')[:,:,11:],fields(x,z,'joint')[:,:,17:])
    assert np.array_equal(fields(x,z,'together')[:,:,21:],fields(x,z,'joint')[:,:,11:])
    assert sum(v.numel() for v in channel.Extra(33).parameters())==167584+256*33
    print(KEY,'PASS shapes, feature alignment, permutation and placebo',flush=True)

def run():
    guard()
    source=origin()
    base=get(EXP/'extra_flow.json')
    assert get(EXP/('verify_'+CONTROL+'.json'))['equal']
    dest=EXP/(KEY+'.json')
    out=R/KEY
    assert not dest.exists()
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    def emit(*a):print(KEY,round(time.monotonic()-start,1),*a,flush=True)
    evidence,ce,labels,held,proof=prepare(emit)
    gc.collect()
    train,y,valid,ids,order,tree=cpu(emit)
    assert np.array_equal(y,labels)
    x2,t2=repeat(valid[0],ids,order)
    trees={'once':tree['tail'],'repeat':t2}
    scores={}
    extra={}
    for k,x,i in [('once',valid[0],4),('repeat',x2,5)]:
        assert digest(trees[k])==base['arms']['true_'+k]['tree']
        v,sig=channel.ce('valid',stage()['cand'],x[:,:,212])
        assert sig==base['proof'][i]['ce'] and digest(v[1])==base['proof'][i]['extra'][1]
        extra[k]=v[1].copy()
    graph,raw,vg,vr,reference=review_flow.prepare(y,emit)
    assert reference==get(EXP/'review_flow.json')['proof']
    emit('ready',len(y),len(ids))
    ready(out)
    mu,sd=stats(train[0])
    data=(*pack(*train,mu,sd),torch.from_numpy(graph).cuda(),torch.from_numpy(raw).cuda())
    x,t,f=pack(*valid,mu,sd)
    features={'once':x,'repeat':to_device(x2,mu,sd)}
    common=(t,f,torch.from_numpy(vg).cuda(),torch.from_numpy(vr).cuda())
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    del x2,train,valid,graph,raw,vg,vr
    training={};deep={};snapshots={}
    for mode in MODES:
        guard()
        a=fields(ce,evidence,mode)
        width=a.shape[2]
        mean,std=stats(a)
        inputs=(*data,to_device(a,mean,std))
        net,hist=fit(mode,width,inputs,target,emit)
        del inputs,a
        if mode=='base':
            old=base['training']['true']
            assert hist==old['history']
            path=R/'extra_flow/true.pt'
            assert sha(path)==old['model']
            buf=path.read_bytes()
        else:
            memory=io.BytesIO()
            torch.save(dict(state=net.state_dict(),mean=mu,std=sd,extra_mean=mean,extra_std=std),memory)
            buf=memory.getvalue()
            snapshots[mode]=buf
        params=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
        assert all(torch.equal(a.cpu(),params[k]) for k,a in zip(('mean','std','extra_mean','extra_std'),(mu,sd,mean,std)))
        clone=channel.Extra(width).cuda()
        clone.load_state_dict(params['state'],strict=True)
        assert all(torch.equal(v.cpu(),params['state'][k]) for k,v in net.state_dict().items())
        for level,x in features.items():
            key=mode+'_'+level
            batch=x,*common,to_device(fields(extra[level],held,mode),mean,std)
            d=channel.replay(net,batch,order)
            assert np.array_equal(d,channel.replay(clone,batch,order))
            deep[key]=d
            scores[key]=.5*(norm(trees[level])+d)
            if mode=='base':
                ref=base['arms']['true_'+level]
                assert digest(d)==ref['deep'] and digest(scores[key])==ref['scores']
        training[mode]=dict(model=hashlib.sha256(buf).hexdigest(),history=hist,width=width,
                            parameters=sum(v.numel() for v in net.parameters()))
        del net,clone,batch
    guard()
    assert source==origin()
    gold=meta('valid')['target']
    ranks={k:top(z,ids) for k,z in scores.items()}
    best=ranks['base_repeat']
    assert np.array_equal(best,np.load(D/(CONTROL+'_top10.npy'))) and r10(best,gold)==1628
    report={}
    for k,v in scores.items():
        level=k.split('_')[1]
        r=ranks[k];t=trees[level]
        report[k]=dict(hits=r10(r,gold),tree_hits=r10(top(t,ids),gold),deep_hits=r10(top(deep[k],ids),gold),
            scores=digest(v),tree=digest(t),deep=digest(deep[k]),vs_control=paired(r,ranks['base_'+level],gold),
            vs_year=paired(r,ranks['year_'+level],gold),vs_best=paired(r,best,gold),
            vs_shuffled=paired(r,ranks['shuffled_'+level],gold))
        emit(k,report[k]['hits'],report[k]['deep_hits'])
    kept=[]
    winner=max((k for k in report if not k.startswith('shuffled_')),key=lambda k:report[k]['hits'])
    if report[winner]['hits']>1628:
        guard()
        mode=winner.split('_')[0]
        p=out/(mode+'.pt')
        with p.open('xb') as f:f.write(snapshots[mode])
        assert sha(p)==training[mode]['model']
        kept.append(mode)
    save(dest,dict(proof=proof,saved=kept,source=source,n=len(ids),kept=len(y),training=training,arms=report))
    emit('DONE',len(report))

if __name__=='__main__':
    guard()
    training_only()
    if sys.argv[1:]==['test']:test()
    else:
        assert sys.argv[1:]==[KEY]
        run()
