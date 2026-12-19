"""Evaluate two tied models, their fixed mean and their joint training."""
from safe import *
from bank_flow import (torch,cpu,stats,pack,to_device,ready,top,paired,norm,repeat,digest,channel)
from wide_groups import training_only
from condition_net import ordered
from joint_axes import MODES,model,fit,replay,test,PAPERS,PLAN
from checked_incidence import counted
import incidence_flow,joint_axes,axial_flow
import incidence,condition_flow
import feedback_flow,review_flow,extra_flow,io,gc
KEY='joined_flow'
CONTROL='trial_checked_incidence_pooled_once'

def origin():
    guard()
    assert get(EXP/'condition_flow.json')['source']==condition_flow.origin()
    assert get(EXP/'incidence_flow.json')['source']==incidence_flow.origin()
    assert get(EXP/'axial_flow.json')['source']==axial_flow.origin()
    deps=('joint_axes','axial_rank','axial_flow','checked_incidence','incidence_flow','condition_net','bank_flow','bank_channels','review_graph','review_attributes','review_match','feedback_flow')
    return dict(code=sha(Path(__file__)),parent=sha(EXP/'incidence_flow.json'),axis=sha(EXP/'axial_flow.json'),channels=incidence.source(),control=sha(EXP/(CONTROL+'.json')),
                modules={k:sha(ROOT/(k+'.py')) for k in deps},papers=PAPERS)

def run():
    guard()
    source=origin()
    base=get(EXP/'extra_flow.json')
    prev=get(EXP/'incidence_flow.json')
    assert get(EXP/('verify_'+CONTROL+'.json'))['equal']
    dest=EXP/(KEY+'.json')
    out=R/KEY
    assert not dest.exists()
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    def emit(*a):print(KEY,round(time.monotonic()-start,1),*a,flush=True)
    evidence,ce,labels,held,proof=feedback_flow.prepare(emit)
    assert proof==prev['proof']
    obs,obs_val,rows=ordered(labels)
    assert rows==prev['rows']
    aux=feedback_flow.fields(ce,evidence,'together')
    del evidence,ce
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
        extra[k]=feedback_flow.fields(v[1],held,'together')
    graph,raw,vg,vr,reference=review_flow.prepare(y,emit)
    assert reference==get(EXP/'review_flow.json')['proof']
    tm,vm=counted(train[1]),counted(valid[1])
    assert np.array_equal(tm.sum(2)>0,train[1][:,:,15]>0)
    assert np.array_equal(vm.sum(2)>0,valid[1][:,:,15]>0)
    emit('ready',len(y),len(ids))
    ready(out)
    emit('scored',len(y),len(ids))
    mu,sd=stats(train[0])
    data=(*pack(*train,mu,sd),torch.from_numpy(graph).cuda(),torch.from_numpy(raw).cuda())
    x,t,f=pack(*valid,mu,sd)
    features={'once':x,'repeat':to_device(x2,mu,sd)}
    common=(t,f,torch.from_numpy(vg).cuda(),torch.from_numpy(vr).cuda())
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    del x2,train,valid,graph,raw,vg,vr
    training={};deep={};snapshots={}
    extra_train=tuple(torch.from_numpy(v).cuda() for v in (obs,tm))
    extra_valid=tuple(torch.from_numpy(v).cuda() for v in (obs_val,vm))
    axis=get(EXP/'axial_flow.json')
    assert rows==axis['rows'] and proof==axis['proof']
    width=33
    for mode in MODES:
        guard()
        a=aux
        assert a.shape[-1]==width
        mean,std=stats(a)
        inputs=(*data,to_device(a,mean,std),*extra_train)
        del a
        if mode in ('base','axis'):
            original=(prev if mode=='base' else axis)
            old=original['training']['pooled']
            hist=old['history']
            path=R/('incidence_flow' if mode=='base' else 'axial_flow')/'pooled.pt'
            assert sha(path)==old['model']
            buf=path.read_bytes()
            net=model(mode).cuda()
            net.load_state_dict(torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)['state'],strict=True)
        else:
            net,hist=fit(mode,inputs,target,emit)
            memory=io.BytesIO()
            torch.save(dict(state=net.state_dict(),mean=mu,std=sd,extra_mean=mean,extra_std=std),memory)
            buf=memory.getvalue()
            snapshots[mode]=buf
        del inputs
        params=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
        assert all(torch.equal(a.cpu(),params[k]) for k,a in zip(('mean','std','extra_mean','extra_std'),(mu,sd,mean,std)))
        clone=model(mode).cuda()
        clone.load_state_dict(params['state'],strict=True)
        assert all(torch.equal(v.cpu(),params['state'][k]) for k,v in net.state_dict().items())
        for level,x in features.items():
            key=mode+'_'+level
            batch=x,*common,to_device(extra[level],mean,std),*extra_valid
            if mode=='axis':batch=batch[:-1]
            d=replay(net,batch,order)
            assert np.array_equal(d,replay(clone,batch,order))
            deep[key]=d
            scores[key]=.5*(norm(trees[level])+d)
            if mode in ('base','axis'):
                ref=original['arms']['pooled_'+level]
                assert digest(d)==ref['deep'] and digest(scores[key])==ref['scores']
        training[mode]=dict(model=hashlib.sha256(buf).hexdigest(),history=hist,width=width,
                            parameters=sum(v.numel() for v in net.parameters()))
        del net,clone,batch
    guard()
    assert source==origin()
    for level in ('once','repeat'):
        tag='mean_'+level
        deep[tag]=.5*(deep['base_'+level]+deep['axis_'+level])
        scores[tag]=.5*(norm(trees[level])+deep[tag])
    gold=meta('valid')['target']
    ranks={k:top(z,ids) for k,z in scores.items()}
    best=ranks['base_once']
    assert np.array_equal(best,np.load(D/(CONTROL+'_top10.npy'))) and r10(best,gold)==1637
    report={}
    for k,v in scores.items():
        level=k.split('_')[1]
        r=ranks[k];t=trees[level]
        report[k]=dict(hits=r10(r,gold),tree_hits=r10(top(t,ids),gold),deep_hits=r10(top(deep[k],ids),gold),
            scores=digest(v),tree=digest(t),deep=digest(deep[k]),vs_control=paired(r,ranks['base_'+level],gold),
            vs_axis=paired(r,ranks['axis_'+level],gold),vs_best=paired(r,best,gold),
            vs_local=paired(r,ranks['local_'+level],gold))
        emit(k,report[k]['hits'],report[k]['deep_hits'])
    kept=[]
    winner=max((k for k in report if k.split('_')[0] in PLAN or k=='mean_once'),key=lambda k:report[k]['hits'])
    if report[winner]['hits']>1637 and winner!='mean_once':
        guard()
        mode=winner.split('_')[0]
        p=out/(mode+'.pt')
        with p.open('xb') as f:f.write(snapshots[mode])
        assert sha(p)==training[mode]['model']
        kept.append(mode)
    save(dest,dict(proof=proof,rows=rows,winner=winner,saved=kept,source=source,n=len(ids),kept=len(y),training=training,arms=report))
    emit('DONE',len(report))

if __name__=='__main__':
    guard()
    training_only()
    if sys.argv[1:]==['test']:test()
    else:
        assert sys.argv[1:]==[KEY]
        run()
