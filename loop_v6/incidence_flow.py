"""Pass lexical evidence back to the actual reviews before candidate-level pooling."""
from safe import *
from bank_flow import (torch,cpu,stats,pack,to_device,ready,top,paired,norm,repeat,digest,channel)
from wide_groups import training_only
from condition_net import ordered
from incidence import (MODES,WIDTHS,model,fit,replay,attach,test,PAPERS,prepare)
import incidence,condition_flow
import feedback_flow,review_flow,extra_flow,io,gc
KEY='incidence_flow'
CONTROL='trial_checked_condition_direct_once'

def origin():
    guard()
    assert get(EXP/'condition_flow.json')['source']==condition_flow.origin()
    deps=('condition_net','bank_flow','bank_channels','review_graph','review_attributes','review_match','feedback_flow')
    return dict(code=sha(Path(__file__)),parent=sha(EXP/'condition_flow.json'),channels=incidence.source(),control=sha(EXP/(CONTROL+'.json')),
                modules={k:sha(ROOT/(k+'.py')) for k in deps},papers=PAPERS)

def run():
    guard()
    source=origin()
    base=get(EXP/'extra_flow.json')
    prev=get(EXP/'condition_flow.json')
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
    train_ctx,valid_ctx,checks=prepare(train,y,valid,emit)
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
    for mode,width in zip(MODES,WIDTHS):
        guard()
        a=aux
        assert a.shape[-1]==width
        mean,std=stats(a)
        inputs=(*data,to_device(a,mean,std),*attach(obs,train_ctx,mode))
        del a
        net,hist=fit(mode,inputs,target,emit)
        del inputs
        if mode=='base':
            old=prev['training']['direct']
            assert hist==old['history']
            path=R/'condition_flow/direct.pt'
            assert sha(path)==old['model']
            buf=path.read_bytes()
        else:
            memory=io.BytesIO()
            torch.save(dict(state=net.state_dict(),mean=mu,std=sd,extra_mean=mean,extra_std=std),memory)
            buf=memory.getvalue()
            snapshots[mode]=buf
        params=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
        assert all(torch.equal(a.cpu(),params[k]) for k,a in zip(('mean','std','extra_mean','extra_std'),(mu,sd,mean,std)))
        clone=model(mode).cuda()
        clone.load_state_dict(params['state'],strict=True)
        assert all(torch.equal(v.cpu(),params['state'][k]) for k,v in net.state_dict().items())
        for level,x in features.items():
            key=mode+'_'+level
            batch=x,*common,to_device(extra[level],mean,std),*attach(obs_val,valid_ctx,mode)
            d=replay(net,batch,order)
            assert np.array_equal(d,replay(clone,batch,order))
            deep[key]=d
            scores[key]=.5*(norm(trees[level])+d)
            if mode=='base':
                ref=prev['arms']['direct_'+level]
                assert digest(d)==ref['deep'] and digest(scores[key])==ref['scores']
        training[mode]=dict(model=hashlib.sha256(buf).hexdigest(),history=hist,width=width,
                            parameters=sum(v.numel() for v in net.parameters()))
        del net,clone,batch
    guard()
    assert source==origin()
    gold=meta('valid')['target']
    ranks={k:top(z,ids) for k,z in scores.items()}
    best=ranks['base_once']
    assert np.array_equal(best,np.load(D/(CONTROL+'_top10.npy'))) and r10(best,gold)==1635
    report={}
    for k,v in scores.items():
        level=k.split('_')[1]
        r=ranks[k];t=trees[level]
        report[k]=dict(hits=r10(r,gold),tree_hits=r10(top(t,ids),gold),deep_hits=r10(top(deep[k],ids),gold),
            scores=digest(v),tree=digest(t),deep=digest(deep[k]),vs_control=paired(r,ranks['base_'+level],gold),
            vs_pooled=paired(r,ranks['pooled_'+level],gold),vs_best=paired(r,best,gold),
            vs_shuffled=paired(r,ranks['shuffled_'+level],gold))
        emit(k,report[k]['hits'],report[k]['deep_hits'])
    kept=[]
    winner=max((k for k in report if not k.startswith('shuffled_')),key=lambda k:report[k]['hits'])
    if report[winner]['hits']>1635:
        guard()
        mode=winner.split('_')[0]
        p=out/(mode+'.pt')
        with p.open('xb') as f:f.write(snapshots[mode])
        assert sha(p)==training[mode]['model']
        kept.append(mode)
    save(dest,dict(proof=proof,rows=rows,checks=checks,saved=kept,source=source,n=len(ids),kept=len(y),training=training,arms=report))
    emit('DONE',len(report))

if __name__=='__main__':
    guard()
    training_only()
    if sys.argv[1:]==['test']:test()
    else:
        assert sys.argv[1:]==[KEY]
        run()
