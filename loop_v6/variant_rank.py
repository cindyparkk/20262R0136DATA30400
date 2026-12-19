"""Test catalog word distinctiveness in both members of the frozen two-network design."""
from safe import *
from bank_flow import (torch,cpu,stats,pack,to_device,ready,top,paired,norm,repeat,digest,channel)
from wide_groups import training_only
from condition_net import ordered
from joint_axes import replay,PAPERS,nn,bank_flow,patch
from checked_incidence import counted
from variant_fields import context,collect,shuffle,parts
import variant_fields,joined_flow,incidence_flow,joint_axes,axial_flow
import incidence,condition_flow
import feedback_flow,review_flow,extra_flow,io,gc
KEY='variant_rank'
CONTROL='trial_checked_joined_mean_once'
WIDTHS=dict(base=33,direct=37,shuffled=45,context=41,hidden=41,both=45)
FAMILIES=('base','axis')

def origin():
    guard()
    assert get(EXP/'condition_flow.json')['source']==condition_flow.origin()
    assert get(EXP/'incidence_flow.json')['source']==incidence_flow.origin()
    assert get(EXP/'axial_flow.json')['source']==axial_flow.origin()
    deps=('variant_fields','seller_language','joined_flow','joint_axes','axial_rank','axial_flow','checked_incidence','incidence_flow','condition_net','bank_flow','bank_channels','review_graph','review_attributes','review_match','feedback_flow')
    return dict(code=sha(Path(__file__)),parent=sha(EXP/'incidence_flow.json'),axis=sha(EXP/'axial_flow.json'),channels=incidence.source(),control=sha(EXP/(CONTROL+'.json')),
                modules={k:sha(ROOT/(k+'.py')) for k in deps},papers=PAPERS+variant_fields.PAPERS,probes=[sha(EXP/f"variant_fields_{t}.json") for t in "0123"],
                current=sha(EXP/"joined_flow.json"))

def assemble(emit):
    t=meta('train')
    rows=meta('valid')['idx']
    assert not np.intersect1d(rows,t['idx']).size
    ctx=context(emit)
    sets={}
    for tag in '0123':
        fit,h,ids=parts(tag)
        sets[tag]=(t['idx'][h],ids)
    sets['valid']=(rows,stage()['cand'])
    signals=collect(ctx,sets,emit)
    info=ctx[-1]
    del ctx
    gc.collect()
    prior=get(EXP/'extra_flow.json')['proof']
    catalog=np.empty((15230,200,12),'f4')
    ce=np.empty((15230,200,11),'f4')
    labels=[];proof=[]
    pos=0
    for j,tag in enumerate('0123'):
        guard()
        fit,h,ids=parts(tag)
        ref=get(EXP/f'variant_fields_{tag}.json')
        assert ref['source']==variant_fields.source() and ref['structure']==info
        assert digest(fit)==ref['fit'] and digest(h)==ref['held']
        assert not np.intersect1d(t['target'][fit],t['target'][h]).size
        z=signals.pop(tag)
        assert digest(z)==ref['signals']
        v,sig=channel.ce(tag,ids,extra_flow.saved(tag)[0])
        assert sig==prior[j]['ce'] and digest(v[1])==prior[j]['extra'][1]
        valid=ids==t['target'][h,None]
        keep=valid.any(1)
        labels.append(valid[keep].argmax(1))
        n=int(keep.sum())
        catalog[pos:pos+n]=z[keep]
        ce[pos:pos+n]=v[1,keep]
        proof.append(dict(n=n,ce=prior[j]['extra'][1],extra=ref['signals'],candidates=digest(ids)))
        pos+=n
        emit('trainpanel',tag,pos)
    assert pos==len(ce) and np.isfinite(ce).all() and np.isfinite(catalog).all()
    held=signals.pop('valid')
    assert not signals and held.shape==(2000,200,12) and np.isfinite(held).all()
    proof.append(dict(n=len(rows),candidates=digest(sets['valid'][1]),extra=digest(held)))
    return catalog,ce,np.concatenate(labels),held,proof

def append(x,z,mode):
    assert z.shape==(*x.shape[:2],12) and x.shape[-1]==33
    if mode=='base':return x
    vals=[x,z[:,:,:4]]
    if mode=='shuffled':vals.append(shuffle(z[:,:,4:]))
    if mode=='context':vals.append(z[:,:,4:8])
    if mode=='hidden':vals.append(z[:,:,8:])
    if mode=='both':vals.append(z[:,:,4:])
    a=np.concatenate(vals,axis=2)
    assert a.shape[-1]==WIDTHS[mode]
    return a

def create(family,width):
    assert family in FAMILIES
    net=joint_axes.model(family)
    if width>33:
        net.width=width
        net.extra=nn.Linear(width*4,64,bias=False)
        nn.init.zeros_(net.extra.weight)
    return net

def fit(family,mode,width,inputs,target,emit):
    with patch.object(bank_flow.channel,'Extra',lambda w:create(family,w)):
        return bank_flow.fit(family+'_'+mode,width,inputs,target,emit)

def test():
    guard()
    torch.set_num_threads(2)
    torch.manual_seed(824)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31);t[:,:,15]=1.;t[:,85:,15]=0.
    f=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    g=torch.randn(3,200,200).softmax(2)
    r=torch.randn(3,200,5,3)
    v=torch.randn(3,200,66)
    a=torch.randn(3,5,12)
    mask=torch.randint(0,2,(3,96,5),dtype=torch.uint8)
    mask[:,:85,0]=1
    mask[:,85:]=0
    order=np.tile(np.arange(200),(3,1))
    rng=np.random.default_rng(594)
    aux,z=[rng.normal(size=(3,200,n)).astype('f4') for n in (33,12)]
    for mode,width in WIDTHS.items():
        y=append(aux,z,mode)
        assert y.shape==(3,200,width) and np.array_equal(y[:,:,:33],aux)
        if mode=='shuffled':
            assert np.array_equal(np.sort(y[:,:,37:],axis=1),np.sort(z[:,:,4:],axis=1))
            assert not np.array_equal(y[:,:,37:],z[:,:,4:])
        if mode in ('context','hidden'):
            assert np.array_equal(y[:,:,37:],z[:,:,4:8] if mode=='context' else z[:,:,8:])
        for fam in FAMILIES:
            torch.manual_seed(71176)
            net=create(fam,width).eval()
            u=torch.randn(3,200,width*2)
            data=(x,t,f,g,r,u,a)+((mask,) if fam=='base' else ())
            out=net(*data)
            torch.manual_seed(71176)
            orig=joint_axes.model(fam).eval()
            assert torch.equal(out.detach(),orig(*data[:5],v,*data[6:]).detach())
            assert sum(p.numel() for p in net.parameters())==(178416 if fam=='base' else 182128)+(width-33)*256
            out.square().mean().backward()
            assert net.extra.weight.grad.abs().sum()>0 and torch.isfinite(net.extra.weight.grad).all()
            with torch.no_grad():net.extra.weight.normal_(0,.005)
            replay(net,data,order)
    variant_fields.test()
    print(KEY,'PASS matched initial scores, gradients, column controls and candidate permutation',flush=True)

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
    ztrain,ref_ce,ref_y,zvalid,checks=assemble(emit)
    evidence,ce,labels,held,proof=feedback_flow.prepare(emit)
    assert np.array_equal(ref_ce,ce) and np.array_equal(ref_y,labels)
    del ref_ce,ref_y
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
    old=get(EXP/'joined_flow.json')
    for mode,width in WIDTHS.items():
        guard()
        a=append(aux,ztrain,mode)
        mean,std=stats(a)
        u=to_device(a,mean,std)
        del a
        for family in FAMILIES:
            inputs=(*data,u,*extra_train)
            if family=='axis':inputs=inputs[:-1]
            name=family+'_'+mode
            if mode=='base':
                prior=old['training'][family]
                hist=prior['history']
                path=R/('incidence_flow' if family=='base' else 'axial_flow')/'pooled.pt'
                assert sha(path)==prior['model']
                buf=path.read_bytes()
                net=create(family,width).cuda()
                net.load_state_dict(torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)['state'],strict=True)
            else:
                net,hist=fit(family,mode,width,inputs,target,emit)
                memory=io.BytesIO()
                torch.save(dict(state=net.state_dict(),mean=mu,std=sd,extra_mean=mean,extra_std=std),memory)
                buf=memory.getvalue()
                snapshots[name]=buf
            del inputs
            params=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
            assert all(torch.equal(a.cpu(),params[k]) for k,a in zip(('mean','std','extra_mean','extra_std'),(mu,sd,mean,std)))
            clone=create(family,width).cuda()
            clone.load_state_dict(params['state'],strict=True)
            assert all(torch.equal(v.cpu(),params['state'][k]) for k,v in net.state_dict().items())
            for level,x in features.items():
                key=name+'_'+level
                batch=x,*common,to_device(append(extra[level],zvalid,mode),mean,std),*extra_valid
                if family=='axis':batch=batch[:-1]
                d=replay(net,batch,order)
                assert np.array_equal(d,replay(clone,batch,order))
                deep[key]=d
                scores[key]=.5*(norm(trees[level])+d)
                if mode=='base':
                    ref=old['arms'][family+'_'+level]
                    assert digest(d)==ref['deep'] and digest(scores[key])==ref['scores']
            training[name]=dict(model=hashlib.sha256(buf).hexdigest(),history=hist,width=width,
                                parameters=sum(v.numel() for v in net.parameters()))
            emit('fitted',name,width)
            del net,clone,batch
        del u
        for level in ('once','repeat'):
            suffix='_'+mode+'_'+level
            key='mean'+suffix
            deep[key]=.5*(deep['base'+suffix]+deep['axis'+suffix])
            scores[key]=.5*(norm(trees[level])+deep[key])
            if mode=='base':assert digest(scores[key])==old['arms']['mean_'+level]['scores']
    guard()
    assert source==origin()
    gold=meta('valid')['target']
    ranks={k:top(z,ids) for k,z in scores.items()}
    best=ranks['mean_base_once']
    assert np.array_equal(best,np.load(D/(CONTROL+'_top10.npy'))) and r10(best,gold)==1638
    report={}
    for k,v in scores.items():
        family,mode,level=k.split('_')
        r=ranks[k];t=trees[level]
        report[k]=dict(hits=r10(r,gold),tree_hits=r10(top(t,ids),gold),deep_hits=r10(top(deep[k],ids),gold),
            scores=digest(v),tree=digest(t),deep=digest(deep[k]),vs_best=paired(r,best,gold))
        for m in ('base','direct','shuffled'):
            report[k]['vs_'+m]=paired(r,ranks[family+'_'+m+'_'+level],gold)
        emit(k,report[k]['hits'],report[k]['deep_hits'])
    kept=[]
    winner=max(report,key=lambda k:report[k]['hits'])
    if report[winner]['hits']>1638:
        guard()
        family,mode,_=winner.split('_')
        assert mode!='base'
        for m in FAMILIES if family=='mean' else [family]:
            name=m+'_'+mode
            p=out/(name+'.pt')
            with p.open('xb') as f:f.write(snapshots[name])
            assert sha(p)==training[name]['model']
            kept.append(name)
    save(dest,dict(proof=proof,rows=rows,checks=checks,winner=winner,saved=kept,source=source,n=len(ids),kept=len(y),training=training,arms=report))
    emit('DONE',len(report))

if __name__=='__main__':
    guard()
    training_only()
    if sys.argv[1:]==['test']:test()
    else:
        assert sys.argv[1:]==[KEY]
        run()
