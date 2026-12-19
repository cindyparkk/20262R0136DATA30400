"""Compare neighborhood shape against the density and prototype controls."""
from safe import *
from variant_rank import (torch,cpu,stats,pack,to_device,ready,top,paired,norm,repeat,digest,
    channel,training_only,ordered,replay,counted,parts,joint_axes,feedback_flow,review_flow,
    extra_flow,io,gc,fit,create)

import effective_neighbors as rel
import variant_rank as basis
from variant_fields import shuffle
KEY='shape_rank'
CONTROL='trial_checked_variant_context_repeat'
MODES=('text','both','distances','shape','extra','complete','shuffled','same','crossed')
WIDTHS=dict(text=41,both=53,distances=59,shape=67,extra=61,complete=77,shuffled=77,same=65,crossed=65)
assert tuple(WIDTHS)==MODES and len(rel.FIELDS)==27

def origin():
    guard()
    assert get(EXP/'variant_rank.json')['source']==basis.origin()
    a=rel.origin()
    assert all(get(EXP/f'effective_neighbors_{i}.json')['source']==a for i in range(4))
    return dict(code=sha(Path(__file__)),parent=sha(EXP/'variant_rank.json'),base=sha(ROOT/'variant_rank.py'),
                relative=a,probes=[sha(EXP/f'effective_neighbors_{i}.json') for i in range(4)])

def generate(emit):
    t=meta('train')
    ctx=rel.context()
    refs=[]
    ztrain=np.empty((15230,200,54),'f4')
    labels=[]
    off=0
    for tag in '0123':
        guard()
        fit,h,ids=parts(tag)
        ref=get(EXP/f'effective_neighbors_{tag}.json')
        assert digest(fit)==ref['fit'] and digest(h)==ref['held']
        z,structure=rel.build(ctx,t,fit,t['idx'][h],ids,emit)
        assert digest(z)==ref['signals'] and structure==ref['structure']
        truth=ids==t['target'][h,None]
        kept=truth.any(1)
        n=int(kept.sum())
        assert n==ref['kept']
        ztrain[off:off+n]=z[kept]
        labels.append(truth[kept].argmax(1))
        off+=n
        refs.append(dict(order=digest(ids),signals=digest(z),blocks=structure,n=n))
        del z
        emit('reference train',tag,off)
    assert off==len(ztrain) and np.isfinite(ztrain).all()
    ids=stage()['cand']
    zvalid,structure=rel.build(ctx,t,np.arange(16000),meta('valid')['idx'],ids,emit)
    refs.append(dict(order=digest(ids),signals=digest(zvalid),blocks=structure,n=len(ids)))
    emit('reference valid',len(ids))
    return digest(np.concatenate(labels)),ztrain,zvalid,refs,digest(ztrain),digest(zvalid)

def append(x,z,mode):
    assert z.shape==(*x.shape[:2],54) and x.shape[-1]==41 and mode in WIDTHS
    if mode=='text':return x
    def cols(names,sides=(0,1)):
        return z[:,:,[side*len(rel.FIELDS)+rel.FIELDS.index(k) for side in sides for k in names]]
    first=('linear','cubic')
    strong=first+('leaf','global','cosine','exclusive')
    mass=('count','uncorrected','entropy','maxmass')
    gaps=('avg','near8','near32','near96','spacing8','spacing32','spacing96')
    more=mass+gaps+('matchcount',)
    if mode=='both':y=cols(strong)
    elif mode=='distances':y=cols(first+gaps)
    elif mode=='shape':y=cols(strong+gaps)
    elif mode=='extra':y=cols(strong+mass)
    elif mode=='complete':y=cols(strong+more)
    elif mode=='shuffled':y=np.dstack((cols(strong),shuffle(cols(more))))
    else:y=np.dstack((cols(strong),cols(more,(0 if mode=='same' else 1,))))
    a=np.concatenate([x,y],axis=2)
    assert a.shape[2]==WIDTHS[mode]
    return a

def test():
    rel.test()
    rng=np.random.default_rng(321)
    aux,z=[rng.normal(size=(3,200,n)).astype('f4') for n in (41,54)]
    original=rel.select(z)
    for mode,width in WIDTHS.items():
        a=append(aux,z,mode)
        assert a.shape[-1]==width and np.array_equal(a[:,:,:41],aux)
        assert np.isfinite(a).all()
        if mode!='text':assert np.array_equal(a[:,:,41:],original[rel.MODES.index(mode)])
        net=create('base',width)
        clone=create('base',width)
        clone.load_state_dict(net.state_dict(),strict=True)
        assert all(torch.equal(v,clone.state_dict()[k]) for k,v in net.state_dict().items())
    if all((EXP/f'effective_neighbors_{k}.json').exists() for k in range(4)):assert len(origin()['probes'])==4
    print(KEY,'controls and widths PASS',flush=True)

def run():
    guard()
    source=origin()
    base=get(EXP/'extra_flow.json')
    prev=get(EXP/'incidence_flow.json')
    old=get(EXP/'variant_rank.json')
    assert old['saved']==['base_context'] and old['winner']=='base_context_repeat'
    dest=EXP/(KEY+'.json')
    out=R/KEY
    assert not dest.exists()
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    def emit(*a):print(KEY,round(time.monotonic()-start,1),*a,flush=True)
    generated=generate(emit)
    run_rank(source,base,prev,old,dest,out,emit,lambda:generated)

def run_rank(source,base,prev,old,dest,out,emit,collect):
    words,ref_ce,ref_y,vwords,checks=basis.assemble(emit)
    assert checks==old['checks']
    evidence,ce,labels,held,proof=feedback_flow.prepare(emit)
    assert np.array_equal(ref_ce,ce) and np.array_equal(ref_y,labels)
    del ref_ce,ref_y
    assert proof==prev['proof']
    obs,obs_val,rows=ordered(labels)
    assert rows==prev['rows']
    aux=basis.append(feedback_flow.fields(ce,evidence,'together'),words,'context')
    del words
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
        extra[k]=basis.append(feedback_flow.fields(v[1],held,'together'),vwords,'context')
    graph,raw,vg,vr,reference=review_flow.prepare(y,emit)
    assert reference==get(EXP/'review_flow.json')['proof']
    tm,vm=counted(train[1]),counted(valid[1])
    assert np.array_equal(tm.sum(2)>0,train[1][:,:,15]>0)
    assert np.array_equal(vm.sum(2)>0,valid[1][:,:,15]>0)
    emit('cpu',len(y),len(ids))
    sig,ztrain,zvalid,refs,ta,tb=collect()
    assert sig==digest(y) and ta==digest(ztrain) and tb==digest(zvalid)
    assert all(rec['order']==ref['candidates'] for rec,ref in zip(refs,checks))
    guard()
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
    for mode,width in WIDTHS.items():
        guard()
        a=append(aux,ztrain,mode)
        mean,std=stats(a)
        u=to_device(a,mean,std)
        del a
        inputs=(*data,u,*extra_train)
        if mode=='text':
            prior=old['training']['base_context']
            hist=prior['history']
            path=R/'variant_rank/base_context.pt'
            assert sha(path)==prior['model']
            buf=path.read_bytes()
            net=create('base',width).cuda()
            net.load_state_dict(torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)['state'],strict=True)
        else:
            net,hist=fit('base',mode,width,inputs,target,emit)
            memory=io.BytesIO()
            torch.save(dict(state=net.state_dict(),mean=mu,std=sd,extra_mean=mean,extra_std=std),memory)
            buf=memory.getvalue()
            p=out/(mode+'.pt')
            with p.open('xb') as f:
                f.write(buf)
                f.flush()
                os.fsync(f.fileno())
            assert sha(p)==hashlib.sha256(buf).hexdigest()
            buf=p.read_bytes()
            snapshots[mode]=p
        del inputs,u
        params=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
        assert all(torch.equal(a.cpu(),params[k]) for k,a in zip(('mean','std','extra_mean','extra_std'),(mu,sd,mean,std)))
        clone=create('base',width).cuda()
        clone.load_state_dict(params['state'],strict=True)
        assert all(torch.equal(v.cpu(),params['state'][k]) for k,v in net.state_dict().items())
        for level,x in features.items():
            key=mode+'_'+level
            batch=x,*common,to_device(append(extra[level],zvalid,mode),mean,std),*extra_valid
            d=replay(net,batch,order)
            assert np.array_equal(d,replay(clone,batch,order))
            deep[key]=d
            scores[key]=.5*(norm(trees[level])+d)
            if mode=='text':
                ref=old['arms']['base_context_'+level]
                assert digest(d)==ref['deep'] and digest(scores[key])==ref['scores']
        training[mode]=dict(model=hashlib.sha256(buf).hexdigest(),history=hist,width=width,
                            parameters=sum(v.numel() for v in net.parameters()))
        emit('fitted',mode,width)
        del net,clone,batch
    guard()
    assert source==origin()
    gold=meta('valid')['target']
    ranks={k:top(z,ids) for k,z in scores.items()}
    best=ranks['text_repeat']
    assert r10(best,gold)==1639
    if (EXP/('verify_'+CONTROL+'.json')).exists():
        assert get(EXP/('verify_'+CONTROL+'.json'))['equal']
        assert np.array_equal(best,np.load(D/(CONTROL+'_top10.npy')))
    report={}
    for k,v in scores.items():
        mode,level=k.split('_')
        r=ranks[k];t=trees[level]
        report[k]=dict(hits=r10(r,gold),tree_hits=r10(top(t,ids),gold),deep_hits=r10(top(deep[k],ids),gold),
            scores=digest(v),tree=digest(t),deep=digest(deep[k]),vs_best=paired(r,best,gold))
        for m in ('text','both','shuffled'):
            report[k]['vs_'+m]=paired(r,ranks[m+'_'+level],gold)
        emit(k,report[k]['hits'],report[k]['deep_hits'])
    kept=list(snapshots)
    assert set(kept)==set(WIDTHS)-{'text'}
    assert all(sha(p)==training[k]['model'] for k,p in snapshots.items())
    winner=max([k for k in report if not k.startswith('shuffled_')],key=lambda k:report[k]['hits'])
    save(dest,dict(proof=proof,rows=rows,checks=checks,panels=refs,winner=winner,saved=kept,source=source,n=len(ids),kept=len(y),training=training,arms=report))
    emit('DONE',len(report))

if __name__=='__main__':
    guard()
    training_only()
    if sys.argv[1:]==['test']:test()
    else:
        assert sys.argv[1:]==[KEY]
        run()
