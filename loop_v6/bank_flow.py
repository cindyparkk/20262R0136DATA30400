"""Train the review network on conditional estimates for each retrieved product."""
from safe import *
import review_flow,bank_channels as channel,review_graph,gc,io
from review_flow import torch,F,digest,cpu,pack,stats,to_device,ready,top,paired,norm,repeat

KEY='bank_flow'
CONTROL='trial_checked_views_gated_once'
MODES=('full',*channel.MODES)

def provenance():
    assert get(EXP/'review_flow.json')['source']==review_flow.provenance()
    return dict(code=sha(Path(__file__)),source=channel.source(),parent=sha(EXP/'review_flow.json'),
                control=sha(EXP/(CONTROL+'.json')),train=sha(ROOT/'review_flow.py'))

def fit(mode,width,data,target,emit):
    if mode=='full':return review_flow.learn('gated',data,target,emit)
    guard()
    torch.manual_seed(71176)
    net=channel.Extra(width).cuda()
    torch.cuda.manual_seed(71176)
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.012,fused=True)
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,.0012,epochs=7,steps_per_epoch=(len(target)+63)//64,pct_start=.12)
    scale=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2400)
    hist=[]
    for ep in range(7):
        guard()
        net.train()
        seen=torch.zeros(2,device='cuda')
        seq=torch.as_tensor(np.random.default_rng(700+ep).permutation(len(target)),device='cuda')
        skips=0
        for j,ii in enumerate(seq.split(64)):
            if j%50==0:guard()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):z=net(*(a[ii] for a in data))
            loss=F.cross_entropy(z,target[ii])
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nnorm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            before=scale.get_scale()
            scale.step(opt);scale.update()
            if scale.get_scale()>=before:plan.step()
            else:skips+=1
            seen+=torch.stack([loss.detach()*len(ii),(z.detach().topk(10,1).indices==target[ii,None]).any(1).sum()])
        assert skips<5 and torch.isfinite(seen).all() and torch.isfinite(nnorm)
        hist.append(dict(epoch=ep+1,skips=skips,stats=(seen/len(target)).tolist()))
        emit('train',mode,ep+1,skips)
    return net,hist

def augment(train,y,held,x2,emit):
    data,proof=channel.training(train[0],y,emit)
    once,rec=channel.validation(held[0])
    second,rec2=channel.validation(x2)
    assert rec['panel']==rec2['panel'] and rec['data']!=rec2['data']
    assert all(a!=b for a,b in zip(rec['signals'],rec2['signals']))
    return data,once,second,proof+[rec,rec2]

def verify_control(results,base):
    for level in ('once','repeat'):
        left,right=results['full_'+level],base['arms']['gated_'+level]
        assert all(left[k]==right[k] for k in ('scores','tree','deep','hits','tree_hits','deep_hits'))

def run(name=KEY,modes=MODES,origin=provenance,prepare=augment):
    guard()
    initial=origin()
    base=get(EXP/'review_flow.json')
    old=base['training']['gated']
    assert get(EXP/('verify_'+CONTROL+'.json'))['equal']
    out=R/name
    dest=EXP/(name+'.json')
    assert not dest.exists() and modes[0]=='full' and 'shuffled' in modes
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    def emit(*a):print(name,round(time.monotonic()-start,1),*a,flush=True)
    train,y,valid,ids,order,tree=cpu(emit)
    x2,t2=repeat(valid[0],ids,order)
    trees={'once':tree['tail'],'repeat':t2}
    for level,t in trees.items():assert digest(t)==base['arms']['gated_'+level]['tree']
    gc.collect()
    aux,once,second,proof=prepare(train,y,valid,x2,emit)
    graph,raw,vg,vr,reference=review_flow.prepare(y,emit)
    assert reference==base['proof']
    emit('ready',len(y),len(ids))
    ready(out)
    mu,sd=stats(train[0])
    data=(*pack(*train,mu,sd),torch.from_numpy(graph).cuda(),torch.from_numpy(raw).cuda())
    x,t,f=pack(*valid,mu,sd)
    features={'once':x,'repeat':to_device(x2,mu,sd)}
    common=(t,f,torch.from_numpy(vg).cuda(),torch.from_numpy(vr).cuda())
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    del x2,train,valid,graph,raw,vg,vr
    training={};values={};deep={};snapshots={}
    assert len(aux)==len(modes)-1==len(once)==len(second)
    for i,mode in enumerate(modes):
        guard()
        if i==0:
            width=0
            inputs=data
            extra={}
            moments={}
        else:
            arr=aux[i-1]
            width=arr.shape[-1]
            assert arr.shape==(len(y),200,width) and width in (10,11,21)
            mean,std=stats(arr)
            inputs=(*data,to_device(arr,mean,std))
            extra={k:to_device(w[i-1],mean,std) for k,w in [('once',once),('repeat',second)]}
            moments=dict(extra_mean=mean,extra_std=std)
        net,hist=fit(mode,width,inputs,target,emit)
        if i==0:
            assert hist==old['history']
            path=R/'review_flow/gated.pt'
            assert sha(path)==old['model']
            buf=path.read_bytes()
        else:
            memory=io.BytesIO()
            torch.save(dict(state=net.state_dict(),mean=mu,std=sd,**moments),memory)
            buf=memory.getvalue()
            snapshots[mode]=buf
        params=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
        assert torch.equal(params['mean'],mu.cpu()) and torch.equal(params['std'],sd.cpu())
        assert all(torch.equal(params[k],v.cpu()) for k,v in moments.items())
        clone=(channel.Extra(width) if i else review_graph.network('gated')).cuda()
        clone.load_state_dict(params['state'],strict=True)
        for level,x in features.items():
            key=mode+'_'+level
            valid_inputs=(x,*common,extra[level]) if i else (x,*common)
            replay=channel.replay if i else review_graph.replay
            s=replay(net,valid_inputs,order)
            assert np.array_equal(s,replay(clone,valid_inputs,order))
            deep[key]=s
            values[key]=.5*(norm(trees[level])+s)
        training[mode]=dict(model=hashlib.sha256(buf).hexdigest(),history=hist,width=width,
                            parameters=sum(v.numel() for v in net.parameters()))
        del net,clone,inputs,extra,valid_inputs
    guard()
    assert initial==origin()
    gold=meta('valid')['target']
    ranks={k:top(z,ids) for k,z in values.items()}
    best=ranks['full_once']
    assert np.array_equal(best,np.load(D/(CONTROL+'_top10.npy'))) and r10(best,gold)==1621
    results={}
    for k,v in values.items():
        level=k.split('_')[1]
        r=ranks[k]
        t=trees[level]
        results[k]=dict(hits=r10(r,gold),tree_hits=r10(top(t,ids),gold),deep_hits=r10(top(deep[k],ids),gold),
            scores=digest(v),tree=digest(t),deep=digest(deep[k]),vs_control=paired(r,ranks['full_'+level],gold),
            vs_shuffled=paired(r,ranks['shuffled_'+level],gold),vs_best=paired(r,best,gold))
        emit(k,results[k]['hits'],results[k]['deep_hits'])
    verify_control(results,base)
    kept=[]
    for mode,buf in snapshots.items():
        if max(results[mode+'_'+k]['hits'] for k in trees)>1621:
            guard()
            p=out/(mode+'.pt')
            with p.open('xb') as f:f.write(buf)
            assert sha(p)==training[mode]['model']
            kept.append(mode)
    save(dest,dict(proof=proof,saved=kept,source=initial,n=len(ids),kept=len(y),training=training,arms=results))
    emit('DONE',len(results))

if __name__=='__main__':
    guard()
    if sys.argv[1:]==['test']:
        channel.test()
        provenance()
        ref=Path('review_flow.py').read_text()
        this=Path(__file__).read_text()
        assert ref[ref.index('    torch.cuda.manual_seed(71176)'):ref.index('    return net,hist')]==this[this.index('    torch.cuda.manual_seed(71176)'):this.index('    return net,hist')]
        print(KEY,'PASS schedule and provenance',flush=True)
    else:
        assert sys.argv[1:]==[KEY]
        run()
