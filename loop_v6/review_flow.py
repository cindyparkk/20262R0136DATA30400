"""Train review aggregation in the contextual reranker on strictly held-out evidence."""
from safe import *
from kernel_flow import (torch,F,cpu,claim,stats,pack,top,paired,digest,panel,context,parts,
                         learn as control_learn,provenance as original,norm)
from latent_flow import repeat,BEST
from review_graph import MODES,inputs,network,replay
from review_match import gather,dictionaries,sources
from aligned_fit import to_device
import io,gc
KEY='review_flow'

def provenance():
    refs=['kernel_flow','cross_grid','rotation_repeat_stack',BEST,'verify_'+BEST]
    return dict(code={k:sha(ROOT/(k+'.py')) for k in (KEY,'review_graph','latent_flow','kernel_flow')},
        base=original(),source=sources(),reports={k:sha(EXP/(k+'.json')) for k in refs},
        folds=[sha(EXP/f'review_match_{k}.json') for k in '0123'])

def prepare(y,emit):
    guard()
    ctx=context()
    tokens=dictionaries()
    t=meta('train')
    old=get(EXP/'kernel_flow.json')
    assert old['source']==original()
    proofs=[]
    train=np.empty((len(y),200,200),'f2')
    scores=np.empty((len(y),200,5,3),'f4')
    start=0
    for i,tag in enumerate('0123'):
        guard()
        _,h,ids=parts(tag)
        label=ids==t['target'][h,None]
        keep=label.any(1)
        end=start+int(keep.sum())
        assert np.array_equal(y[start:end],label[keep].argmax(1))
        raw,rec=gather(tokens,tag)
        r=get(EXP/f'review_match_{tag}.json')
        assert r['source']==sources() and rec==r['proof']
        mats,proof=panel(ctx,tag,keep,emit)
        assert proof==old['proof'][i] and proof['panel']==digest(ids)
        train[start:end]=mats[1]
        scores[start:end]=raw[keep]
        proofs.append(dict(kernel=proof,inputs=rec,kept=digest(scores[start:end])))
        del mats,raw
        start=end
    assert start==len(y)==15230
    guard()
    held,rec=gather(tokens,'valid')
    val,proof=panel(ctx,'valid',emit=emit)
    assert proof==old['proof'][-1] and proof['panel']==rec['candidates']
    proofs.append(dict(kernel=proof,inputs=rec,kept=digest(held)))
    return train,scores,val[1].copy(),held,proofs

def learn(mode,data,target,emit):
    if mode=='full':return control_learn(mode,data,target,emit)
    guard()
    torch.manual_seed(71176)
    net=network(mode).cuda()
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

def ready(out):
    guard()
    (out/'ready').touch()
    end=time.monotonic()+3600
    while not (out/'device.json').exists():
        guard()
        if time.monotonic()>end:raise SystemExit('GPU wait expired')
        time.sleep(4)
    guard()
    claim(get(out/'device.json'))
    torch.set_num_threads(3)

def measure(scores,deeps,ids,trees):
    guard()
    gold=meta('valid')['target']
    path=D/(BEST+'_scores.npy')
    assert sha(path)==get(EXP/('verify_'+BEST+'.json'))['sha']
    best=top(np.load(path),ids)
    assert r10(best,gold)==1618 and np.array_equal(best,np.load(D/(BEST+'_top10.npy')))
    ranks={k:top(z,ids) for k,z in scores.items()}
    results={}
    for k,v in scores.items():
        key,level=k.split('_')
        ref=ranks['full_'+level]
        shuffled=ranks['shuffled_'+level]
        r=ranks[k]
        t=trees[level]
        results[k]=dict(hits=r10(r,gold),tree_hits=r10(top(t,ids),gold),deep_hits=r10(top(deeps[k],ids),gold),
            scores=digest(v),tree=digest(t),deep=digest(deeps[k]),vs_control=paired(r,ref,gold),
            vs_shuffled=paired(r,shuffled,gold),vs_best=paired(r,best,gold))
    return results

def run():
    guard()
    origin=provenance()
    ref=get(EXP/'kernel_flow.json')
    out=R/KEY
    dest=EXP/(KEY+'.json')
    assert not dest.exists()
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    def emit(*a):print(KEY,round(time.monotonic()-start,1),*a,flush=True)
    train,y,valid,ids,order,tree=cpu(emit)
    x2,t2=repeat(valid[0],ids,order)
    assert digest(tree['tail'])==ref['arms']['full_tail']['tree']
    trees={'once':tree['tail'],'repeat':t2}
    gc.collect()
    graph,raw,vg,vr,proof=prepare(y,emit)
    emit('ready',len(y),len(ids))
    ready(out)
    mean,std=stats(train[0])
    data=(*pack(*train,mean,std),torch.from_numpy(graph).cuda())
    held=pack(*valid,mean,std)
    second=to_device(x2,mean,std)
    common=(*held[1:],torch.from_numpy(vg).cuda())
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    del x2,train,valid,graph,vg
    training={};values={};deep={};snapshots={}
    for mode in MODES:
        guard()
        aug=data if mode=='full' else (*data,inputs(raw,mode).cuda())
        aux=common if mode=='full' else (*common,inputs(vr,mode).cuda())
        net,hist=learn(mode,aug,target,emit)
        if mode=='full':
            base=ref['training']['full']
            assert hist==base['history']
            path=R/'kernel_flow'/'full.pt'
            assert sha(path)==base['model']
            buf=path.read_bytes()
        else:
            memory=io.BytesIO()
            torch.save(dict(state=net.state_dict(),mean=mean,std=std),memory)
            buf=memory.getvalue()
            snapshots[mode]=buf
        blob=torch.load(io.BytesIO(buf),map_location='cpu',weights_only=True)
        assert torch.equal(blob['mean'],mean.cpu()) and torch.equal(blob['std'],std.cpu())
        clone=network(mode).cuda()
        clone.load_state_dict(blob['state'],strict=True)
        for level,x in [('once',held[0]),('repeat',second)]:
            guard()
            k=mode+'_'+level
            s=replay(net,(x,*aux),order)
            assert np.array_equal(s,replay(clone,(x,*aux),order))
            deep[k]=s
            values[k]=.5*(norm(trees[level])+s)
        if mode=='full':
            assert digest(values['full_once'])==ref['arms']['full_tail']['scores']
            assert digest(values['full_repeat'])==get(EXP/'cross_grid.json')['arms']['repeat_full']['scores']
        assert all(torch.equal(v.cpu(),blob['state'][k]) for k,v in net.state_dict().items())
        training[mode]=dict(model=hashlib.sha256(buf).hexdigest(),history=hist,
                            parameters=sum(v.numel() for v in net.parameters()))
        del blob,clone,net,aug,aux
    guard()
    assert origin==provenance()
    reports=measure(values,deep,ids,trees)
    for k,v in reports.items():emit(k,v['hits'],v['deep_hits'])
    kept=[]
    for k,buf in snapshots.items():
        if max(reports[k+'_'+level]['hits'] for level in trees)>1618:
            p=out/(k+'.pt')
            with p.open('xb') as f:f.write(buf)
            assert sha(p)==training[k]['model']
            kept.append(k)
    save(dest,dict(proof=proof,saved=kept,source=origin,n=len(ids),kept=len(y),training=training,arms=reports))
    emit('DONE',len(reports))

if __name__=='__main__':
    guard()
    if sys.argv[1:]==['test']:
        from review_graph import test
        test()
        valid,rec=gather(dictionaries(),'valid')
        assert rec['candidates']==get(EXP/'kernel_flow.json')['proof'][-1]['panel']
        for mode in MODES[1:]:assert inputs(valid,mode).shape==(2000,200,5,3)
        print(KEY,'validation orientation and aligned view checks PASS',flush=True)
    else:
        assert sys.argv[1:]==[KEY]
        run()
