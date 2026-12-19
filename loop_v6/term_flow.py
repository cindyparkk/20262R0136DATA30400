"""Train a two-pass candidate-to-term-to-candidate ranker from nested OOF evidence."""
from safe import *
from nested_attention import collect,validation,sources_used
from aligned_attention import prepare,sources,swap,digest,root
from aligned_fit import torch,nn,F,stats,pack,predict,reload,claim,Unified,norm,predict_tree
from matched_stack import top
from evaluate import paired
import socket,gc

KEY='term_flow'
MODES=('original','global','linked')
PAPERS=['https://arxiv.org/abs/1809.05679','https://proceedings.mlr.press/v70/gilmer17a.html']
def code():
    return dict(parent=sources_used(),self=sha(Path(__file__)),papers=PAPERS,
                models={k:sha(ROOT/(k+'.py')) for k in ['term_deep','train_sets','group_rank','nested_tail']})

class Flow(Unified):
    def __init__(self,mode,bounded=True):
        super().__init__(670,True)
        assert mode in MODES
        self.mode=mode
        self.bounded=bounded
        if mode!='original':
            self.send=nn.Sequential(nn.Linear(670,32),nn.GELU(),nn.Linear(32,16))
            self.receive=nn.Sequential(nn.Linear(31+32,48),nn.GELU(),nn.Linear(48,32))
            nn.init.zeros_(self.receive[-1].weight)
            nn.init.zeros_(self.receive[-1].bias)

    def messages(self,x,flags):
        values=self.send(x).float()
        if self.bounded:values=values.tanh()
        edges=(flags&1).ne(0).float()
        # Use candidate vectors from the same query. A global mean is the matched control.
        if self.mode=='global':edges=torch.ones_like(edges)
        with torch.autocast(x.device.type,enabled=False):
            den=edges.sum(2,keepdim=True).clamp_min(1)
            avg=edges.bmm(values)/den
            moment=edges.bmm(values.square())/den
            return torch.cat([avg,(moment-avg.square()).clamp_min(0)],2)

    def forward(self,x,t,flags):
        if self.mode=='original':return super().forward(x,t,flags)
        m=self.messages(x,flags)
        w=self.word(t)+self.receive(torch.cat([t,m],2))
        w=(w*t[:,:,15:16]).view(len(t),-1,8)
        mask=flags[:,:,:,None].bitwise_and(self.bits).ne(0).permute(0,2,1,3).flatten(2)
        if self.bounded:
            with torch.autocast(x.device.type,enabled=False):
                raw=mask.float().bmm(w.float())
        else:raw=mask.to(w.dtype).bmm(w).float()
        r=(raw-raw.mean(1,keepdim=True))/(raw.std(1,unbiased=False,keepdim=True)+.12)
        return self.rank(torch.cat([x,raw.clamp(-12,12)*.25,r.clamp(-6,6)],-1))

def test():
    guard()
    torch.set_num_threads(2)
    torch.manual_seed(192)
    x=torch.randn(3,200,670)
    t=torch.randn(3,96,31)
    t[:,:,15]=1.
    t[:,83:,15]=0.
    flags=torch.randint(0,16,(3,96,200),dtype=torch.uint8)
    flags[:,0]=0
    flags[:,1]=1
    pc,pt=torch.randperm(200),torch.randperm(96)
    z0=None
    counts=[]
    for mode in MODES:
        torch.manual_seed(71176)
        model=Flow(mode).eval()
        z=model(x,t,flags)
        counts.append(sum(a.numel() for a in model.parameters()))
        if mode=='original':z0=z.detach();continue
        assert torch.equal(z0,z)
        msg=model.messages(x,flags)
        if mode=='linked':
            assert msg[:,0].abs().max()==0
            ref=model.send(x).tanh()
            for i in (1,3,10):
                sub=ref[0,flags[0,i].bitwise_and(1).bool()]
                assert torch.allclose(msg[0,i],torch.cat([sub.mean(0),sub.var(0,unbiased=False)]),atol=1.e-6)
        else:assert torch.allclose(msg,msg[:,:1].expand_as(msg))
        with torch.no_grad():
            model.rank.project[0].weight[:,670:].normal_(std=.06)
            model.receive[-1].weight.normal_(std=.02)
        z=model(x,t,flags)
        assert torch.allclose(z[:,pc],model(x[:,pc],t[:,pt],flags[:,pt][:,:,pc]),atol=5.e-5,rtol=2.e-5)
        changed=flags.clone()
        changed[:,83:]=0
        assert torch.equal(z,model(x,t,changed))
        z.square().mean().backward()
        assert all(v.grad is not None and v.grad.isfinite().all() for v in model.parameters())
        assert model.send[0].weight.grad.abs().sum()>0
    assert counts[1]==counts[2]>counts[0]
    a=Flow('global')
    v=a.messages(x*10000,flags)
    assert v.isfinite().all() and v.abs().max()<=1.00001
    print(KEY,'initial logits, moments, padding, permutations, gradients PASS',counts,flush=True)

def learn(mode,data,target,emit,diagnose=False):
    guard()
    torch.manual_seed(71176)
    net=Flow(mode,bounded=not diagnose).cuda()
    peaks=torch.zeros(3,device='cuda')
    if diagnose:
        assert mode=='global'
        def record(layer,args,out):
            values=[args[0][:,:,31:47],args[0][:,:,47:],out]
            with torch.no_grad():
                for n,v in enumerate(values):
                    peaks[n]=torch.maximum(peaks[n],torch.nan_to_num(v.float(),nan=0.,posinf=0.,neginf=0.).abs().max())
        net.receive.register_forward_hook(record)
    # Match the original RNG stream even though the extended models have extra layers.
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
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            old=scale.get_scale()
            scale.step(opt);scale.update()
            if scale.get_scale()>=old:plan.step()
            else:skips+=1
            seen+=torch.stack([loss.detach()*len(ii),(z.detach().topk(10,1).indices==target[ii,None]).any(1).sum()])
        finite=bool(torch.isfinite(seen).all())
        if diagnose and (skips>=5 or not finite or ep==6):
            summary=dict(epoch=ep+1,finite=finite,skips=skips,scale=scale.get_scale(),
                         maxima=peaks.tolist(),failed=bool(skips>=5 or not finite))
            emit('diagnosis',ep+1,skips,finite)
            return summary
        if not diagnose:assert skips<5 and finite
        hist.append(dict(epoch=ep+1,skips=skips,stats=(seen/len(target)).tolist()))
        emit('train',mode,ep+1,skips)
    return net,hist

def cpu(emit):
    prior=get(EXP/'nested_attention.json')
    assert prior['source']==sources_used()
    data,old,ref,origin=prepare()
    assert origin==sources()==get(R/'aligned_fit/provenance.json')
    x,y,v,order,s,f,sv,fv=data
    assert len(y)==15230
    new=np.empty_like(old[0])
    pos=0
    for tag in '0123':
        val,info=collect(tag,y,old,pos)
        assert info==prior['training'][int(tag)]
        new[pos:pos+len(val)]=val
        pos+=len(val)
        emit('OOF',tag,pos)
    assert pos==len(y)
    ids,valid,trees=validation(data,ref)
    valid=valid['adapter']
    tree=trees['new','adapter']
    t=meta('train')
    category=root.extra(root.prepare(),t,np.arange(16000),meta('valid')['idx'],stage()['cand'])
    combined=np.concatenate((valid,category),axis=2)
    assert digest(combined)==get(EXP/'nested_compare_full.json')['arms']['new_adapter']['features']
    tail=R/'nested_tail/model.txt'
    assert get(EXP/'nested_tail_train.json')['model']==sha(tail)
    more=tree+predict_tree(tail,combined,order)
    swap(x,new,old[3],old[:2])
    return (x,s,f),y,(valid,sv,fv),ids,order,{'base':tree,'tail':more}

def experiment():
    guard()
    key=sys.argv[1]
    assert key in (KEY,KEY+'_retry')
    out=R/key
    out.mkdir(exist_ok=False)
    assert not (EXP/(KEY+'.json')).exists()
    start=time.monotonic()
    def emit(*a):print(KEY,round(time.monotonic()-start,1),*a,flush=True)
    origin=code()
    train,y,valid,ids,order,trees=cpu(emit)
    gc.collect()
    emit('ready',len(y),len(ids))
    (out/'ready').touch()
    stop=time.monotonic()+3000
    while not (out/'device.json').exists():
        guard()
        if time.monotonic()>stop:raise SystemExit('gpu claim wait expired')
        time.sleep(4)
    guard()
    claim(get(out/'device.json'))
    torch.set_num_threads(3)
    parent=get(EXP/'nested_attention.json')
    mean,std=stats(train[0])
    model,mu,sd=reload(R/parent['run']/'model.pt')
    assert torch.equal(mean,mu) and torch.equal(std,sd)
    data=pack(*train,mean,std)
    val=pack(*valid,mean,std)
    del train,valid
    ref=norm(predict(model,val,order))
    assert digest(ref)==parent['arms']['new_adapter_nested']['deep']
    del model
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    diagnosis=None
    if key==KEY+'_retry':
        assert (R/KEY/'original.pt').is_file() and not (R/KEY/'global.pt').exists()
        diagnosis=learn('global',data,target,emit,diagnose=True)
        save(EXP/(KEY+'_diagnosis.json'),diagnosis)
        gc.collect()
        torch.cuda.empty_cache()
    logs={};scores={};deep={}
    for mode in MODES:
        guard()
        net,hist=learn(mode,data,target,emit)
        z=norm(predict(net,val,order))
        if mode=='original':
            assert hist==parent['history'] and np.array_equal(z,ref)
        path=out/(mode+'.pt')
        with path.open('xb') as fp:torch.save(dict(state=net.state_dict(),mean=mean,std=std),fp)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        copy=Flow(mode).cuda()
        copy.load_state_dict(saved['state'],strict=True)
        assert np.array_equal(z,norm(predict(copy,val,order)))
        logs[mode]=dict(history=hist,model=sha(path),parameters=sum(p.numel() for p in net.parameters()),deep=digest(z))
        for tag,a in trees.items():scores[mode+'_'+tag]=.5*(norm(a)+z)
        deep[mode]=z
        del copy,net
    gold=meta('valid')['target']
    ranks={k:top(a,ids) for k,a in scores.items()}
    control=np.load(D/'trial_checked_route_pool_top10.npy')
    assert r10(control,gold)==1602
    records={}
    for name,r in ranks.items():
        mode,tree=name.split('_')
        records[name]=dict(hits=r10(r,gold),tree_hits=r10(top(trees[tree],ids),gold),
            deep_hits=r10(top(deep[mode],ids),gold),scores=digest(scores[name]),tree=digest(trees[tree]),
            vs_base=paired(r,ranks['original_'+tree],gold),vs_global=paired(r,ranks['global_'+tree],gold),
            vs_best=paired(r,control,gold))
        emit(name,records[name]['hits'],records[name]['deep_hits'])
    assert records['original_base']['scores']==parent['arms']['new_adapter_nested']['scores']
    if (EXP/'joint_tail.json').exists():
        assert records['original_tail']['scores']==get(EXP/'joint_tail.json')['arms']['new_adapter_nested']['scores']
    guard()
    assert code()==origin
    save(EXP/(KEY+'.json'),dict(source=origin,run=key,diagnosis=diagnosis,host=socket.gethostname().split('.')[0],training=logs,
         reference=sha(EXP/'nested_attention.json'),tail=sha(EXP/'nested_tail_train.json'),kept=len(y),n=len(gold),arms=records))
    emit('DONE',len(records))
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:experiment()
