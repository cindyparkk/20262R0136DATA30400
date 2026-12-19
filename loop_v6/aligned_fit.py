"""One fixed seed and optimizer for the four cross-fitted attention branches."""
from aligned_attention import *
from fields_fit import torch,nn,F,claim,to_device,predict,Unified
from evaluate import paired
import socket
from pathlib import Path

def learn(name,train,y,mean,std):
    guard()
    out=R/name
    out.mkdir(exist_ok=False)
    torch.manual_seed(71176)
    net=Unified(train[0].shape[-1],True).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.012,fused=True)
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,.0012,epochs=7,steps_per_epoch=(len(y)+63)//64,pct_start=.12)
    scale=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2400)
    hist=[]
    for ep in range(7):
        guard()
        net.train()
        seen=torch.zeros(2,device='cuda')
        seq=torch.as_tensor(np.random.default_rng(700+ep).permutation(len(y)),device='cuda')
        skip=0
        for j,ii in enumerate(seq.split(64)):
            if j%50==0:guard()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):z=net(*(a[ii] for a in train))
            loss=F.cross_entropy(z,y[ii])
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            old=scale.get_scale()
            scale.step(opt);scale.update()
            if scale.get_scale()>=old:plan.step()
            else:skip+=1
            seen+=torch.stack([loss.detach()*len(ii),(z.detach().topk(10,1).indices==y[ii,None]).any(1).sum()])
        assert skip<5 and torch.isfinite(seen).all()
        hist.append(dict(epoch=ep+1,skips=skip,stats=(seen/len(y)).tolist()))
        print('aligned_fit',name,'train',hist[-1],flush=True)
    path=out/'model.pt'
    with path.open('xb') as h:torch.save(dict(state=net.state_dict(),mean=mean,std=std),h)
    return net,hist

def reload(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    net=Unified(670,True).cuda()
    net.load_state_dict(state['state'],strict=True)
    return net,state['mean'].cuda(),state['std'].cuda()

def top(ids,z):
    assert np.isfinite(z).all() and ids.shape==z.shape
    return np.take_along_axis(ids,np.argsort(-z,axis=1,kind='stable')[:,:10],1)

def pack(a,b,c,mean,std):
    return to_device(a,mean,std),torch.from_numpy(b).cuda().half(),torch.from_numpy(c).cuda()

def stats(x):
    flat=x.reshape(-1,x.shape[-1])
    mu=flat.mean(0,dtype=np.float64)
    var=sum(np.square(flat[k:k+40000]-mu).sum(0) for k in range(0,len(flat),40000))/len(flat)
    return (torch.tensor(mu,device='cuda',dtype=torch.float32),
           torch.tensor(np.sqrt(var).clip(1.e-5),device='cuda',dtype=torch.float32))

def frozen(v,sv,fv,order,deep):
    path=R/'trial_dualce_deep/model.pt'
    assert sha(path)==get(EXP/'trial_dualce_deep.json')['sha']
    net,mean,std=reload(path)
    old=predict(net,pack(v,sv,fv,mean,std),order)
    assert np.array_equal(norm(old),deep)
    return mean.cpu(),std.cpu()

def arm(mode,x,y,v,order,s,f,sv,fv,reference,prior,shared):
    guard()
    ids,deep,tree,proof=reference
    name=key(mode)
    mean,std=stats(x)
    if mode=='control':
        assert torch.equal(mean.cpu(),prior[0]) and torch.equal(std.cpu(),prior[1])
    train=pack(x,s,f,mean,std)
    valid=pack(v,sv,fv,mean,std)
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    net,hist=learn(name,train,target,mean,std)
    del train
    seq=predict(net,valid,order)
    path=R/name/'model.pt'
    restored,m,d=reload(path)
    assert torch.equal(mean,m) and torch.equal(std,d)
    assert np.array_equal(seq,predict(restored,valid,order))
    score=.5*(norm(tree)+norm(seq))
    pred=top(ids,score)
    truth=meta('valid')['target']
    base=np.load(D/(REF+'_top10.npy'))
    assert np.array_equal(base,top(ids,.5*(norm(tree)+deep)))
    delta=paired(pred,base,truth)
    vs_control=paired(pred,pred if mode=='control' else np.load(D/(key('control')+'_top10.npy')),truth)
    report=dict(mode=mode,model=sha(path),history=hist,inputs=[digest(x[:,:,i]) for i in (212,324)],
          valid=proof,ref=digest(deep),tree=digest(tree),device=socket.gethostname().split('.')[0],
          attention=digest(norm(seq)),training=len(y),n=len(truth),pairs=seq.size,origin=shared,
          single=r10(top(ids,seq),truth),vs_single=paired(top(ids,seq),top(ids,deep),truth),
          hits=r10(pred,truth),vs_ref=delta,vs_control=vs_control)
    dest=D/(name+'_scores.npy')
    persist(dest,score)
    persist(D/(name+'_top10.npy'),pred)
    os.link(D/(REF+'_ids.npy'),D/(name+'_ids.npy'))
    assert np.array_equal(score,np.load(dest))
    save(EXP/(name+'.json'),dict(report,sha=sha(dest)))
    print('aligned_fit',mode,'DONE',report['hits'],report['single'],delta,flush=True)

def main():
    guard()
    out=R/'aligned_fit'
    out.mkdir(exist_ok=False)
    for mode in MODES:
        name=key(mode)
        assert not any(p.exists() for p in (R/name,D/(name+'_scores.npy'),D/(name+'_top10.npy'),
            D/(name+'_ids.npy'),EXP/(name+'.json'),ROOT/'cards'/(name+'.json')))
    data,inputs,ref,cfg=prepare()
    x,y,v,order,s,f,sv,fv=data
    save(out/'provenance.json',cfg)
    (out/'ready').touch()
    print('aligned_fit ready',len(x),len(v),flush=True)
    stop=time.monotonic()+1200
    while not (out/'device.json').exists():
        guard()
        if time.monotonic()>stop:raise SystemExit('idle timeout')
        time.sleep(3)
    claim(get(out/'device.json'))
    torch.set_num_threads(3)
    assert cfg==sources()
    prior=frozen(v,sv,fv,order,ref[1])
    old=inputs[:2]
    for mode in MODES:
        new=choose(inputs,mode)
        swap(x,*new,old)
        arm(mode,*data,ref,prior,cfg)
        old=new
    assert cfg==sources()
    print('aligned_fit DONE',len(MODES),flush=True)

def register(file):
    guard()
    name=file.stem
    mode=name.removeprefix('trial_attention_')
    assert name==key(mode)
    rec=get(EXP/(name+'.json'))
    assert rec['origin']==sources()==get(R/'aligned_fit/provenance.json')
    assert rec['model']==sha(R/name/'model.pt') and rec['sha']==sha(D/(name+'_scores.npy'))
    assert len(rec['history'])==7 and rec['training']==15230 and rec['n']==2000
    assert np.array_equal(top(stage()['lam'],np.load(D/(name+'_scores.npy'))),np.load(D/(name+'_top10.npy')))
    assert r10(np.load(D/(name+'_top10.npy')),meta('valid')['target'])==rec['hits']
    prior=get(ROOT/'cards'/(REF+'.json'))
    prior.update(key=name,hits=rec['hits'],code_sha=sha(file),implementation=sha(Path(__file__)),
            hypothesis='Attention with '+mode+' cross-fitted scores and a fixed category-aware tree.',
            sources=sorted(set(prior['sources']+['https://doi.org/10.1016/S0893-6080(05)80023-1'])))
    card=ROOT/'cards'/(name+'.json')
    assert not card.exists()
    save(card,prior)
    print(name,'registered',rec['hits'])
if __name__=='__main__':
    if sys.argv[1:]==['test']:
        test()
        print('network configuration',sum(p.numel() for p in Unified(670,True).parameters()))
    else:
        assert sys.argv[1:]==['train']
        main()
