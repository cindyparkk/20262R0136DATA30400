"""Two paired forwards with frozen stochastic masks and one normalized input step."""
from safe import *
from reverse_fit import network_state,state,checksum,torch,nn,fn,DDP,dist,contextlib,digest,loss,input_panel
from distractor_fit import predict
import socket

PAPER='https://arxiv.org/abs/1909.11764'
MODES=('noise','gradient')
RADIUS=.1

def perturb(gradient,x,generator,mode):
    assert mode in MODES
    assert gradient.ndim==3 and gradient.shape[:2]==x.shape
    d=gradient.detach().float()
    if mode=='noise':
        d=torch.randn(d.shape,device=x.device,generator=generator)
    active=x.gt(103).unsqueeze(-1)
    d=d*active
    length=torch.linalg.vector_norm(d,dim=(1,2),keepdim=True)
    return d*(RADIUS/length.clamp_min(1e-12))

class Probe:
    def __init__(self,net):
        self.value=None
        self.delta=None
        self.hook=net.model.embeddings.word_embeddings.register_forward_hook(self.inject)
    def inject(self,word,args,raw):
        assert not raw.requires_grad
        if self.delta is not None:return raw+self.delta.to(raw.dtype)
        assert self.value is None
        self.value=raw.detach().requires_grad_(True)
        return self.value
    def step(self,x,rand,mode):
        assert self.value.grad is not None
        self.delta=perturb(self.value.grad,x,rand,mode)
        self.value=None
    def clear(self):
        self.value=self.delta=None
    def close(self):
        self.clear()
        self.hook.remove()

def train(net,mode,rank,emit):
    panel,order=input_panel('swapped',rank,emit)
    m=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(48120+rank)
    rand=torch.Generator(device='cuda').manual_seed(82821+rank)
    body=[p for p in net.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=body,weight_decay=.01),
        dict(params=list(net.head.parameters()),weight_decay=0.)],lr=1.e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    skip=0
    m.train()
    probe=Probe(net)
    stats=torch.zeros(5,device='cuda')
    for j in range(500):
        if j%25==0:guard()
        frac=min((j+1)/50.,.1+.9*(499-j)/450.)
        for group,lr in zip(opt.param_groups,[1.e-4,1.5e-4]):group['lr']=lr*frac
        opt.zero_grad(set_to_none=True)
        for k in range(2):
            x=panel[order[j,k]].reshape(8,640).long()
            rng=torch.cuda.get_rng_state()
            with m.no_sync():
                with torch.autocast('cuda',dtype=torch.float16):
                    z=m(x,x!=0).reshape(2,4)
                obj,clean,_=loss(z,False)
                scaler.scale(obj*.25).backward()
            if j==0:after=torch.cuda.get_rng_state()
            probe.step(x,rand,mode)
            radii=torch.linalg.vector_norm(probe.delta,dim=(1,2))
            torch.cuda.set_rng_state(rng)
            with m.no_sync() if k==0 else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.float16):
                    pert=m(x,x!=0).reshape(2,4)
                obj,aug,_=loss(pert,False)
                scaler.scale(obj*.25).backward()
            if j==0:assert torch.equal(torch.cuda.get_rng_state(),after)
            probe.clear()
            stats+=torch.stack([clean,aug,(z.detach().argmax(1)==0).float().mean(),
                (pert.detach().argmax(1)==0).float().mean(),radii.mean()])
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        before=scaler.get_scale()
        scaler.step(opt);scaler.update()
        skip+=int(scaler.get_scale()<before)
        assert skip<10 and torch.isfinite(stats).all()
        if j in (0,9) or (j+1)%100==0:
            data=stats.clone()
            dist.all_reduce(data)
            metrics=(data/(16*(j+1))).tolist()
            emit('train',j+1,metrics,skip)
    probe.close()
    assert .09<metrics[-1]<.1005
    return dict(clean=metrics[0],changed=metrics[1],training_top1=metrics[2],
        changed_top1=metrics[3],mean_norm=metrics[4],updates=500-skip,skips=skip)

def test():
    guard()
    torch.set_num_threads(2)
    torch.manual_seed(736)
    model=network_state()
    ref=checksum(state(model))
    assert ref==get(EXP/'querycross_swapped.json')['start']
    x=torch.randint(164,28000,(8,24))
    x[:,0]=101;x[:,-3:]=torch.tensor([102,0,0])
    random=torch.Generator().manual_seed(178)
    model.train()
    rng=torch.get_rng_state()
    out=model(x,x!=0)
    end=torch.get_rng_state()
    for mode in MODES:
        model.zero_grad(set_to_none=True)
        probe=Probe(model)
        torch.set_rng_state(rng)
        z=model(x,x!=0)
        assert torch.equal(z,out)
        loss(z.reshape(2,4),False)[0].backward()
        grad=probe.value.grad.detach()
        probe.step(x,random,mode)
        assert not probe.delta.requires_grad and not probe.delta[x<=103].count_nonzero()
        assert torch.allclose(probe.delta.flatten(1).norm(dim=1),torch.full((8,),RADIUS))
        if mode=='gradient':assert (grad*probe.delta).sum((1,2)).min()>0
        torch.set_rng_state(rng)
        alt=model(x,x!=0)
        assert torch.equal(torch.get_rng_state(),end) and not torch.equal(z,alt)
        loss(alt.reshape(2,4),False)[0].backward()
        probe.close()
        assert ref==checksum(state(model))
        torch.set_rng_state(rng)
        assert torch.equal(model(x,x!=0),out)
    print('input probe, direction, radius, control, stochastic replay and removal PASS')

def protocol():
    return dict(code={k:sha(ROOT/(k+'.py')) for k in ('pressure_fit','reverse_fit','distractor_fit','reverse_eval','screen_stack')},
      source=sha(EXP/'querycross_swapped.json'),inputs=sha(EXP/'reverse_groups.json'),radius=RADIUS,paper=PAPER)

def run():
    guard()
    mode,key=sys.argv[1:]
    assert mode in MODES and key=='pressure_'+mode
    dest=EXP/(key+'.json')
    assert not dest.exists() and not (EXP/(key+'_stack.json')).exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    from datetime import timedelta
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=22))
    timer=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-timer,1),*a,flush=True)
    net=network_state()
    initial=checksum(state(net))
    assert initial==get(EXP/'querycross_swapped.json')['start']
    net.cuda()
    hist=train(net,mode,rank,emit)
    value=checksum(state(net))
    assert value!=initial and hist['updates']>=491
    emit('trained',hist['updates'])
    dist.barrier()
    full,stats=predict(net,rank,emit)
    # Match the GPU generation used by the frozen attention model.
    buf=torch.empty((2000,200),dtype=torch.float32,device='cuda')
    if not rank:buf.copy_(torch.from_numpy(full))
    dist.broadcast(buf,0)
    if not rank:
        guard()
        report=dict(mode=mode,protocol=protocol(),n=16000,world=8,host=socket.gethostname().split('.')[0],
            start=initial,training=hist,value=value,tested=stats)
        save(dest,report)
        emit('standalone',stats['hits'])
    del net
    dist.barrier()
    dist.destroy_process_group()
    if rank!=4:return
    guard()
    torch.cuda.empty_cache()
    from screen_stack import setup
    report=get(dest)
    raw=buf.cpu().numpy()
    assert digest(raw)==report['tested']['scores']
    score=setup()
    final,mix=score(raw)
    final['parent_run']=sha(dest)
    save(EXP/(key+'_stack.json'),final)
    print(key,'DONE',stats['hits'] if stats else report['tested']['hits'],final['hits'],flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
