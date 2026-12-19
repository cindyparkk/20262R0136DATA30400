"""More negative positions for the same positive queries, without changing the 500 updates."""
from controlled_fit import *
from nested_valid import checked,saved
from matched_stack import top
from torch.utils.checkpoint import checkpoint
from wide_groups import WIDTHS,inputs,training_only
import gc
KEY='wide'

def provenance():
    return dict(source=sha(Path(__file__)),plan=sha(EXP/'wide_groups.json'),
                parent=sha(EXP/'nested_adapter_valid.json'),reference=sha(EXP/'trial_checked_flow_linked_tail.json'),
                code={k:sha(ROOT/(k+'.py')) for k in ('wide_groups','linked_score','controlled_fit','nested_adapter',
                     'term_flow','joint_tail','distractor_fit','long_check','reverse_fit','reverse_eval')})

class Group(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,x):
        if len(x)==8:return self.net(x,x!=0)
        # Use two chunks with identical dropout streams during recomputation. One
        # softmax denominator spans all sixteen rather than two independent losses.
        assert len(x)==16
        return torch.cat([checkpoint(self.net,u,u!=0,use_reentrant=False,preserve_rng_state=True)
                          for u in x.split(8)])

def objective(raw,n):
    z=raw.float().reshape(-1,n)
    target=torch.zeros(len(z),dtype=torch.long,device=z.device)
    return fn.cross_entropy(z,target),z.detach().argmax(1).eq(0).float().mean()

def test():
    guard()
    training_only()
    torch.set_num_threads(2)
    strict()
    proof=get(EXP/'wide_groups.json')
    assert proof['source']==sha(ROOT/'wide_groups.py') and proof['arms']['sixteen']['pairs']==256000
    net=network_state().train()
    assert checksum(state(net))==get(EXP/'nested_adapter_valid.json')['start']
    group=Group(net)
    x=torch.randint(104,29999,(16,48))
    x[:,0]=101;x[:,[5,12,19,27,32,-1]]=102
    for n in (4,8,16):
        raw=torch.randn(max(8,n),requires_grad=True)
        z=raw.reshape(-1,n)
        loss1,correct=objective(raw,n)
        target=(torch.logsumexp(z,1)-z[:,0]).mean()
        assert torch.allclose(loss1,target)
        assert torch.allclose(torch.autograd.grad(loss1,raw)[0],torch.autograd.grad(target,raw)[0],atol=1.e-6)
        if n==4:assert torch.allclose(loss1,loss(z,False)[0])
    torch.manual_seed(1942)
    old=torch.cat([net(t,t.ne(0)) for t in x.split(8)])
    objective(old,16)[0].backward()
    expected={k:v.grad.clone() for k,v in net.named_parameters() if v.requires_grad}
    state0=torch.get_rng_state()
    net.zero_grad(set_to_none=True)
    torch.manual_seed(1942)
    pred=group(x)
    assert torch.equal(pred,old)
    objective(pred,16)[0].backward()
    assert torch.equal(state0,torch.get_rng_state())
    for k,v in net.named_parameters():
        if v.requires_grad:
            assert torch.isfinite(v.grad).all() and torch.allclose(v.grad,expected[k],rtol=1.e-5,atol=1.e-6)
        else:assert v.grad is None
    print(KEY,'16-way loss, logits, dropout state, and checkpoint gradients PASS',len(expected))

def train(net,mode,panel,order,rank,emit):
    n=WIDTHS[mode]
    assert panel.shape==(16000,n,640) and order.shape==(500,4)
    batch=2 if n==4 else 1
    split=4//batch
    model=DDP(Group(net),device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    torch.manual_seed(48120+rank)
    body=[p for p in net.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=body,weight_decay=.01),
           dict(params=list(net.head.parameters()),weight_decay=0.)],lr=1.e-4,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    stats=torch.zeros(2,device='cuda')
    skips=0
    model.train()
    for j in range(500):
        if j%25==0:guard()
        frac=min((j+1)/50.,.1+.9*(499-j)/450.)
        for group,lr in zip(opt.param_groups,[1.e-4,1.5e-4]):group['lr']=lr*frac
        opt.zero_grad(set_to_none=True)
        for k,idx in enumerate(order[j].split(batch)):
            sample=panel[idx].reshape(batch*n,640).long()
            with model.no_sync() if k+1<split else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.float16):
                    raw=model(sample)
                obj,acc=objective(raw,n)
                scaler.scale(obj/split).backward()
            stats+=torch.stack([obj.detach(),acc])
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        before=scaler.get_scale()
        scaler.step(opt);scaler.update()
        skips+=int(scaler.get_scale()<before)
        if j in (0,9) or (j+1)%100==0:
            tmp=stats.clone()
            dist.all_reduce(tmp)
            assert skips<10 and torch.isfinite(tmp).all()
            metrics=(tmp/(8*split*(j+1))).tolist()
            emit('train',j+1,metrics,skips,torch.cuda.max_memory_allocated()//2**20)
    opt.zero_grad(set_to_none=True)
    return dict(updates=500-skips,skips=skips,loss=metrics[0],training_top1=metrics[1],width=n,checkpoint=n==16)

def run():
    guard()
    training_only()
    mode,key=sys.argv[1:]
    assert mode in WIDTHS and key==KEY+'_'+mode
    dest=EXP/(key+'.json')
    assert not dest.exists() and not (EXP/(key+'_stack.json')).exists() and not (D/(key+'.npy')).exists()
    rank=int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE'])==8
    host=socket.gethostname().split('.')[0]
    parent=get(EXP/'nested_adapter_valid.json')
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=timedelta(minutes=25))
    start=time.monotonic()
    def emit(*a):
        if not rank:print(key,round(time.monotonic()-start,1),*a,flush=True)
    net=network_state().cuda()
    strict()
    fit,cand=checked()
    origin=checksum(state(net)) if rank==0 else None
    x,index,stamp=inputs(mode,rank,emit)
    if not rank:assert stamp['original']==parent['inputs'] and origin==parent['start']
    hist=train(net,mode,x,index,rank,emit)
    del x,index
    gc.collect();torch.cuda.empty_cache()
    dist.barrier()
    result=checksum(state(net)) if rank==0 else None
    if not rank:assert result!=origin
    emit('trained',hist['updates'])
    raw,metrics=predict(net,rank,emit)
    del net
    buf=torch.empty(cand.shape,device='cuda',dtype=torch.float32)
    if not rank:
        ref=saved('valid')[0]
        record=dict(mode=mode,host=host,protocol=provenance(),n=len(fit),world=8,start=origin,value=result,
          training=hist,inputs=stamp,tested=metrics,
          vs_prior=paired(top(raw,cand),top(ref,cand),meta('valid')['target']))
        if mode!='four':
            base=get(EXP/'wide_four.json')
            assert all(record[k]==base[k] for k in ['protocol','host','start'])
        save(dest,record)
        emit('standalone',metrics['hits'])
        buf.copy_(torch.from_numpy(raw))
    dist.broadcast(buf,0)
    dist.barrier()
    dist.destroy_process_group()
    if rank!=4:return
    torch.cuda.empty_cache()
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic=False
    from linked_score import setup
    value=buf.cpu().numpy()
    assert digest(value)==get(dest)['tested']['scores']
    reports,_,_=setup()(value)
    reports['parent']=sha(dest)
    if max(a['hits'] for a in reports['arms'].values())>get(EXP/'status.json')['best']['hits']:
        p=D/(key+'.npy')
        persist(p,lossless(value))
        assert digest(np.load(p).astype('f4'))==reports['inputs']
        reports['cache']=sha(p)
    save(EXP/(key+'_stack.json'),reports)
    print(key,'DONE',*[a['hits'] for a in reports['arms'].values()],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
