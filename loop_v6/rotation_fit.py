"""Revisit the same three negatives, rotate them, or retain the first and rotate two."""
from wide_fit import Group,objective
from controlled_fit import *
from nested_valid import checked,saved
from matched_stack import top
from rotation_plan import inputs,MODES,training_only
import gc
KEY='rotation'

def provenance():
    return dict(source=sha(Path(__file__)),plan=sha(EXP/'rotation_plan.json'),
                parent=sha(EXP/'nested_adapter_valid.json'),reference=sha(EXP/'trial_checked_flow_linked_tail.json'),
                code={k:sha(ROOT/(k+'.py')) for k in ('rotation_plan','wide_fit','wide_groups','dual_panel','kernel_flow',
                     'controlled_fit','nested_adapter','term_flow','joint_tail','distractor_fit','long_check',
                     'reverse_fit','reverse_eval')})

def rate(j):
    # Match the completed 500-step baseline, then continue at half the peak rate.
    if j<500:return min((j+1)/50.,.1+.9*(499-j)/450.)
    return .5*min((j-499)/50.,.1+.9*(1499-j)/950.)

def test():
    guard()
    training_only()
    strict()
    torch.set_num_threads(2)
    plan=get(EXP/'rotation_plan.json')
    assert plan['source']==sha(ROOT/'rotation_plan.py')
    assert plan['parent']==sha(EXP/'wide_groups.json')
    assert all(0<rate(i)<=1 for i in range(1500))
    assert all(rate(i)<=.5 for i in range(500,1500))
    net=network_state()
    assert checksum(state(net))==get(EXP/'nested_adapter_valid.json')['start']
    src=torch.Generator().manual_seed(89)
    q=torch.stack([torch.randperm(16000,generator=src) for _ in range(3)])
    a=torch.stack([q.reshape(1500,2,8,2)[:,:,i,:].reshape(1500,4) for i in range(8)],1)
    assert torch.equal(a.reshape(1500,8,2,2).transpose(1,2).reshape(3,-1),q)
    for j in range(3):
        assert torch.equal(torch.sort(a[500*j:500*(j+1)].reshape(-1)).values,torch.arange(16000))
    print(KEY,'initial state, update schedule and distributed order PASS')

def train(net,mode,panel,order,rank,emit):
    n=4
    assert panel.shape==(3,16000,n,640) and order.shape==(1500,4)
    batch=2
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
    epochs=[]
    for j in range(1500):
        if j%25==0:guard()
        frac=rate(j)
        for group,lr in zip(opt.param_groups,[1.e-4,1.5e-4]):group['lr']=lr*frac
        opt.zero_grad(set_to_none=True)
        for k,idx in enumerate(order[j].split(batch)):
            sample=panel[j//500,idx].reshape(batch*n,640).long()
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
            metrics=(tmp/(8*split*(j%500+1))).tolist()
            emit('train',j+1,metrics,skips,torch.cuda.max_memory_allocated()//2**20)
        if (j+1)%500==0:
            epochs.append(dict(loss=metrics[0],top1=metrics[1],skips=skips,
                               model=checksum(state(net)) if not rank else None))
            stats.zero_()
    opt.zero_grad(set_to_none=True)
    return dict(updates=1500-skips,skips=skips,epochs=epochs)

def run():
    guard()
    training_only()
    mode,key=sys.argv[1:]
    assert mode in MODES and key==KEY+'_'+mode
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
    if not rank:assert stamp['epochs'][0]==parent['inputs'] and origin==parent['start']
    hist=train(net,mode,x,index,rank,emit)
    del x,index
    gc.collect();torch.cuda.empty_cache()
    dist.barrier()
    result=checksum(state(net)) if rank==0 else None
    if not rank:
        assert result!=origin and hist['epochs'][-1]['model']==result
        assert len({k['model'] for k in hist['epochs']})==3
    emit('trained',hist['updates'])
    raw,metrics=predict(net,rank,emit)
    del net
    buf=torch.empty(cand.shape,device='cuda',dtype=torch.float32)
    if not rank:
        ref=saved('valid')[0]
        record=dict(mode=mode,host=host,protocol=provenance(),n=len(fit),world=8,start=origin,value=result,
          training=hist,inputs=stamp,tested=metrics,
          vs_prior=paired(top(raw,cand),top(ref,cand),meta('valid')['target']))
        base=get(EXP/'wide_four.json')
        assert base['host']==host and base['start']==origin and base['inputs']['original']==stamp['epochs'][0]
        record['prior_equal']=base['value']==hist['epochs'][0]['model']
        if mode!='repeat':
            base=get(EXP/'rotation_repeat.json')
            assert stamp['order']==base['inputs']['order']
            record['repeat_equal']=base['training']['epochs'][0]==hist['epochs'][0]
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
    from dual_panel import setup
    value=buf.cpu().numpy()
    assert digest(value)==get(dest)['tested']['scores']
    reports,_,_=setup('first')(value)
    reports['parent']=sha(dest)
    if max(a['hits'] for b in ('arms','kernel') for a in reports[b].values())>get(EXP/'status.json')['best']['hits']:
        p=D/(key+'.npy')
        persist(p,lossless(value))
        assert digest(np.load(p).astype('f4'))==reports['inputs']
        reports['cache']=sha(p)
    save(EXP/(key+'_stack.json'),reports)
    print(key,'DONE',*[a['hits'] for b in ('arms','kernel') for a in reports[b].values()],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    else:run()
