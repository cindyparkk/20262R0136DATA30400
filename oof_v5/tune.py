"""Paired experiment on rank-stratified negatives, with and without the evidence head."""
from ce_train import *
from common5 import CACHE as STORE,JOBS as NEW,OUT,digest
from review_head import ReviewCE
TAG=sys.argv[1]
def model(src):
    assert TAG in ('mixed','review')
    net=ReviewCE() if TAG=='review' else CrossEncoder()
    state=net.load_state_dict(torch.load(src,map_location='cpu',weights_only=True),strict=False)
    assert not state.unexpected_keys and all(k.startswith('evidence.') for k in state.missing_keys)
    net.model.requires_grad_(False)
    assert len(net.model.encoder.layers)==12
    for layer in net.model.encoder.layers[-3:]:layer.requires_grad_(True)
    return net.cuda()
def objective(logits):
    target=torch.zeros(len(logits),dtype=torch.long,device=logits.device)
    list_loss=fn.cross_entropy(logits,target,label_smoothing=.02)
    pair_loss=fn.softplus(logits[:,1:]-logits[:,:1]+.25).mean()
    return .6*list_loss+.4*pair_loss
def run():
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(304)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def emit(*args):
        if not rank: print('CE',round(time.monotonic()-start,1),*args,flush=True)
    data=device_data()
    tr=split('train');qids=torch.as_tensor(tr['idx'],device='cuda',dtype=torch.long)
    a=np.load(STORE/'mixed_groups.npy')
    assert digest(a)==read(OUT/'mixed_mining.json')['sha']
    assert a.shape==(16000,4) and np.array_equal(a[:,0],tr['target']) and (np.diff(np.sort(a,axis=1),axis=1)>0).all()
    groups=torch.as_tensor(a,device='cuda',dtype=torch.long)
    src=RUN/'ce/epoch2.pt'
    assert sha(src)==read(src.with_suffix('.json'))['sha']
    net=model(src)
    body=[p for p in net.model.parameters() if p.requires_grad]
    params=[dict(params=[p for p in body if p.ndim>1],weight_decay=.01),
            dict(params=[p for p in body if p.ndim<2],weight_decay=0.),
            dict(params=list(net.head.parameters()),weight_decay=0.)]
    rates=[3e-6,3e-6,1.e-5]
    extra=TAG=='review'
    if extra:
        params.append(dict(params=list(net.evidence.parameters()),weight_decay=.01))
        rates.append(4.e-4)
    trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)
    emit(TAG,'trainable',trainable)
    ddp=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True,bucket_cap_mb=32)
    torch.manual_seed(305+rank)
    opt=torch.optim.AdamW(params,lr=rates[0],fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2000)
    assert 16%world==0
    accum=16//world
    steps=500;skip=0
    ddp.train()
    net.model.eval()
    for layer in net.model.encoder.layers[-3:]:layer.train()
    order=np.random.default_rng(4943).permutation(16000).reshape(steps,accum,world,2)
    order=torch.as_tensor(order[:,:,rank,:].copy(),device='cuda')
    stats=torch.zeros(2,device='cuda')
    emit('READY',world,accum)
    for j in range(steps):
        opt.zero_grad(set_to_none=True)
        step=j+1
        frac=step/50 if step<=50 else .1+.9*(500-step)/450
        for group,lr in zip(opt.param_groups,rates):group['lr']=lr*frac
        for mi in range(accum):
            pos=order[j,mi]
            qi=qids[pos].repeat_interleave(4);di=groups[pos].reshape(-1)
            x,mask=pack(data,qi,di)
            with (ddp.no_sync() if mi<accum-1 else contextlib.nullcontext()):
                with torch.autocast('cuda',dtype=torch.float16):
                    logits=(ddp(x,mask,data['qlen'][qi]) if extra else ddp(x,mask)).reshape(2,4)
                loss=objective(logits)
                scaler.scale(loss/accum).backward()
            stats+=torch.stack([loss.detach(),(logits.detach().argmax(1)==0).float().mean()])
        scaler.unscale_(opt)
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
        before=scaler.get_scale();scaler.step(opt);scaler.update()
        skip+=int(scaler.get_scale()<before)
        assert torch.isfinite(stats).all() and skip<15
        if j in (0,9) or step%50==0:
            summary=stats.clone();dist.all_reduce(summary)
            metrics=(summary/(step*16)).tolist()
            emit('step',step,'loss/acc',metrics,'skip',skip,'MiB',torch.cuda.max_memory_allocated()//2**20)
    if not rank:
        path=NEW/TAG/'best.pt'
        assert not path.exists()
        torch.save(net.state_dict(),path)
        write(OUT/(TAG+'_fit.json'),dict(loss=metrics[0],accuracy=metrics[1],epochs=1,steps=steps,
              initial=sha(src),sha=sha(path),query_limit=256,product_limit=256,negatives=3,
              skipped=skip,rates=rates,trainable=trainable,tuned_layers=3,training_data="mixed",objective="smoothed_list_plus_pair",world=world,elapsed=time.monotonic()-start))
        emit('DONE')
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':run()
