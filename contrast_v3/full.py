"""Asymmetric retrieval. Keep the v1 product tower fixed and learn against all 50k."""
from adapt import *
def run():
    mode,out=sys.argv[1:]
    dest=ROOT/'runs'/out
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert BATCH%world==0
    start=time.monotonic()
    def log(*a):
        if not rank:print(out,round(time.monotonic()-start,1),*a,flush=True)
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    tr=split('train');va=split('valid')
    src=old.ROOT/'runs/nomic/best.pt'
    assert sha(src)==read(src.with_name('result.json'))['checkpoint_sha256']
    net=encoder('nomic')
    net.load_state_dict(torch.load(src,map_location='cpu',weights_only=True),strict=True);net=net.cuda()
    ddp=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True,bucket_cap_mb=32)
    torch.manual_seed(SEED+rank)
    opt=torch.optim.AdamW([dict(params=[p for p in net.parameters() if p.ndim>=2],weight_decay=.01),
        dict(params=[p for p in net.parameters() if p.ndim<2],weight_decay=0.)],lr=LR,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256.,growth_interval=2000)
    cat=torch.from_numpy(np.load(src.with_name('best_catalog.npy'))).cuda()
    assert cat.shape==(50000,768) and (cat.norm(dim=1)-1).abs().max()<1e-4
    inputs=[np.load(CACHE/f'{k}_{mode}.npz') for k in ('train','valid')]
    ids,vid=[torch.as_tensor(v['x'],device='cuda',dtype=torch.long) for v in inputs]
    lens=inputs[0]['l']
    assert len(ids)==16000 and len(vid)==2000
    steps=math.ceil(16000/BATCH);total=steps*EPOCHS;warmup=round(.1*total)
    best=-1;logs=[];skip=0
    temperature=.022
    cfg=dict(mode=mode,world=world,host=socket.gethostname(),epochs=EPOCHS,lr=LR,
        batch=BATCH,temperature=temperature,loss='full_catalog',doc_tower='nomic/v1',seed=SEED)
    log('READY',cfg)
    for e in range(1,EPOCHS+1):
        ddp.train()
        s=torch.zeros(2,device='cuda')
        for j,block in enumerate(batches(tr['category'],e+3)):
            opt.zero_grad(set_to_none=True)
            step=(e-1)*steps+j+1
            frac=step/warmup if step<=warmup else .1+.9*(total-step)/(total-warmup)
            for group in opt.param_groups:group['lr']=LR*frac
            ii=block.reshape(world,-1)[rank]
            x=ids[torch.as_tensor(ii,device='cuda')]
            att=torch.arange(x.size(1),device='cuda')[None,:]<torch.as_tensor(lens[ii],device='cuda')[:,None]
            q=embed(ddp,x,att)
            z=q@cat.T/temperature
            target=torch.as_tensor(tr['target'][ii],device='cuda',dtype=torch.long)
            loss=F.cross_entropy(z,target)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            before=scaler.get_scale();scaler.step(opt);scaler.update()
            skip+=int(before>scaler.get_scale())
            assert skip<15 and torch.isfinite(loss).item()
            s+=torch.stack([loss.detach(),(z.detach().argmax(1)==target).float().mean()])
            if j in (0,9) or (j+1)%100==0 or j+1==steps:
                stats=s.clone();dist.all_reduce(stats);stats/=world*(j+1)
                log('epoch',e,'step',j+1,'loss/acc',stats.tolist(),'skip',skip,'maxMiB',torch.cuda.max_memory_allocated()//2**20)
        opt.zero_grad(set_to_none=True)
        zv=encode_rows(net,vid,inputs[1]['l'],np.arange(len(vid)),rank,world,6144)
        if not rank:
            p,h=retrieve(zv,cat,va['target'])
            np.save(dest/f'valid_{e}.npy',p)
            log('validation',e,h)
            logs.append(dict(epoch=e,loss=stats[0].item(),train_accuracy=stats[1].item(),skip=skip,valid_hits=h))
            if h['10']>best:
                best=h['10'];best_epoch=e
                torch.save(net.state_dict(),dest/'tmp.pt');(dest/'tmp.pt').replace(dest/'best.pt')
                np.save(dest/'valid_q.npy',zv.cpu().numpy())
            write_json(dest/'history.json',dict(config=cfg,history=logs,best_epoch=best_epoch))
        dist.barrier()
    if not rank:
        write_json(dest/'result.json',dict(config=cfg,history=logs,best_epoch=best_epoch,
           checkpoint_sha256=sha(dest/'best.pt'),elapsed_s=round(time.monotonic()-start,2)))
        log('DONE',best_epoch,best)
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':run()
