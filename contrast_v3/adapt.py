"""Continue one locked NomicBERT checkpoint with a 2 x 2 training experiment."""
import train as old
from train import (torch,dist,ddnf,F,DDP,np,math,sys,os,time,json,socket,Path,sha,
                   batches,encoder,encode_rows,retrieve,embed,write_json,BATCH,SEED,TEMP)
from dataio import split,read,C,E
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
EPOCHS,LR=2,8e-6

def load_data():
    setup=read(old.ROOT/'split.json')
    a,b=[old.CACHE/f'mlm_{k}.npy' for k in ('ids','len')]
    assert sha(a)==setup['mlm']['ids_sha'] and sha(b)==setup['mlm']['lens_sha']
    return torch.from_numpy(np.load(a)).cuda(),np.load(b)
def contrast(v,products):
    # Remove repeated negatives and accidental duplicate positives across the global batch.
    q,d=v[0],v[1:].reshape(-1,v.shape[-1])
    labels=torch.arange(BATCH,device=q.device)
    logits=q@d.T/TEMP
    if products is not None:
        ids=torch.as_tensor(products,device=q.device)
        repeat=(ids[:,None]==ids[None,:]).tril(-1).any(1)
        logits=logits.masked_fill(repeat[None,:],-1e4)
    loss=.5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits[:,:BATCH].T,labels))
    return loss,(logits.detach().argmax(1)==labels).float().mean()

def run():
    mode,out=sys.argv[1:]
    assert mode in ('continue','aug','hard','combined')
    aug=mode in ('aug','combined')
    hard=mode in ('hard','combined')
    dest=ROOT/'runs'/out
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert BATCH%world==0
    start=time.monotonic()
    def log(*args):
        if not rank: print(out,round(time.monotonic()-start,1),*args,flush=True)
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    train,valid=[split(x) for x in ('train','valid')]
    assert not np.intersect1d(valid['target'],train['target']).size
    ids,lens=load_data()
    groups=np.load(C/'groups.npy')
    assert np.all(groups[:,:,0]==train['target'])
    assert np.all(groups[:,:,1:]!=train['target'][None,:,None])
    src=old.ROOT/'runs/nomic/best.pt'
    digest=sha(src)
    assert digest==read(src.with_name('result.json'))['checkpoint_sha256']
    m=encoder('nomic')
    m.load_state_dict(torch.load(src,map_location='cpu',weights_only=True),strict=True)
    m=m.cuda()
    ddp=DDP(m,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True,bucket_cap_mb=32)
    torch.manual_seed(SEED+rank)
    optimizer=torch.optim.AdamW([dict(params=[p for p in m.parameters() if p.ndim>=2],weight_decay=.01),
        dict(params=[p for p in m.parameters() if p.ndim<2],weight_decay=0.)],lr=LR,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256.,growth_interval=2000)
    steps=math.ceil(len(train['idx'])/BATCH); total=steps*EPOCHS;warmup=round(total*.1)
    logs=[];best=-1;skip=0
    cfg=dict(mode=mode,world=world,host=socket.gethostname(),first_sha=digest,epochs=EPOCHS,
             lr=LR,batch=BATCH,temperature=TEMP,seed=SEED,aug=aug,hard=hard)
    log('READY',cfg)
    for epoch in range(1,EPOCHS+1):
        ddp.train()
        if aug:
            view=np.load(CACHE/f'aug{epoch}.npz')
            ids[50000+train['idx']]=torch.as_tensor(view['x'],device='cuda')
            lens[50000+train['idx']]=view['l']
        sums=torch.zeros(2,device='cuda')
        order=batches(train['category'],epoch+3)
        for j,block in enumerate(order):
            step=(epoch-1)*steps+j+1
            fraction=step/warmup if step<=warmup else .1+.9*(total-step)/(total-warmup)
            for group in optimizer.param_groups: group['lr']=LR*fraction
            local=block.reshape(world,-1)[rank]
            subset=np.r_[50000+train['idx'][local],train['target'][local]]
            docs=None
            if hard:
                neg=groups[epoch-1,:,1]
                subset=np.r_[subset,neg[local]]
                docs=np.r_[train['target'][block],neg[block]]
                assert np.unique(docs[:BATCH]).size==BATCH
            optimizer.zero_grad(set_to_none=True)
            x=ids[torch.as_tensor(subset,device='cuda')].long()
            mask=torch.arange(x.size(1),device='cuda')[None,:]<torch.as_tensor(lens[subset],device='cuda')[:,None]
            local_vec=embed(ddp,x,mask).reshape(3 if hard else 2,len(local),-1)
            loss,acc=contrast(torch.cat(ddnf.all_gather(local_vec),dim=1),docs)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            before=scaler.get_scale()
            scaler.step(optimizer);scaler.update()
            skip+=int(scaler.get_scale()<before)
            assert skip<15 and torch.isfinite(loss).item()
            sums+=torch.stack([loss.detach(),acc])
            if j in [0,9] or (j+1)%100==0 or (j+1)==steps:
                log('epoch',epoch,'step',j+1,'loss/acc',(sums/(j+1)).tolist(),
                       'grad',round(norm.item(),3),'skip',skip,'maxMiB',torch.cuda.max_memory_allocated()//2**20)
        optimizer.zero_grad(set_to_none=True)
        log('validating',epoch)
        z=encode_rows(m,ids,lens,np.r_[np.arange(50000),50000+valid['idx']],rank,world,8192)
        if rank==0:
            p,h=retrieve(z[50000:],z[:50000],valid['target'])
            np.save(dest/f'valid_{epoch}.npy',p)
            log('validation',epoch,h)
            logs.append(dict(epoch=epoch,loss=sums[0].item()/steps,train_accuracy=sums[1].item()/steps,skip=skip,valid_hits=h))
            if h['10']>best:
                best=h['10'];best_epoch=epoch
                torch.save(m.state_dict(),dest/'tmp.pt')
                (dest/'tmp.pt').replace(dest/'best.pt')
                np.save(dest/'best_catalog.npy',z[:50000].cpu().numpy())
                np.save(dest/'valid_q.npy',z[50000:].cpu().numpy())
            write_json(dest/'history.json',dict(config=cfg,history=logs,best_epoch=best_epoch))
        del z
        dist.barrier()
    if rank==0:
        write_json(dest/'result.json',dict(config=cfg,history=logs,best_epoch=best_epoch,
                  checkpoint_sha256=sha(dest/'best.pt'),elapsed_s=round(time.monotonic()-start,2)))
        log('DONE',best_epoch,best)
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':run()
