"""Re-train the original dual encoder with a controlled change to query preprocessing."""
from train import (torch,dist,ddnf,F,DDP,np,math,sys,os,time,json,socket,Path,sha,
                   batches,encoder,encode_rows,retrieve,embed,write_json,BATCH,SEED,TEMP,LR,EPOCHS)
import train as v1
from dataio import split,read
from hashlib import sha256
ROOT=Path(__file__).resolve().parent
V3=ROOT.parent/'contrast_v3/cache'
class Tower(torch.nn.Module):
    def __init__(self,m):
        super().__init__()
        self.m=m
    def forward(self,q,qa,d,da):
        if q.size(1)==d.size(1):
            return embed(self.m,torch.cat([q,d]),torch.cat([qa,da])).reshape(2,len(q),-1)
        return torch.stack([embed(self.m,q,qa),embed(self.m,d,da)])
def queries(section,kind,width):
    cache=ROOT/'cache' if section=='train' and kind=='select' else V3
    inp=np.load(cache/f'{section}_{kind}_{width}.npz')
    x,l=inp['x'],inp['l']
    assert x.shape==(16000 if section=='train' else 2000,width)
    if section=='train' and kind=='select':
        assert sha256(x.tobytes()).hexdigest()==read(ROOT/'exports/prepare.json')[str(width)]['sha']
    assert (x[:,0]==101).all() and (x[np.arange(len(x)),l-1]==102).all()
    return torch.from_numpy(x).cuda(),l
def run():
    kind,out=sys.argv[1:]
    width=int(out.split('_')[-1]); assert kind in ['select','clean'] and width in [192,384]
    dest=ROOT/'runs'/out
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert BATCH%world==0
    start=time.monotonic()
    def log(*a):
        if rank==0:print(out,round(time.monotonic()-start,1),*a,flush=True)
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    tr=split('train');va=split('valid')
    assert np.intersect1d(tr['target'],va['target']).size==0
    setup=read(v1.ROOT/'split.json')
    tokens=v1.CACHE/'mlm_ids.npy';lengths=v1.CACHE/'mlm_len.npy'
    assert sha(tokens)==setup['mlm']['ids_sha'] and sha(lengths)==setup['mlm']['lens_sha']
    docs=torch.from_numpy(np.load(tokens)[:50000]).cuda();dl=np.load(lengths)[:50000]
    trainq,tl=queries('train',kind,width)
    valid={m:queries('valid',m,width) for m in ['clean','select']}
    m=encoder('nomic').cuda()
    assert sum(p.numel() for p in m.parameters() if p.requires_grad)==136731648
    ddp=DDP(Tower(m),device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True,bucket_cap_mb=32)
    torch.manual_seed(SEED+rank)
    optimizer=torch.optim.AdamW([dict(params=[p for p in m.parameters() if p.ndim>=2],weight_decay=.01),
        dict(params=[p for p in m.parameters() if p.ndim<2],weight_decay=0.)],lr=LR,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256.,growth_interval=2000)
    steps=math.ceil(len(tr['idx'])/BATCH)
    total=steps*EPOCHS;warmup=round(total*.1)
    cfg=dict(train=kind,query_width=width,doc_width=192,init='NomicBERT-2048 original',seed=SEED,
             batch=BATCH,epochs=EPOCHS,lr=LR,temperature=TEMP,world=world,host=socket.gethostname(),select_by='valid/select@10')
    assert (steps,EPOCHS,SEED,LR,TEMP,BATCH)==(334,3,304,2e-5,.05,48)
    history=[];best=-1;skip=0
    log('READY',cfg)
    for ep in range(1,EPOCHS+1):
        ddp.train();sums=torch.zeros(2,device='cuda')
        for j,block in enumerate(batches(tr['category'],ep)):
            step=(ep-1)*steps+j+1
            rate=step/warmup if step<=warmup else .1+.9*(total-step)/(total-warmup)
            for g in optimizer.param_groups:g['lr']=LR*rate
            ii=block.reshape(world,-1)[rank];di=tr['target'][ii]
            optimizer.zero_grad(set_to_none=True)
            q=trainq[torch.as_tensor(ii,device='cuda')].long()
            d=docs[torch.as_tensor(di,device='cuda')].long()
            qa=torch.arange(width,device='cuda')[None,:]<torch.as_tensor(tl[ii],device='cuda')[:,None]
            da=torch.arange(192,device='cuda')[None,:]<torch.as_tensor(dl[di],device='cuda')[:,None]
            a,b=torch.cat(ddnf.all_gather(ddp(q,qa,d,da)),dim=1).unbind(0)
            logits=a@b.T/TEMP
            target=torch.arange(BATCH,device='cuda')
            loss=.5*(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            before=scaler.get_scale();scaler.step(optimizer);scaler.update()
            skip+=int(scaler.get_scale()<before)
            assert skip<15 and torch.isfinite(loss).item()
            sums+=torch.stack([loss.detach(),(logits.detach().argmax(1)==target).float().mean()])
            if j in (0,9) or (j+1)%100==0 or j+1==steps:
                log('epoch',ep,'step',j+1,'loss/acc',(sums/(j+1)).tolist(),'skip',skip,'maxMiB',torch.cuda.max_memory_allocated()//2**20)
        optimizer.zero_grad(set_to_none=True)
        cat=encode_rows(m,docs,dl,np.arange(50000),rank,world,8192)
        scores={};vectors={}
        for key,(x,l) in valid.items():
            q=encode_rows(m,x,l,np.arange(2000),rank,world,6144)
            if rank==0:
                pred,h=retrieve(q,cat,va['target'])
                vectors[key]=q.cpu().numpy();scores[key]=h
                np.save(dest/f'valid_{key}_{ep}.npy',pred)
        if not rank:
            log('VALID',ep,{k:h['10'] for k,h in scores.items()})
            history.append(dict(epoch=ep,train_loss=sums[0].item()/steps,batch_acc=sums[1].item()/steps,
                                skipped=skip,valid=scores))
            if scores['select']['10']>best:
                best=scores['select']['10'];best_ep=ep
                torch.save(m.state_dict(),dest/'tmp.pt');(dest/'tmp.pt').replace(dest/'best.pt')
                np.save(dest/'best_catalog.npy',cat.cpu().numpy())
                np.save(dest/'valid_q.npy',vectors['select'])
            write_json(dest/'progress.json',dict(config=cfg,history=history,best_epoch=best_ep))
        del cat
        dist.barrier()
    if not rank:
        write_json(dest/'result.json',dict(config=cfg,history=history,best_epoch=best_ep,
                   checkpoint_sha256=sha(dest/'best.pt'),elapsed_s=round(time.monotonic()-start,2)))
        log('DONE',best_ep,best)
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':run()
