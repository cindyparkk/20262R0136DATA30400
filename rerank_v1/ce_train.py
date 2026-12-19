"""Nomic pairwise scoring head with a listwise contrastive objective over groups of eight."""
from dataio import *
import os,sys,math,socket,time
import contextlib
import torch,torch.nn as nn
import torch.nn.functional as fn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from ce_data import device_data,pack
sys.path.insert(0,str(F))
from train import encoder,sha

class CrossEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=encoder('nomic')
        self.dropout=nn.Dropout(.1)
        self.head=nn.Linear(768,1,bias=False)
        nn.init.normal_(self.head.weight,std=.02)
    def forward(self,x,mask):
        cls=self.model(input_ids=x,attention_mask=mask).last_hidden_state[:,0]
        return self.head(self.dropout(cls)).squeeze(-1).float()

def run():
    rank=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE'])
    start=time.monotonic()
    def log(*args):
        if not rank: print('CE',round(time.monotonic()-start,1),*args,flush=True)
    dest=RUN/'ce'
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.manual_seed(304)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    data=device_data()
    qids=torch.as_tensor(split('train')['idx'],device='cuda')
    a=np.load(C/'groups.npy')
    assert a.shape==(3,16000,8) and hashlib.sha256(a.tobytes()).hexdigest()==read(E/'sampling.json')['groups_sha']
    assert (a[:,:,0]==split('train')['target'][None,:]).all()
    groups=torch.as_tensor(a,dtype=torch.long,device='cuda')
    pretrained=F/'runs/nomic/best.pt'
    assert sha(pretrained)==read(pretrained.with_name('result.json'))['checkpoint_sha256']
    net=CrossEncoder()
    net.model.load_state_dict(torch.load(pretrained,map_location='cpu',weights_only=True),strict=True)
    net=net.requires_grad_(True).cuda()
    ddp=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True,bucket_cap_mb=32)
    torch.manual_seed(304+rank)
    opt=torch.optim.AdamW([dict(params=[p for p in net.model.parameters() if p.ndim>1],weight_decay=.01),
            dict(params=[p for p in net.model.parameters() if p.ndim<2],weight_decay=0.),
            dict(params=list(net.head.parameters()),weight_decay=0.)],lr=1e-5,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.,growth_interval=2000)
    assert 32%world==0
    accum=32//world
    steps=16000//32
    losses=[]
    skip=0
    log('start',world,accum,sum(p.numel() for p in net.parameters()))
    for e in range(3):
        ddp.train()
        order=np.random.default_rng(940+e).permutation(16000).reshape(steps,accum,world)
        order=torch.as_tensor(order[:,:,rank].copy(),device='cuda')
        stats=torch.zeros(2,device='cuda')
        for j in range(steps):
            opt.zero_grad(set_to_none=True)
            step=e*steps+j+1
            frac=step/150 if step<=150 else .1+.9*(1500-step)/1350
            for group,lr in zip(opt.param_groups,(1e-5,1e-5,1e-4)): group['lr']=lr*frac
            for mi in range(accum):
                pos=order[j,mi:mi+1]
                qi=qids[pos].expand(8)
                di=groups[e,pos,:].reshape(-1)
                x,mask=pack(data,qi,di)
                with (ddp.no_sync() if mi<accum-1 else contextlib.nullcontext()):
                    with torch.autocast('cuda',dtype=torch.float16):
                        logits=ddp(x,mask)
                    loss=-fn.log_softmax(logits,dim=0)[0]
                    scaler.scale(loss/accum).backward()
                stats+=torch.stack((loss.detach(),(logits.detach().argmax()==0).float()))
            scaler.unscale_(opt)
            grad=nn.utils.clip_grad_norm_(net.parameters(),1.)
            before=scaler.get_scale()
            scaler.step(opt);scaler.update()
            skip+=int(scaler.get_scale()<before)
            assert torch.isfinite(stats).all() and skip<20
            if j in (0,4,19) or (j+1)%25==0:
                summary=stats.clone()
                dist.all_reduce(summary)
                log('epoch',e+1,'step',j+1,'loss/acc',(summary/((j+1)*32)).tolist(),'grad',round(grad.item(),3),'skip',skip,'MiB',torch.cuda.max_memory_allocated()//2**20)
        if not rank:
            vals=(summary/16000).tolist()
            losses.append(dict(epoch=e+1,loss=vals[0],accuracy=vals[1],skipped_total=skip))
            path=dest/f'epoch{e+1}.pt'
            torch.save(net.state_dict(),path.with_suffix('.part'))
            path.with_suffix('.part').replace(path)
            write(dest/f'epoch{e+1}.json',dict(epoch=e+1,sha=sha(path)))
            write(E/'ce_history.json',dict(epochs=losses,world=world,host=socket.gethostname(),
                    base_lr=1e-5,head_lr=1e-4,seed=304,batch=32,max_length=512,elapsed_s=time.monotonic()-start))
            log('CHECKPOINT',e+1,vals)
        dist.barrier()
    log('DONE')
    dist.destroy_process_group()
if __name__=='__main__':run()
