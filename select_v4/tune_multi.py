"""Adapt the query encoder directly to independent review late interaction.

Scores are computed against the fixed product vectors of the selected Nomic run.
"""
from fit import *
from rankers import models,OUT,STORE,NEW,check,hits,write
def late(z,cat):
    s=(z@cat.T).reshape(-1,5,len(cat))
    s=(s-s.mean(2,keepdims=True))/s.std(2,keepdims=True).clamp(min=1e-6)
    return .5*s.mean(1)+.5*s.topk(2,dim=1).values.mean(1)
def singles(k):
    v=np.load(STORE/f'{k}_single.npz')
    return torch.as_tensor(v['x'],device='cuda',dtype=torch.long),v['l']
@torch.no_grad()
def evaluate(net,cat,k,rank,world,dest=None):
    x,l=singles(k)
    z=encode_rows(net,x,l,np.arange(len(l)),rank,world,8192)
    if rank:return
    z=z.reshape(-1,5,768)
    p=np.vstack([torch.argsort(late(t.reshape(-1,768),cat),descending=True,dim=1,stable=True)[:,:200].cpu().numpy()
                 for t in z.split(48)]).astype(np.int32)
    check(p)
    if dest:
        np.save(dest/f'{k}_single_rank.npy',p)
        if k!='train':np.save(dest/f'{k}_single_q.npy',z.cpu().numpy())
    return (hits(p,split(k)['target']) if k!='train' else {'n':len(p)}),p
def main():
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(304)
    torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    start=time.monotonic()
    def log(*a):
        if not rank:print('MV',round(time.monotonic()-start,1),*a,flush=True)
    home=NEW/models()['nomic'];dest=NEW/'multi'
    h=home/'best.pt';assert sha(h)==read(home/'result.json')['checkpoint_sha256']
    net=encoder('nomic')
    net.load_state_dict(torch.load(h,map_location='cpu',weights_only=True),strict=True)
    net=net.cuda()
    cat=torch.from_numpy(np.load(home/'best_catalog.npy')).cuda()
    ddp=DDP(net,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True,bucket_cap_mb=32)
    torch.manual_seed(304+rank)
    opt=torch.optim.AdamW([dict(params=[p for p in net.parameters() if p.ndim>=2],weight_decay=.01),
        dict(params=[p for p in net.parameters() if p.ndim<2],weight_decay=0.)],lr=8e-6,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256.,growth_interval=2000)
    tr=split('train');x,l=singles('train')
    zero=hits(np.load(home/'valid_single_rank.npy'),split('valid')['target'])
    best=zero['10'];chosen=0;history=[zero];skip=0
    assert 48%world==0
    log('READY',world,zero)
    for e in range(1,3):
        ddp.train();stats=torch.zeros(2,device='cuda')
        for j,block in enumerate(batches(tr['category'],e+3)):
            step=(e-1)*334+j+1
            frac=step/67 if step<=67 else .1+.9*(668-step)/601
            for g in opt.param_groups:g['lr']=8e-6*frac
            opt.zero_grad(set_to_none=True)
            ii=block.reshape(world,-1)[rank]
            rows=(ii[:,None]*5+np.arange(5)).ravel()
            z=x[torch.as_tensor(rows,device='cuda')]
            att=torch.arange(128,device='cuda')[None,:]<torch.as_tensor(l[rows],device='cuda')[:,None]
            scores=late(embed(ddp,z,att),cat)/.42
            target=torch.as_tensor(tr['target'][ii],device='cuda',dtype=torch.long)
            loss=F.cross_entropy(scores,target)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            before=scaler.get_scale();scaler.step(opt);scaler.update()
            skip+=int(before>scaler.get_scale())
            assert skip<15 and torch.isfinite(loss).item()
            stats+=torch.stack([loss.detach(),(scores.detach().argmax(1)==target).float().mean()])
            if j in (0,9) or (j+1)%100==0 or j==333:
                t=stats.clone();dist.all_reduce(t)
                log('epoch',e,'step',j+1,'loss/acc',(t/(world*(j+1))).tolist(),'skip',skip,'maxMiB',torch.cuda.max_memory_allocated()//2**20)
        opt.zero_grad(set_to_none=True)
        r=evaluate(net,cat,'valid',rank,world)
        if not rank:
            s,p=r;history.append(s)
            log('VALID',e,s)
            if s['10']>best:
                chosen=e;best=s['10']
                torch.save(net.state_dict(),dest/'tmp.pt');(dest/'tmp.pt').replace(dest/'best.pt')
            write(dest/'progress.json',dict(valid=history,best_epoch=chosen))
        dist.barrier()
    del ddp,opt
    torch.cuda.empty_cache()
    lock=read(dest/'progress.json')
    if lock['best_epoch']!=0:
        net.load_state_dict(torch.load(dest/'best.pt',map_location='cpu',weights_only=True),strict=True)
    else:net.load_state_dict(torch.load(h,map_location='cpu',weights_only=True),strict=True)
    report={}
    for part in ('valid','test','train'):
        r=evaluate(net,cat,part,rank,world,dest)
        if not rank:
            report[part]=r[0]
            if part=='valid':assert r[0]['10']==best
            log('ENCODED',part,r[0])
        dist.barrier()
    if not rank:
        write(OUT/'multi.json',dict(best_epoch=chosen,scores=report,validation=history,skips=skip,
             sha=sha(dest/'best.pt' if chosen else h),init=sha(h),temperature=.42,lr=8e-6))
        log('DONE')
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
