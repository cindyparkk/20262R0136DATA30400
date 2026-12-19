"""Cross-fit a pair scorer from the original NomicBERT checkpoint.
Hard items for fitting are mined with catalog-only lexical ranks. No held labels are imported.
"""
from safe import *
from dataio import LEX
from ce_train import torch,dist,nn,fn,DDP,contextlib,CrossEncoder,device_data,pack
import math

class Adapter(nn.Module):
    def __init__(self,layer,r=8):
        super().__init__()
        self.base=layer
        self.left=nn.Linear(layer.in_features,r,bias=False)
        self.right=nn.Linear(r,layer.out_features,bias=False)
        nn.init.zeros_(self.right.weight)
        self.drop=nn.Dropout(.05)
    def forward(self,x):
        return self.base(x)+2.*self.right(self.left(self.drop(x)))

def network():
    net=CrossEncoder()
    net.model.requires_grad_(False)
    for layer in net.model.encoder.layers:
        for sub,names in [(layer.attn,['Wqkv','out_proj']),(layer.mlp,['fc11','fc12','fc2'])]:
            for name in names:
                setattr(sub,name,Adapter(getattr(sub,name)))
        for m in layer.modules():
            if isinstance(m,nn.LayerNorm):m.requires_grad_(True)
    count=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert 1_500_000<count<1_800_000
    return net,count

def split_data(which):
    t=meta('train')
    if which=='valid':
        fit=np.arange(len(t['idx']))
        query=meta('valid')['idx']
        cand=stage()['lam']
    else:
        assert which in ('0','1','2','3')
        f=int(which)
        folds=np.load(V1/'cache/folds.npy')
        fit=np.flatnonzero(folds!=f)
        held=np.flatnonzero(folds==f)
        assert len(fit)==12000 and len(held)==4000
        query=t['idx'][held]
        cand=np.load(V1/'cache'/f'fold{f}_cand.npy')
        assert np.array_equal(cand,np.load(V5/'cache/oof.npy',mmap_mode='r')[held])
    check(cand)
    assert not np.intersect1d(t['idx'][fit],query).size
    assert len(np.unique(t['target'][fit]))==len(fit)
    return t['idx'][fit],t['target'][fit],query,cand

def negatives(q,y):
    rng=np.random.default_rng(7331)
    panels=np.empty((3,len(q),4),np.int32)
    panels[:,:,0]=y[None,:]
    for epoch,source in enumerate(['word','bm25','char4']):
        rows=np.load(LEX/(source+'.npy'),mmap_mode='r')[q]
        check(rows)
        for j,(row,truth) in enumerate(zip(rows,y)):
            p=row[row!=truth]
            panels[epoch,j,1:]=p[[rng.integers(0,5),rng.integers(5,21),rng.integers(21,80)]]
        check(panels[epoch])
    return panels

def gpu(a):return torch.as_tensor(a,device='cuda',dtype=torch.long)
def tune(net,data,idx,gold,rank,world,emit):
    assert world in (1,2,4,8)
    aug=negatives(idx,gold)
    sample_hash=hashlib.sha256(aug.tobytes()).hexdigest()
    groups=gpu(aug)
    base=gpu(idx)
    model=DDP(net,device_ids=[rank],gradient_as_bucket_view=True,broadcast_buffers=False)
    torch.manual_seed(77100+rank)
    params=[p for p in net.model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=params,weight_decay=.01),dict(params=list(net.head.parameters()),weight_decay=0.)],
                          lr=2.e-4,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=64.,growth_interval=3000)
    accum=16//world
    steps=len(idx)//32
    assert steps*32==len(idx)
    history=[]
    for epoch in range(3):
        guard()
        model.train()
        pos=gpu(np.random.default_rng(701+epoch).permutation(len(idx)).reshape(steps,accum,world,2)[:,:,rank,:].copy())
        stats=torch.zeros(3,device='cuda')
        for j in range(steps):
            if j%25==0:guard()
            prog=(epoch*steps+j+1)/(3*steps)
            rate=min(prog/.10,.10+1.-prog)
            for g,v in zip(opt.param_groups,[.0002,.00035]):g['lr']=rate*v
            opt.zero_grad(set_to_none=True)
            for k in range(accum):
                ii=pos[j,k]
                x,m=pack(data,base[ii].repeat_interleave(4),groups[epoch,ii].flatten())
                with model.no_sync() if k+1<accum else contextlib.nullcontext():
                    with torch.autocast('cuda',dtype=torch.float16):
                        z=model(x,m).reshape(2,4)
                    loss=-fn.log_softmax(z,dim=1)[:,0].mean()
                    scale.scale(loss/accum).backward()
                stats[:2]+=torch.stack([loss.detach(),(z.detach().argmax(1)==0).float().mean()])
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            before=scale.get_scale()
            scale.step(opt);scale.update()
            stats[2]+=float(scale.get_scale()<before)
            if j in (0,9) or (j+1)%100==0 or j+1==steps:
                sums=stats.clone();dist.all_reduce(sums)
                assert torch.isfinite(sums).all() and sums[2]<world*15
                result=(sums[:2]/(16*(j+1))).tolist()
                emit('train',epoch+1,j+1,result,int(sums[2]))
        history.append(dict(epoch=epoch+1,train=result,skips=int(sums[2])))
    opt.zero_grad(set_to_none=True)
    return history,sample_hash

@torch.no_grad()
def infer(net,batch,query,cand,rank,world,emit):
    net.eval()
    lens=(batch['qlen'].cpu().numpy()[query,None]+batch['dlen'].cpu().numpy()[cand]).ravel()
    order=np.argsort(-lens,kind='stable')
    part=order[rank::world]
    assert len(part)*world==len(order)
    qi=gpu(query[part//200])
    di=gpu(cand.ravel()[part])
    output=torch.empty(len(part),device='cuda',dtype=torch.float16)
    j=0
    next_msg=0
    with torch.autocast('cuda',dtype=torch.float16):
        while j<len(part):
            if j>=next_msg:
                guard()
                emit('predict',j*world,len(order))
                next_msg=j+len(part)//10
            w=(int(lens[part[j]])+7)//8*8
            n=min(8192//w,len(part)-j,128)
            x,m=pack(batch,qi[j:j+n],di[j:j+n],width=w)
            output[j:j+n]=net(x,m).half()
            j+=n
    parts=[torch.empty_like(output) for _ in range(world)]
    dist.all_gather(parts,output)
    if rank==0:
        raw=np.empty(len(order),np.float16)
        raw[order]=torch.stack(parts,dim=1).flatten().cpu().numpy()
        assert np.isfinite(raw).all()
        return raw.reshape(cand.shape)

def run():
    guard()
    which,key=sys.argv[1:]
    assert key=='crossfit_'+which
    assert not (D/(key+'.npy')).exists() and not (EXP/(key+'.json')).exists()
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    torch.set_num_threads(2);torch.cuda.set_device(rank);torch.manual_seed(771)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    begin=time.monotonic()
    def emit(*s):
        if not rank:print(key,round(time.monotonic()-begin,1),*s,flush=True)
    idx,gold,query,cand=split_data(which)
    net,count=network()
    net=net.cuda()
    data=device_data()
    emit('ready',len(idx),len(query),count)
    train,neg=tune(net,data,idx,gold,rank,world,emit)
    if not rank:
        weights={k:v.detach().cpu() for k,v in net.named_parameters() if v.requires_grad}
        digest=hashlib.sha256()
        for k,v in weights.items():
            assert torch.isfinite(v).all()
            digest.update(k.encode())
            digest.update(v.numpy().tobytes())
        if which=='valid':
            path=R/key/'weights.pt'
            with path.open('xb') as f:
                torch.save(weights,f);f.flush();os.fsync(f.fileno())
            stored=torch.load(path,map_location='cpu',weights_only=True)
            assert all(torch.equal(v,stored[k]) for k,v in weights.items())
    dist.barrier()
    raw=infer(net,data,query,cand,rank,world,emit)
    if not rank:
        file=D/(key+'.npy')
        persist(file,raw)
        assert np.array_equal(raw,np.load(file))
        obj=dict(which=which,script=sha(Path(__file__)),parameters=count,sha=sha(file),
                 q=len(query),fit=len(idx),negative_sha=neg,history=train,weights=digest.hexdigest(),
                 cand=hashlib.sha256(cand.tobytes()).hexdigest(),seconds=time.monotonic()-begin)
        if which=='valid':obj['saved']=sha(path)
        save(EXP/(key+'.json'),obj)
        emit('DONE',len(query))
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':run()
