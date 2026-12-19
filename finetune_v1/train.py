"""Four full-parameter dual encoder fine-tunes, each on one node. No network model calls."""
import os, sys, time, json, socket, math, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as ddnf
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'cache'
BASE = ROOT.parent
FROZEN = BASE/'frozen_compare'
BATCH, EPOCHS, SEED, TEMP, LR = 48, 3, 304, .05, 2e-5
CUTS = [1,10,30,50,100,200]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()

def encoder(name):
    # Reuse the exact, strict checkpoint loaders from the previous experiment.
    if name=='nomic':
        home, code = BASE, BASE
        record=json.loads((home/'results/verification.json').read_text())['sha256']
    else:
        home, code = FROZEN/name, FROZEN
        reg=json.loads((code/'manifest.json').read_text())[name]
        record={'model/'+f:s for f,s in reg['sha256'].items()}
    for file,expected in record.items():
        if file.startswith('model/'):
            assert sha(home/file)==expected,file
    assert sha(home/'model/tokenizer.json')==sha(FROZEN/('ltg' if name=='ltg' else 'mlm')/'model/tokenizer.json')
    os.chdir(home)
    sys.path[:0]=[str(code),str(home)]
    from encode import load_encoder
    m=load_encoder().requires_grad_(True)
    os.chdir(ROOT)
    return m

def batches(group, epoch):
    rng=np.random.default_rng(SEED+epoch)
    groups=[rng.permutation(np.flatnonzero(group==i)).reshape(-1,4) for i in np.unique(group)]
    order=rng.permutation(np.vstack(groups)).ravel()
    assert np.array_equal(np.sort(order),np.arange(16000))
    # Complete a final short batch using distinct training rows from the same epoch.
    order=np.r_[order,order[:(-len(order))%BATCH]].reshape(-1,BATCH)
    assert (np.diff(np.sort(order,axis=1),axis=1)>0).all()
    return order

def embed(m,x,mask):
    with torch.autocast('cuda',dtype=torch.float16):
        last=m(input_ids=x,attention_mask=mask).last_hidden_state
    return F.normalize((last.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True),dim=1)

@torch.no_grad()
def encode_rows(m,ids,lens,rows,rank,world,budget):
    m.eval()
    order=rows[np.argsort(-lens[rows],kind='stable')]
    padded=np.pad(order,(0,(-len(order))%world),mode='edge')
    piece=padded[rank::world]
    vec=torch.empty((len(piece),768),device='cuda')
    j=0
    while j<len(piece):
        width=(int(lens[piece[j]])+7)//8*8
        subset=piece[j:j+min(160,budget//width)]
        x=ids[torch.as_tensor(subset,device='cuda'),:width].long()
        mask=torch.arange(width,device='cuda')[None,:] < torch.as_tensor(lens[subset],device='cuda')[:,None]
        vec[j:j+len(subset)]=embed(m,x,mask)
        j+=len(subset)
    packed=[torch.empty_like(vec) for _ in range(world)]
    dist.all_gather(packed,vec)
    if rank: return
    allvec=torch.stack(packed,dim=1).reshape(-1,768)[:len(rows)]
    out=allvec[torch.as_tensor(np.argsort(np.argsort(-lens[rows],kind='stable')),device='cuda')]
    assert torch.isfinite(out).all() and (out.norm(dim=1)-1).abs().max()<1e-4
    return out

@torch.no_grad()
def retrieve(q,d,target):
    assert d.shape==(50000,768) and q.shape==(2000,768)
    # Stable ties resolve by lower catalog position.
    ranks=[]
    for chunk in q.split(128):
        s=chunk@d.T
        assert torch.isfinite(s).all()
        ranks.append(torch.argsort(s,dim=1,descending=True,stable=True)[:,:200].cpu().numpy())
    ranks=np.vstack(ranks).astype(np.int32)
    hits={str(k):int((ranks[:,:k]==target[:,None]).any(1).sum()) for k in CUTS}
    return ranks,hits

def write_json(file,info):
    tmp=file.with_suffix('.partial')
    tmp.write_text(json.dumps(info,indent=2)+'\n')
    tmp.replace(file)

def run():
    name=sys.argv[1]
    assert name in ['mlm','dlm','ltg','nomic']
    dest=ROOT/'runs'/sys.argv[2]
    rank=int(os.environ['LOCAL_RANK'])
    world=int(os.environ['WORLD_SIZE'])
    assert BATCH%world==0
    start=time.monotonic()
    def report(*args):
        if not rank: print(name,round(time.monotonic()-start,1),*args,flush=True)
    torch.set_num_threads(2)
    torch.cuda.set_device(rank)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    kind='ltg' if name=='ltg' else 'mlm'
    tokens=CACHE/(kind+'_ids.npy')
    lengths=CACHE/(kind+'_len.npy')
    setup=json.loads((ROOT/'split.json').read_text())
    assert sha(tokens)==setup[kind]['ids_sha'] and sha(lengths)==setup[kind]['lens_sha']
    ids=torch.from_numpy(np.load(tokens)).cuda()
    lens=np.load(lengths)
    train,valid=[dict(np.load(CACHE/(x+'.npz'))) for x in ('train','valid')]
    assert not np.intersect1d(valid['target'],train['target']).size
    m=encoder(name).cuda()
    nparam=sum(p.numel() for p in m.parameters() if p.requires_grad)
    report('initialized',socket.gethostname(),world,torch.cuda.get_device_name(),nparam)
    ddp=DDP(m,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True,bucket_cap_mb=32)
    torch.manual_seed(SEED+rank)
    optimizer=torch.optim.AdamW([dict(params=[p for p in m.parameters() if p.ndim>=2],weight_decay=.01),
        dict(params=[p for p in m.parameters() if p.ndim<2],weight_decay=0.)],lr=LR,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256.,growth_interval=2000)
    steps=math.ceil(len(train['idx'])/BATCH)
    total=steps*EPOCHS
    warmup=round(total*.1)
    logs=[]
    best=-1
    budget=3072 if name=='ltg' else 8192
    skip=0
    configuration=dict(name=name,trainable_params=nparam,world=world,host=socket.gethostname(),
        device=torch.cuda.get_device_name(),torch=torch.__version__,temperature=TEMP,lr=LR,
        seed=SEED,epochs=EPOCHS,batch=BATCH,steps_per_epoch=steps,warmup=warmup,
        max_len=int(ids.shape[1]),split_seed=setup['seed'])
    for epoch in range(1,EPOCHS+1):
        ddp.train()
        sums=torch.zeros(2,device='cuda')
        order=batches(train['category'],epoch)
        for j,block in enumerate(order):
            step=(epoch-1)*steps+j+1
            fraction=step/warmup if step<=warmup else .1+.9*(total-step)/(total-warmup)
            for group in optimizer.param_groups: group['lr']=LR*fraction
            local=block.reshape(world,-1)[rank]
            subset=np.r_[50000+train['idx'][local],train['target'][local]]
            optimizer.zero_grad(set_to_none=True)
            x=ids[torch.as_tensor(subset,device='cuda')].long()
            mask=torch.arange(x.size(1),device='cuda')[None,:]<torch.as_tensor(lens[subset],device='cuda')[:,None]
            local_vec=embed(ddp,x,mask).reshape(2,len(local),-1)
            q,d=torch.cat(ddnf.all_gather(local_vec),dim=1).unbind(0)
            logits=q@d.T/TEMP
            label=torch.arange(BATCH,device='cuda')
            loss=.5*(F.cross_entropy(logits,label)+F.cross_entropy(logits.T,label))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.0)
            old=scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skip+=int(scaler.get_scale()<old)
            assert skip<15 and torch.isfinite(loss).item()
            sums+=torch.stack([loss.detach(),(logits.detach().argmax(1)==label).float().mean()])
            if j in [0,9] or (j+1)%50==0 or (j+1)==steps:
                report('epoch',epoch,'step',j+1,'loss/acc',(sums/(j+1)).tolist(),
                       'grad',round(norm.item(),3),'skip',skip,'maxMiB',torch.cuda.max_memory_allocated()//2**20)
        optimizer.zero_grad(set_to_none=True)
        valid_rows=np.r_[np.arange(50000),50000+valid['idx']]
        vecs=encode_rows(m,ids,lens,valid_rows,rank,world,budget)
        if rank==0:
            pred,hits=retrieve(vecs[50000:],vecs[:50000],valid['target'])
            np.save(dest/f'valid_{epoch}.npy',pred)
            report('validation',epoch,hits)
            logs.append(dict(epoch=epoch,train_loss=sums[0].item()/steps,train_batch_acc=sums[1].item()/steps,
                             skipped_total=skip,valid_hits=hits))
            if hits['10']>best:
                best=hits['10']
                best_epoch=epoch
                torch.save(m.state_dict(),dest/'tmp.pt')
                (dest/'tmp.pt').replace(dest/'best.pt')
                np.save(dest/'best_catalog.npy',vecs[:50000].cpu().numpy())
            write_json(dest/'history.json',dict(config=configuration,history=logs,best_epoch=best_epoch))
        del vecs
        dist.barrier()
    del ddp,optimizer
    torch.cuda.empty_cache()
    # Only now open the held-out test split. No test-dependent model selection.
    state=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
    m.load_state_dict(state,strict=True)
    del state
    test=dict(np.load(CACHE/'test.npz'))
    assert not np.intersect1d(test['target'],np.r_[train['target'],valid['target']]).size
    # Include an independent sample of products to verify the selected checkpoint.
    sample=np.random.default_rng(359).choice(50000,128,replace=False)
    z=encode_rows(m,ids,lens,np.r_[sample,50000+test['idx']],rank,world,budget)
    if not rank:
        catalog=torch.from_numpy(np.load(dest/'best_catalog.npy')).cuda()
        sim=(catalog[sample]*z[:128]).sum(1).min().item()
        assert sim>.999
        pred,hits=retrieve(z[128:],catalog,test['target'])
        np.save(dest/'tuned_test.npy',pred)
        np.save(dest/'tuned_test_q.npy',z[128:].cpu().numpy())
        report('selected',best_epoch,'test',hits,'checkpoint_cos',sim)
    dist.barrier()
    del m,z
    torch.cuda.empty_cache()
    # Matched frozen baseline under exactly the same review and product budget.
    m=encoder(name).cuda()
    z=encode_rows(m,ids,lens,np.r_[np.arange(50000),50000+valid['idx'],50000+test['idx']],rank,world,budget)
    if not rank:
        frozen={}
        for key,vec,trg in [('valid',z[50000:52000],valid),('test',z[52000:],test)]:
            pp,hh=retrieve(vec,z[:50000],trg['target'])
            np.save(dest/f'frozen_{key}.npy',pp)
            frozen[key]=hh
        result=dict(config=configuration,history=logs,best_epoch=best_epoch,tuned_test=hits,frozen=frozen,
                    checkpoint_sha256=sha(dest/'best.pt'),reload_min_cos=sim,
                    elapsed_s=round(time.monotonic()-start,2))
        write_json(dest/'result.json',result)
        report('DONE',hits,'frozen',frozen)
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':
    run()
